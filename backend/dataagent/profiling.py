from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from .models import ColumnProfile, Correlation, DatasetProfile, Interaction, QualityIssue
from .levels import normalize_base_level

MAX_PROFILE_ROWS = 200_000
# Bump when the profile algorithm/output schema changes in a way that must
# invalidate cached profiles.  R12-R4/P-05.
PROFILE_FORMAT_VERSION = 2

DATE_NAME = re.compile(
    r"(日期|时间|年月|date|_dt|time|month|year|quarter|week|created|updated|生日|birth)", re.I
)
TARGET_NAME = re.compile(
    r"(销售|销量|销售额|营收|营业额|收入|利润|毛利|target|label|^y$|churn|流失|转化|revenue|sales"
    r"|amount|price|score|是否|converted|click|gmv|order|订单|客单价|评分|rating)",
    re.I,
)
ID_NAME = re.compile(r"(^id$|_id$|编号|代码|uuid|序号|^index$|^key$|工号|学号)", re.I)
PERSON_NAME = re.compile(
    r"(姓名|人名|真实姓名|用户姓名|客户姓名|客户名|联系人|收货人|收件人|昵称|nick|nickname"
    r"|^(?:full_?|real_?|user_?|client_?|customer_?|contact_?|person_?)?name$)",
    re.I,
)
# Identifiers / financial / contact / profile fields.  Round-5 fix: 昵称,
# 用户ID, 店铺ID, 订单ID, 头像, 签名, 账号 etc. were previously missed and/or
# the value leaked through sql_query / trace args.
PII_ID_NAME = re.compile(
    r"(用户_?id|user_?id|uid\b|店铺_?id|shop_?id|store_?id|商家_?id|订单_?id|order_?id"
    r"|身份证|id_?card|passport|护照|bank|卡号|账号|account|银行卡|信用卡)",
    re.I,
)
PII_CONTACT_NAME = re.compile(
    r"(phone|手机|电话|mobile|tel\b|email|邮箱|e-?mail|地址|address|头像|avatar|签名|signature"
    r"|bio\b|\bip\b|ip_?addr|device_?id|cookie|openid|unionid)",
    re.I,
)
PII_NAME = re.compile(
    "|".join([PERSON_NAME.pattern, PII_ID_NAME.pattern, PII_CONTACT_NAME.pattern]), re.I
)
# Object names such as 店铺名字/商品名称/公司名称 must not be classified as PII
# just because they contain 名字/name; but explicit person words win.
BUSINESS_NAME = re.compile(
    r"(店铺|门店|商家|商品|菜品|产品|品牌|公司|企业|供应商|渠道|平台|项目|活动|部门|科室|医院|学校|机构|银行|类目|品类|行业)",
    re.I,
)
PERSON_WORDS = re.compile(r"(姓名|人名|真实姓名|用户姓名|客户姓名|客户名|联系人|收货人|收件人|昵称)", re.I)
AVATAR_URL_RE = re.compile(r"https?://\S*(?:avatar|head|face|portrait|photo|头像)\S*", re.I)
SENSITIVE_NAME = re.compile(
    r"(薪|工资|salary|收入|income|利润|profit|成本|cost|密码|password|token|secret)", re.I
)
DEMOGRAPHIC_NAME = re.compile(r"(性别|gender|sex|年龄|age|民族|ethnic|地区|region|城市|city|省份)", re.I)
BINARY_TARGET_NAME = re.compile(
    r"(是否|^is_|^has_|churn|流失|复购|转化|converted|click|flag|target|label)", re.I
)
TARGET_STRONG = re.compile(
    r"(销售额|销量|营收|营业额|收入|利润|gmv|revenue|sales|target|label|churn|流失|转化|是否复购)",
    re.I,
)

PHONE_RE = re.compile(r"^1[3-9]\d{9}$")
IDCARD_RE = re.compile(r"^\d{17}[\dXx]$")
EMAIL_RE = re.compile(r"^[\w.+-]+@[\w-]+\.[\w.]+$")
BANK_RE = re.compile(r"^\d{16,19}$")


def round_sig(value: float | None, sig: int = 4) -> float | None:
    if value is None:
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x):
        return None
    if x == 0:
        return 0.0
    return float(f"{x:.{sig}g}")


def _is_pii(name: str, series: pd.Series) -> bool:
    if PII_ID_NAME.search(name) or PII_CONTACT_NAME.search(name):
        return True
    if PERSON_NAME.search(name):
        # 店铺名字 / 商品名称 / company_name: object names, not personal PII.
        if BUSINESS_NAME.search(name) and not PERSON_WORDS.search(name):
            return False
        return True
    sample = series.dropna().astype(str).head(200)
    if sample.empty:
        return False
    hits = sum(
        1 for v in sample if PHONE_RE.match(v) or IDCARD_RE.match(v) or EMAIL_RE.match(v) or BANK_RE.match(v)
    )
    if hits / len(sample) > 0.3:
        return True
    # Round-5: URL-shaped avatar/photo values also mark the column as PII.
    url_hits = sum(1 for v in sample if AVATAR_URL_RE.search(v))
    return url_hits / len(sample) > 0.3


def _detect_dtype(name: str, series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"

    values = series.dropna()
    if values.empty:
        return "unknown"

    sample = values.astype(str).head(300)
    looks_date = bool(DATE_NAME.search(name)) or sample.str.contains(r"[-/:]", regex=True).mean() > 0.5
    if looks_date:
        try:
            parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
            if parsed.notna().mean() > 0.85:
                return "datetime"
        except (ValueError, TypeError):
            pass

    unique = values.nunique()
    ratio = unique / max(len(values), 1)
    avg_len = sample.str.len().mean()
    if ratio > 0.5 and avg_len > 25:
        return "text"
    return "categorical"


def _numeric_stats(series: pd.Series) -> dict[str, float | None]:
    num = pd.to_numeric(series, errors="coerce").dropna()
    if num.empty:
        return {}
    q1 = float(num.quantile(0.25))
    q3 = float(num.quantile(0.75))
    med = float(num.median())
    mad = float((num - med).abs().median())
    return {
        "mean": round_sig(num.mean()),
        "std": round_sig(num.std()),
        "min": round_sig(num.min()),
        "q1": round_sig(q1),
        "median": round_sig(med),
        "q3": round_sig(q3),
        "max": round_sig(num.max()),
        "skew": round_sig(num.skew()),
        "kurtosis": round_sig(num.kurt()),
        "iqr": round_sig(max(0.0, q3 - q1)),
        "p5": round_sig(float(num.quantile(0.05))),
        "p95": round_sig(float(num.quantile(0.95))),
        "mad": round_sig(mad),
    }


def _top_values(series: pd.Series, limit: int = 8) -> list[dict[str, Any]]:
    counts = series.dropna().astype(str).value_counts().head(limit)
    total = max(len(series), 1)
    return [
        {"value": str(k)[:80], "count": int(v), "pct": round_sig(v / total * 100, 3)}
        for k, v in counts.items()
    ]


def _cramers_v(x: pd.Series, y: pd.Series) -> float | None:
    from scipy.stats import chi2_contingency

    frame = pd.DataFrame({"a": x, "b": y}).dropna()
    if len(frame) < 50:
        return None
    table = pd.crosstab(frame["a"], frame["b"])
    if table.shape[0] < 2 or table.shape[1] < 2:
        return None
    table = table.loc[table.sum(axis=1) > 0, table.sum(axis=0) > 0]
    if table.shape[0] < 2 or table.shape[1] < 2:
        return None
    try:
        chi2, _, _, _ = chi2_contingency(table.values, correction=False)
    except ValueError:
        return None
    n = table.values.sum()
    denom = n * (min(table.shape) - 1)
    if denom <= 0:
        return None
    return float(math.sqrt(chi2 / denom))


def _scan_interactions(pdf: pd.DataFrame, columns: list[ColumnProfile]) -> list[Interaction]:
    """Two-way ANOVA interaction scan over the most relevant numeric target.

    This is what lets the agent say things like "region and gender interact on sales"
    without the model ever seeing a single row.
    """
    from itertools import combinations

    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    value_cols = [c for c in columns if c.dtype == "numeric" and not c.is_pii and c.n >= 100]
    value_cols.sort(key=lambda c: 0 if c.role == "target" else 1)
    if not value_cols:
        return []
    cats = [
        c.name
        for c in columns
        if c.dtype in ("categorical", "boolean") and 2 <= c.unique <= 6 and not c.is_pii
    ][:4]
    if len(cats) < 2:
        return []

    results: list[Interaction] = []
    value_col = value_cols[0]
    y = pd.to_numeric(pdf[value_col.name], errors="coerce")
    for a, b in combinations(cats, 2):
        frame = pd.DataFrame(
            {"y": y, "A": pdf[a].astype(str), "B": pdf[b].astype(str)}
        ).dropna()
        if len(frame) < 100:
            continue
        if frame["A"].nunique() < 2 or frame["B"].nunique() < 2:
            continue
        cell_counts = frame.groupby(["A", "B"], observed=True).size()
        if cell_counts.empty or int(cell_counts.min()) < 3:
            continue
        if len(frame) > 50_000:
            frame = frame.sample(50_000, random_state=42)
        try:
            model = smf.ols("y ~ C(A) * C(B)", data=frame).fit()
            table = sm.stats.anova_lm(model, typ=2)
        except (ValueError, np.linalg.LinAlgError, KeyError):
            continue
        term = "C(A):C(B)"
        if term not in table.index:
            continue
        p_value = float(table.loc[term, "PR(>F)"])
        if not np.isfinite(p_value):
            continue
        ss_inter = float(table.loc[term, "sum_sq"])
        ss_resid = float(table.loc["Residual", "sum_sq"])
        eta = ss_inter / (ss_inter + ss_resid) if (ss_inter + ss_resid) > 0 else 0.0
        if p_value > 0.05 or eta < 0.01:
            continue

        means = frame.groupby(["A", "B"], observed=True)["y"].agg(["mean", "count"]).reset_index()
        grand = float(frame["y"].mean())
        mean_a = frame.groupby("A", observed=True)["y"].mean()
        mean_b = frame.groupby("B", observed=True)["y"].mean()
        # deviation from the additive model = the actual interaction effect
        means["expected"] = means["A"].map(mean_a) + means["B"].map(mean_b) - grand
        means["dev_signed"] = means["mean"] - means["expected"]
        # show the cell that beats its additive expectation the most; that is the
        # combination a business user should look at first
        means = means.sort_values("dev_signed", ascending=False).head(12)
        cells = [
            {
                "a": str(row["A"]),
                "b": str(row["B"]),
                "mean": round_sig(float(row["mean"])),
                "n": int(row["count"]),
            }
            for _, row in means.iterrows()
        ]
        results.append(
            Interaction(
                value=value_col.name,
                a=a,
                b=b,
                p_value=round_sig(p_value) or 0.0,
                partial_eta2=round_sig(eta) or 0.0,
                top_cells=cells,
            )
        )
    results.sort(key=lambda item: item.partial_eta2, reverse=True)
    return results[:3]


def build_profile(dataset_id: str, name: str, df: pl.DataFrame) -> DatasetProfile:
    total_rows = df.height
    sampling = total_rows > MAX_PROFILE_ROWS
    sampled = df.sample(MAX_PROFILE_ROWS, seed=42) if sampling else df
    pdf = sampled.to_pandas()
    pdf = pdf.replace([np.inf, -np.inf], np.nan)

    columns: list[ColumnProfile] = []
    issues: list[QualityIssue] = []

    for col in pdf.columns:
        s = pdf[col]
        n = int(s.notna().sum())
        missing = float(1 - n / max(len(s), 1))
        dtype = _detect_dtype(str(col), s)
        unique = int(s.nunique(dropna=True))

        cp = ColumnProfile(
            name=str(col),
            dtype=dtype,  # type: ignore[arg-type]
            missing=round_sig(missing, 3) or 0.0,
            unique=unique,
            n=n,
        )
        cp.is_pii = _is_pii(str(col), s)
        cp.sensitive = bool(SENSITIVE_NAME.search(str(col))) or cp.is_pii

        if dtype == "numeric":
            for key, value in _numeric_stats(s).items():
                setattr(cp, key, value)
            cp.flags.append("numeric")
            num = pd.to_numeric(s, errors="coerce").dropna()
            if len(num) >= 30 and num.std() > 0:
                z = (num - num.mean()) / num.std()
                outlier_rate = float((z.abs() > 4).mean())
                if outlier_rate > 0.01:
                    cp.flags.append("outliers")
                    issues.append(
                        QualityIssue(code="outliers", column=str(col), value=round_sig(outlier_rate, 3))
                    )
                # Round-7: heavy-tailed columns make mean/σ (and z-score outlier
                # rules) unreliable; flag them so the agent reports robust
                # location/spread (median, IQR, MAD, p5/p95) instead of only mean±σ.
                skew = float(num.skew())
                kurt = float(num.kurt())
                if abs(skew) > 2 or kurt > 7:
                    cp.flags.append("heavy_tail")
        elif dtype == "datetime":
            parsed = pd.to_datetime(s, errors="coerce", format="mixed")
            valid = parsed.dropna()
            if not valid.empty:
                cp.date_min = valid.min().strftime("%Y-%m-%d")
                cp.date_max = valid.max().strftime("%Y-%m-%d")
        elif dtype in ("categorical", "boolean"):
            if not cp.is_pii:
                cp.top_values = _top_values(s)
            if unique > 100:
                cp.flags.append("high_cardinality")
        elif dtype == "text" and not cp.is_pii:
            cp.top_values = _top_values(s, limit=5)

        if missing > 0.2:
            cp.flags.append("high_missing")
            issues.append(
                QualityIssue(code="high_missing", column=str(col), value=round_sig(missing, 3))
            )
        if unique <= 1:
            cp.flags.append("constant")
            issues.append(QualityIssue(code="constant", column=str(col)))
        if unique == n and n > 20 and ID_NAME.search(str(col)):
            cp.flags.append("possible_id")

        columns.append(cp)

    # ---- roles ----
    by_name = {c.name: c for c in columns}
    time_column: str | None = None
    for col in columns:
        if col.dtype == "datetime" and not col.is_pii:
            if time_column is None or DATE_NAME.search(col.name):
                time_column = col.name

    target_candidates: list[str] = []
    continuous_targets: list[str] = []
    binary_targets: list[str] = []
    for col in columns:
        if col.dtype == "numeric" and TARGET_NAME.search(col.name) and not DEMOGRAPHIC_NAME.search(col.name):
            col.role = "target"
            if col.unique > 10:
                continuous_targets.append(col.name)
            else:
                binary_targets.append(col.name)
        elif (
            col.dtype in ("categorical", "boolean")
            and col.unique == 2
            and BINARY_TARGET_NAME.search(col.name)
            and not DEMOGRAPHIC_NAME.search(col.name)
        ):
            col.role = "target"
            binary_targets.append(col.name)
        elif ID_NAME.search(col.name) and col.unique >= max(20, 0.9 * max(col.n, 1)):
            col.role = "id"
        elif "possible_id" in col.flags:
            col.role = "id"
    if time_column:
        by_name[time_column].role = "time"

    # continuous, business-relevant targets first; binary flags last
    def target_rank(name: str) -> tuple[int, int]:
        col = by_name[name]
        continuous = 1 if col.unique > 10 else 0
        strong = 1 if TARGET_STRONG.search(name) else 0
        return (-continuous, -strong)

    target_candidates = continuous_targets + binary_targets
    target_candidates.sort(key=target_rank)
    target_candidates = list(dict.fromkeys(target_candidates))[:5]

    # ---- duplicates ----
    dup_sample = int(pdf.duplicated().sum())
    duplicate_rows = (
        int(round(dup_sample * (total_rows / max(len(pdf), 1)))) if sampling else dup_sample
    )
    if duplicate_rows > 0:
        issues.append(QualityIssue(code="duplicates", value=duplicate_rows, severity="info"))

    # ---- correlations ----
    num_cols = [
        c.name for c in columns if c.dtype == "numeric" and c.role != "id" and c.n >= 30 and not c.is_pii
    ]
    correlations: list[Correlation] = []
    if len(num_cols) >= 2:
        numeric = pdf[num_cols].apply(pd.to_numeric, errors="coerce")
        matrix = numeric.corr(method="pearson", min_periods=30)
        pairs: list[Correlation] = []
        for i, a in enumerate(num_cols):
            for b in num_cols[i + 1 :]:
                value = matrix.loc[a, b]
                if pd.notna(value) and abs(float(value)) >= 0.25:
                    pairs.append(
                        Correlation(
                            a=a,
                            b=b,
                            value=round_sig(float(value), 3) or 0.0,
                            n=int(numeric[[a, b]].dropna().shape[0]),
                            method="pearson",
                        )
                    )
        correlations = sorted(pairs, key=lambda c: abs(c.value), reverse=True)[:12]

    # ---- categorical associations ----
    cat_cols = [
        c.name
        for c in columns
        if c.dtype in ("categorical", "boolean") and 2 <= c.unique <= 15 and not c.is_pii
    ]
    associations: list[Correlation] = []
    for i, a in enumerate(cat_cols):
        for b in cat_cols[i + 1 :]:
            value = _cramers_v(pdf[a], pdf[b])
            if value is not None and value >= 0.2:
                associations.append(
                    Correlation(
                        a=a, b=b, value=round_sig(value, 3) or 0.0, n=len(pdf), method="cramers_v"
                    )
                )
    associations = sorted(associations, key=lambda c: abs(c.value), reverse=True)[:8]

    # ---- interaction scan (region x gender style findings) ----
    interactions = _scan_interactions(pdf, columns)

    # ---- quality score ----
    penalty = 0
    penalty += 8 * sum(1 for i in issues if i.code == "high_missing")
    penalty += 3 * sum(1 for i in issues if i.code == "outliers")
    penalty += 2 * sum(1 for i in issues if i.code == "constant")
    penalty += 5 if duplicate_rows > 0 else 0
    penalty += 3 * sum(1 for c in columns if "high_cardinality" in c.flags)
    quality_score = max(0, min(100, 100 - penalty))

    return DatasetProfile(
        dataset_id=dataset_id,
        name=name,
        rows=total_rows,
        cols=len(columns),
        memory_mb=round(df.estimated_size() / 1_048_576, 2),
        duplicate_rows=duplicate_rows,
        columns=columns,
        correlations=correlations,
        associations=associations,
        interactions=interactions,
        time_column=time_column,
        target_candidates=target_candidates,
        quality_score=quality_score,
        issues=issues,
    )


def _digest_level(level: str) -> str:
    # Canonicalize legacy labels at the single digest boundary.  In particular
    # the old ``aggregate`` compatibility label used to bypass L2's raw-label
    # anonymisation and emit original top values.  Unknown input fails closed.
    return normalize_base_level(level)


def build_digest(
    profile: DatasetProfile,
    alias_map=None,
    level: str = "aggregate",
    min_cell: int = 5,
) -> dict[str, Any]:
    """Compact, level-aware dataset card (roughly < 900 tokens).

    Round-5 fixes:

    * ``schema`` really is structure-only (names/types/role, rows/cols); it no
      longer carries statistics, top values or quality issues (P-3/P-4 static).
    * PII columns carry only alias + ``redacted: true`` (no unique/missing).
    * high-cardinality categories are anonymised (``c1..``) and small
      categories (count < ``min_cell``) are dropped (P-7).
    * ``strict`` coarsens numbers to 2 significant digits, masks the dataset
      name, drops top values / issue messages, and keeps aliases for all
      columns (handled by ``build_alias_map``).
    """
    level = _digest_level(level)
    try:
        min_cell = max(5, int(min_cell or 5))
    except (TypeError, ValueError):
        min_cell = 5

    def alias(name: str) -> str:
        return alias_map.to_wire_name(name) if alias_map else name

    rows = max(profile.rows or 0, 0)

    if level in ("schema", "L0"):
        return {
            "dataset": {"rows": rows, "cols": profile.cols},
            "columns": [
                {"name": alias(c.name), "type": c.dtype, "role": c.role} for c in profile.columns
            ],
            "time_column": alias(profile.time_column) if profile.time_column else None,
            "target_candidates": [alias(t) for t in profile.target_candidates],
        }

    def coarsen(value: Any) -> Any:
        if level in ("strict", "L1") and isinstance(value, (int, float)) and not isinstance(value, bool):
            return round_sig(float(value), 2)
        return value

    def top_entries(c: ColumnProfile) -> tuple[list[dict[str, Any]], int, bool]:
        """Return (entries, suppressed_count, anonymised)."""
        if level in ("strict", "L1") or not c.top_values:
            return [], 0, False
        if level == "L2":
            # L2 is precise statistics, not original category labels (L3).
            entries = c.top_values[:5]
            kept = [t for t in entries if int(t.get("count", 0)) >= min_cell]
            suppressed = len(entries) - len(kept)
            return [
                {"cat": f"c{i + 1}", "n": int(t["count"])} for i, t in enumerate(kept)
            ], suppressed, True
        high_card = c.unique > 50 or (rows > 0 and c.unique / rows > 0.5)
        entries = c.top_values[:5]
        kept = [t for t in entries if int(t.get("count", 0)) >= min_cell]
        suppressed = len(entries) - len(kept)
        if high_card:
            return [
                {"cat": f"c{i + 1}", "n": int(t["count"])} for i, t in enumerate(kept)
            ], suppressed, True
        return [{"v": str(t["value"])[:24], "n": int(t["count"])} for t in kept], suppressed, False

    columns: list[dict[str, Any]] = []
    for c in profile.columns:
        from .consent import is_hard_protected

        if c.is_pii or is_hard_protected(c.name):
            columns.append(
                {"name": alias(c.name), "type": "redacted", "role": c.role, "redacted": True}
            )
            continue
        item: dict[str, Any] = {"name": alias(c.name), "type": c.dtype, "role": c.role}
        item["missing_pct"] = round_sig(c.missing * 100, 2)
        item["unique"] = c.unique
        if c.dtype == "numeric":
            stats = {
                k: getattr(c, k)
                for k in ("mean", "std", "min", "median", "max", "skew", "kurtosis", "iqr", "p95")
                if getattr(c, k) is not None
            }
            if level in ("strict", "L1"):
                stats = {k: round_sig(v, 2) for k, v in stats.items()}
            item["stats"] = stats
        if level not in ("strict", "L1"):
            top, suppressed, anonymised = top_entries(c)
            if top:
                item["top"] = top
            if suppressed:
                item["top_suppressed"] = suppressed
            if anonymised:
                item["top_labels"] = "anonymized"
        flags = [f for f in c.flags if f != "numeric"]
        if flags:
            item["flags"] = flags
        columns.append(item)

    from .consent import is_hard_protected

    pii_cols = {c.name for c in profile.columns if c.is_pii or is_hard_protected(c.name)}
    issues: list[dict[str, Any]] = []
    for issue in profile.issues[:10]:
        if level in ("strict", "L1", "L2"):
            item: dict[str, Any] = {"code": issue.code, "severity": issue.severity}
            if issue.column:
                item["column"] = alias(str(issue.column))
        else:
            item = issue.model_dump(exclude_none=True)
            if item.get("column"):
                # Issue magnitudes on PII columns are still statistics about
                # sensitive data: drop the value, keep only the column alias.
                if issue.column in pii_cols:
                    item.pop("value", None)
                item["column"] = alias(str(item["column"]))
        issues.append(item)

    dataset: dict[str, Any] = {
        "name": profile.name if level == "aggregate" else "<dataset>",
        "rows": rows,
        "cols": profile.cols,
        "quality_score": profile.quality_score,
        "duplicate_rows": profile.duplicate_rows,
    }

    def r2(value: Any) -> Any:
        return round_sig(float(value), 2) if (level in ("strict", "L1") and value is not None) else value

    return {
        "dataset": dataset,
        "columns": columns,
        "correlations": [
            {"a": alias(c.a), "b": alias(c.b), "r": r2(c.value)} for c in profile.correlations[:8]
        ],
        "associations": [
            {"a": alias(c.a), "b": alias(c.b), "cramers_v": r2(c.value)}
            for c in profile.associations[:6]
        ],
        "interactions": [
            {
                "value": alias(i.value),
                "a": alias(i.a),
                "b": alias(i.b),
                "p": r2(i.p_value),
                "eta2": r2(i.partial_eta2),
            }
            for i in profile.interactions[:2]
        ],
        "time_column": alias(profile.time_column) if profile.time_column else None,
        "target_candidates": [alias(t) for t in profile.target_candidates],
        "issues": issues,
    }
