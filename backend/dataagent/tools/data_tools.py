from __future__ import annotations

import json
import math
import re
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from ..models import ToolResult
from ..profiling import ID_NAME, build_digest, round_sig
from .helpers import (
    ensure_not_pii,
    json_safe,
    numeric_columns,
    pii_names,
    require_column,
    save_table,
    table_dict,
)
from .registry import ToolContext, tool


# --------------------------------------------------------------------------- level helpers
def _issue_value(ctx: ToolContext, issue) -> float | None:
    """Quality-issue magnitudes are aggregate statistics: withhold them for PII
    columns and in schema-only mode."""
    if ctx.broker.level in ("schema", "L0"):
        return None
    if issue.column and issue.column in pii_names(ctx):
        return None
    return round_sig(issue.value) if issue.value is not None else None


def _round_stat(ctx: ToolContext, value):
    """aggregate keeps 4 significant digits; strict coarsens them to 2."""
    if value is None:
        return None
    return round_sig(value, 2) if ctx.broker.level in ("strict", "L1") else round_sig(value)


_AGG_FUNCS = r"(?:count|sum|avg|mean|min|max|median|stddev|std|var|variance|approx_count_distinct|count_distinct)"
_AGG_CALL_RE = re.compile(r"\b" + _AGG_FUNCS + r"\s*\(", re.I)
_GROUP_BY_RE = re.compile(r"\bgroup\s+by\b", re.I)
_IDENT_TOKEN_RE = re.compile(
    r'[A-Za-z_][A-Za-z0-9_]*|"[^"]+"|`[^`]+`|[\u4e00-\u9fff][\u4e00-\u9fffA-Za-z0-9_]*'
)
_CLAUSE_END = r"(?=\b(?:group\s+by|order\s+by|having|limit|offset|union|intersect|except)\b|$)"


def _strip_sql_noise(sql: str) -> str:
    """Remove comments and string literals before structural checks."""
    out = re.sub(r"--[^\n]*", " ", sql)
    out = re.sub(r"/\*.*?\*/", " ", out, flags=re.S)
    return re.sub(r"'(?:[^']|'')*'", "''", out)


def _has_ident(code: str, name: str) -> bool:
    """Match a column identifier (bare or quoted, optionally table-qualified)."""
    return (
        re.search(r'(?<![\w])["`]?' + re.escape(name) + r'["`]?(?![\w])', code, re.I)
        is not None
    )


def _pii_in_aggregate(code: str, name: str) -> bool:
    """True when a reference to `name` sits inside an aggregate call."""
    pat = (
        r"\b" + _AGG_FUNCS + r"\s*\(\s*(?:distinct\s+)?(?:[A-Za-z_][\w]*\.)?[\"`]?"
        + re.escape(name) + r"[\"`]?\s*\)"
    )
    return re.search(pat, code, re.I) is not None


def _clause_idents(code: str, keyword: str) -> list[str]:
    m = re.search(r"\b" + keyword + r"\b(.*?)" + _CLAUSE_END, code, re.I | re.S)
    if not m:
        return []
    return [t.strip('"`') for t in _IDENT_TOKEN_RE.findall(m.group(1))]


# --------------------------------------------------------------------------- dataset card
class DescribeParams(BaseModel):
    include_correlations: bool = Field(True, description="是否包含相关性与关联分析")


@tool(
    "describe_dataset",
    category="data",
    title_zh="数据集画像",
    title_en="Dataset profile",
    description=(
        "Return the dataset card: shape, column types/roles, missing rates, distribution stats, "
        "top categories, top correlations and quality issues. Call this first when you need context."
    ),
    params=DescribeParams,
    cost="low",
    produces=("table",),
)
def describe_dataset(ctx: ToolContext, p: DescribeParams) -> ToolResult:
    profile = ctx.profile()
    digest = build_digest(
        profile, ctx.alias_map, level=ctx.broker.level, min_cell=ctx.broker.min_cell
    )
    if not p.include_correlations:
        digest.pop("correlations", None)
        digest.pop("associations", None)

    targets = [ctx.alias_map.to_wire_name(t) for t in profile.target_candidates]
    time_name = ctx.alias_map.to_wire_name(profile.time_column) if profile.time_column else "none"
    summary = (
        f"{profile.rows} rows x {profile.cols} cols; quality {profile.quality_score}/100; "
        f"targets={targets or 'none'}; time={time_name}"
    )
    issues = [
        {
            "code": i.code,
            "column": ctx.alias_map.to_wire_name(i.column or ""),
            "value": _issue_value(ctx, i),
        }
        for i in profile.issues[:10]
    ]
    return ToolResult(
        summary=summary,
        wire={**digest, "quality_issues": issues},
        ui={"profile": profile.model_dump()},
    )


# --------------------------------------------------------------------------- column detail
class ColumnParams(BaseModel):
    column: str = Field(description="Column name as shown in the dataset card")


@tool(
    "describe_column",
    category="data",
    title_zh="单列分析",
    title_en="Describe column",
    description="Detailed statistics for one column: distribution shape, normality test, top values, missing rate.",
    params=ColumnParams,
    cost="low",
    column_fields=("column",),
)
def describe_column(ctx: ToolContext, p: ColumnParams) -> ToolResult:
    from scipy import stats as st

    df = ctx.pdf()
    require_column(df, p.column)
    level = ctx.broker.level
    min_cell = ctx.broker.min_cell
    s = df[p.column]
    missing = float(s.isna().mean())
    unique = int(s.nunique(dropna=True))
    wire_name = ctx.alias_map.to_wire_name(p.column)
    pii = p.column in pii_names(ctx)
    profile = ctx.profile()
    col_meta = next((c for c in profile.columns if c.name == p.column), None)
    role = col_meta.role if col_meta else "feature"

    if level in ("schema", "L0"):
        # Schema-only mode: names, types and roles; no counts or distributions.
        return ToolResult(
            summary=f"{wire_name}: schema-level metadata only (no statistics)",
            wire={
                "column": wire_name,
                "type": "redacted" if pii else (col_meta.dtype if col_meta else "unknown"),
                "role": role,
                "redacted": pii,
            },
            ui={"redacted": pii},
        )

    if pii:
        return ToolResult(
            summary=f"{wire_name}: PII column; values and value distributions are redacted (only n/missing/unique are returned)",
            wire={
                "column": wire_name,
                "redacted": True,
                "n": int(s.notna().sum()),
                "missing_pct": round_sig(missing * 100, 3),
                "unique": unique,
            },
            ui={"redacted": True},
        )
    out: dict = {
        "column": wire_name,
        "n": int(s.notna().sum()),
        "unique": unique,
        "missing_pct": round_sig(missing * 100, 3),
    }

    num = pd.to_numeric(s, errors="coerce")
    if num.notna().sum() >= max(5, 0.5 * len(s)):
        valid = num.dropna()
        out["type"] = "numeric"
        stats = {
            "mean": valid.mean(),
            "std": valid.std(),
            "min": valid.min(),
            "q1": valid.quantile(0.25),
            "median": valid.median(),
            "q3": valid.quantile(0.75),
            "max": valid.max(),
            "skew": valid.skew(),
            "kurtosis": valid.kurt(),
            "cv": valid.std() / valid.mean() if valid.mean() else None,
            # Round-7 robust spread: heavy-tailed columns need median/IQR/MAD
            # and p5/p95 rather than mean±σ.
            "iqr": float(valid.quantile(0.75) - valid.quantile(0.25)),
            "mad": float((valid - valid.median()).abs().median()),
            "p5": float(valid.quantile(0.05)),
            "p95": float(valid.quantile(0.95)),
        }
        out["stats"] = {k: _round_stat(ctx, v) for k, v in stats.items()}
        skew_v = float(valid.skew())
        kurt_v = float(valid.kurt())
        out["heavy_tail"] = bool(valid.size >= 30 and (abs(skew_v) > 2 or kurt_v > 7))
        if out["heavy_tail"] and level not in ("strict", "L1"):
            out["note"] = (
                "heavy-tail: prefer median/IQR/MAD or p5/p95 over mean±σ; "
                "z-score outlier rules are unreliable here"
            )
        if valid.size <= 5000 and level not in ("strict", "L1"):
            normal_p = float(st.shapiro(valid).pvalue)
            out["normality_p"] = round_sig(normal_p)
            out["normal_at_0.05"] = normal_p > 0.05
    else:
        counts = s.astype(str).value_counts().head(12)
        out["type"] = "categorical"
        if level in ("strict", "L1"):
            out["top_values"] = []
            out["note"] = "top values withheld at strict privacy level"
        elif level == "L2":
            # Canonical L2 is precise statistics, not original category labels
            # (those require an explicit L3 grant).  Keep only anonymised
            # labels and cells that pass the minimum-cell threshold.
            kept = [int(v) for v in counts.values if int(v) >= min_cell]
            out["top_values"] = [
                {"value": f"c{i + 1}", "count": int(v)} for i, v in enumerate(kept[:12])
            ]
            out["top_suppressed"] = int(len(counts) - len(kept))
            out["note"] = "category labels anonymised as c1..cN at L2; use explicit L3 consent for original labels"
        elif unique > 50:
            # High-cardinality labels are anonymised; cells below min_cell are suppressed.
            kept = [int(v) for v in counts.values if int(v) >= min_cell]
            out["top_values"] = [
                {"value": f"c{i + 1}", "count": int(v)} for i, v in enumerate(kept[:12])
            ]
            out["top_suppressed"] = int(len(counts) - len(kept))
            out["note"] = "high-cardinality labels anonymised as c1..cN; cells with count < min_cell suppressed"
        else:
            kept = [int(v) for v in counts.values if int(v) >= min_cell]
            out["top_values"] = [
                {
                    "value": str(k)[:60],
                    "count": int(v),
                    "pct": round_sig(v / max(len(s), 1) * 100, 3),
                }
                for k, v in counts.items()
                if int(v) >= min_cell
            ]
            out["top_suppressed"] = int(len(counts) - len(kept))
            if out["top_suppressed"]:
                out["note"] = "cells with count < min_cell suppressed"

    ui = {"detail": out}
    return ToolResult(summary=f"{wire_name}: {out['type']}, n={out['n']}, unique={unique}", wire=out, ui=ui)


# --------------------------------------------------------------------------- SQL
class SqlParams(BaseModel):
    sql: str = Field(description="Read-only SELECT query. The dataset is available as table `data`.")
    limit: int = Field(100, ge=1, le=500)


_BLOCKED_SQL = re.compile(
    r"\b(attach|detach|install|load|copy|pragma|export|import|create|insert|update|delete|drop|alter"
    r"|read_parquet|read_csv|read_json|read_parquet_metadata|glob|system)\b",
    re.I,
)


@tool(
    "sql_query",
    category="data",
    title_zh="SQL 查询",
    title_en="SQL query",
    description=(
        "Run a read-only DuckDB SQL query against the dataset (table name: data). "
        "Use it for aggregation, filtering and joins. Returns at most `limit` rows."
    ),
    params=SqlParams,
    cost="low",
)
def sql_query(ctx: ToolContext, p: SqlParams) -> ToolResult:
    # Defence in depth: even a direct import cannot execute free-form SQL for
    # the model.  Field-level allow-lists cannot make GROUP BY / range /
    # equality-count SQL safe against reconstruction of row values.
    raise ValueError(
        "sql_query 已在模型工具边界停用：自由 SQL 无法保证不重建行级值或读取受保护字段；"
        "请改用 aggregate/describe_column 等受控摘要工具"
    )
    import duckdb

    sql = p.sql.strip().rstrip(";")
    if not re.match(r"^(select|with|describe|show)\b", sql, re.I):
        raise ValueError("只允许 SELECT / WITH 查询")
    if _BLOCKED_SQL.search(sql):
        raise ValueError("查询包含被禁止的关键字（只读模式下不允许 DDL/DML 或文件访问）")

    code = _strip_sql_noise(sql)
    profile = ctx.profile()
    pii = {c.name for c in profile.columns if c.is_pii}
    high_card = {
        c.name
        for c in profile.columns
        if c.unique > 50 or (profile.rows and c.unique / max(profile.rows, 1) > 0.5)
    }
    numeric_cols = {c.name for c in profile.columns if c.dtype == "numeric"}
    # Round-7: numeric high-card columns are legitimate for range filters
    # (WHERE) and numeric grouping/bucketing (GROUP BY): both still return
    # aggregates only, never raw rows.  High-card identifiers (numeric or not)
    # and high-card non-numeric labels remain blocked to prevent row-level
    # lookups through GROUP BY / WHERE.
    id_like = {name for name in high_card if ID_NAME.search(name)}
    is_describe = bool(re.match(r"^(describe|show)\b", sql, re.I))
    if not is_describe:
        # P-13/P-1: aggregate-only SQL. Row-level reads, OFFSET paging and
        # PII outside aggregate calls are rejected before anything is executed.
        if re.search(r"\boffset\b", code, re.I):
            raise ValueError(
                "sql_query 不允许分页（OFFSET）：逐行翻页读取被禁止，请改用聚合/分组汇总"
            )
        has_agg = _AGG_CALL_RE.search(code) is not None
        has_group = _GROUP_BY_RE.search(code) is not None
        if not has_agg and not has_group:
            raise ValueError(
                "sql_query 仅允许聚合/分组汇总查询：必须包含聚合函数（COUNT/SUM/AVG/MIN/MAX 等）"
                "或 GROUP BY，不能直接返回明细行"
            )
        for name in sorted(pii):
            if _has_ident(code, name) and not _pii_in_aggregate(code, name):
                raise ValueError(
                    f"隐私保护：PII 列「{ctx.alias_map.to_wire_name(name)}」只能用于聚合统计"
                    "（如 COUNT/SUM），不能出现在明细投影、WHERE、GROUP BY、ORDER BY 或字符串函数中"
                )
        for keyword in ("where", "group by"):
            for ident in _clause_idents(code, keyword):
                if ident not in high_card:
                    continue
                numeric_ok = ident in numeric_cols and ident not in id_like
                if numeric_ok:
                    continue
                wire_name = ctx.alias_map.to_wire_name(ident)
                if keyword == "where":
                    raise ValueError(
                        f"sql_query 禁止行级定位：WHERE 使用了高基数非数值/标识列「{wire_name}」；"
                        "数值列可用范围筛选（如 WHERE 数值列 > 阈值）；非数值高基数列请改用 "
                        "COUNT/AVG 等聚合统计，或 aggregate/describe_column/outlier_scan 等专用工具"
                    )
                raise ValueError(
                    f"sql_query 禁止行级定位：GROUP BY 使用了高基数非数值/标识列「{wire_name}」；"
                    "数值列可分箱后分组（如 ROUND(COL/10)*10 或 CAST(COL/10 AS INT)），"
                    "非数值高基数列请改用低基数分组或聚合统计"
                )

    fetch_limit = max(1, min(int(p.limit), 200))
    con = duckdb.connect()
    try:
        con.register("data", ctx.pldf().to_arrow())
        result = con.execute(f"SELECT * FROM ({sql}) AS _q LIMIT {fetch_limit}")
        rows = result.fetchall()
        columns = [d[0] for d in result.description]
    except Exception as exc:  # noqa: BLE001 - surface a model-actionable SQL error
        message = str(exc).strip().splitlines()[0][:240] if str(exc).strip() else type(exc).__name__
        raise ValueError(
            f"SQL 执行失败：{message}；请检查列名是否用双引号包裹（含括号/空格/中文的列名必须加引号），"
            "并确认聚合结果列有别名（如 COUNT(*) AS n）"
        ) from exc
    finally:
        con.close()

    body = {
        "columns": columns,
        "rows": [[json_safe(v) for v in row] for row in rows[:30]],
        "returned": len(rows),
        "truncated": len(rows) >= fetch_limit,
    }
    pii = pii_names(ctx)
    wire_rows: list[list] = []
    for row in rows[:10]:
        values: list = []
        for column, value in zip(columns, row, strict=False):
            values.append("[redacted]" if column in pii else ctx.broker.sanitize(json_safe(value)))
        wire_rows.append(values)
    wire_body = {
        # Result labels (e.g. "count(客户姓名)") are scrubbed through the alias map too,
        # so aggregate expressions cannot leak real PII column names back to the model.
        "columns": [ctx.alias_map.scrub_text(c) for c in columns],
        "rows": wire_rows,
        "row_count": len(rows),
        "rows_returned": len(wire_rows),
        "truncated": len(rows) >= fetch_limit,
        "limit": fetch_limit,
        "note": (
            "aggregate/grouped results only; at most 10 rows are shown to the model; "
            "PII columns are redacted; OFFSET and row-level queries are blocked; "
            "numeric high-card columns are allowed in WHERE range filters and GROUP BY "
            "(aggregates only), while high-card labels/IDs stay blocked"
        ),
    }
    return ToolResult(
        summary=f"SQL returned {len(rows)} aggregate rows, {len(columns)} columns",
        wire={"query_result": wire_body},
        ui={"table": {**body, "rows": [[json_safe(v) for v in row] for row in rows], "total_rows": len(rows)}},
    )


# --------------------------------------------------------------------------- quality
class EmptyParams(BaseModel):
    pass


@tool(
    "quality_report",
    category="data",
    title_zh="数据质量检查",
    title_en="Data quality report",
    description="Summarize missing values, duplicates, constant columns, outliers and cardinality problems.",
    params=EmptyParams,
    cost="low",
)
def quality_report(ctx: ToolContext, _: EmptyParams) -> ToolResult:
    profile = ctx.profile()
    issues = [
        {
            "code": i.code,
            "column": ctx.alias_map.to_wire_name(i.column or ""),
            "value": _issue_value(ctx, i),
            "severity": i.severity,
        }
        for i in profile.issues
    ]
    by_code: dict[str, int] = {}
    for issue in issues:
        by_code[issue["code"]] = by_code.get(issue["code"], 0) + 1
    metrics = []
    for column in profile.columns:
        entry = {
            "column": ctx.alias_map.to_wire_name(column.name),
            "pii": bool(column.is_pii),
            "n_total": int(profile.rows),
            "n_valid": int(column.n),
            "n_missing": int(round(column.missing * profile.rows)),
            "missing_pct": (
                round_sig(column.missing * 100, 2)
                if ctx.broker.level in ("strict", "L1")
                else round_sig(column.missing * 100, 3)
            ),
            "n_unique": int(column.unique),
        }
        metrics.append(entry)
    return ToolResult(
        summary=f"quality score {profile.quality_score}/100, {len(issues)} issues",
        wire={
            "quality_score": profile.quality_score,
            "issue_counts": by_code,
            "issues": issues[:20],
            "duplicate_rows": profile.duplicate_rows,
            "metrics": metrics,
            "note": (
                "metrics are per-column counts/rates (no values); PII columns only expose "
                "n_valid/n_missing/n_unique"
            ),
        },
        ui={"issues": issues},
    )


# --------------------------------------------------------------------------- cleaning
class CleanParams(BaseModel):
    missing: Literal["auto", "none", "drop_rows", "median", "mean", "mode"] = "auto"
    duplicates: bool = True
    drop_constant: bool = True
    outlier: Literal["none", "clip", "remove"] = "remove"
    outlier_method: Literal["zscore", "iqr", "quantile"] = Field(
        "zscore",
        description=(
            "Outlier rule: zscore (mean±3σ clip / |z|>4 remove), iqr (1.5×IQR fence) "
            "or quantile (p_alpha..p_(1-alpha), see outlier_quantile). Use iqr/quantile "
            "for heavy-tailed columns; the applied rule is echoed in changes[].rule."
        ),
    )
    outlier_quantile: float = Field(
        0.01, ge=0.001, le=0.1, description="Two-sided tail probability for outlier_method='quantile'"
    )
    columns: list[str] | None = None
    copy_name: str | None = Field(None, description="Optional name for the new cleaned dataset")
    allow_target_processing: bool = Field(
        False,
        description=(
            "Round-10: automatic cleaning never imputes, drops or clips target-candidate columns. "
            "Set True only for an explicit request to process target columns; a warning is recorded."
        ),
    )


@tool(
    "clean_data",
    category="data",
    title_zh="数据清洗（生成副本）",
    title_en="Clean data (new copy)",
    description=(
        "Create a cleaned COPY of the dataset: auto-impute moderate missing values, remove duplicates, "
        "drop constant columns and optionally treat outliers. The original dataset is never modified. "
        "Call this whenever the user asks to clean, deduplicate, impute or prepare a copy."
    ),
    params=CleanParams,
    cost="medium",
    column_fields=("columns",),
    produces=("table", "dataset"),
)
def clean_data(ctx: ToolContext, p: CleanParams) -> ToolResult:
    df = ctx.pdf().copy()
    before = len(df)
    before_profile = ctx.store.get_profile(ctx.dataset_id)
    before_cols = int(df.shape[1])
    duplicates_before = int(df.duplicated().sum())
    actions: list[str] = []
    notes: list[str] = []
    changes: list[dict] = []
    target_candidates = {
        str(getattr(t, "name", t)) for t in (before_profile.target_candidates or [])
    }
    skipped_by_step: dict[str, list[str]] = {}

    def _mark_skipped(step: str, column: str) -> None:
        bucket = skipped_by_step.setdefault(step, [])
        if str(column) not in bucket:
            bucket.append(str(column))

    def _protect_target(column: str) -> bool:
        return column in target_candidates and not p.allow_target_processing

    selected_cols = list(dict.fromkeys(p.columns or list(df.columns)))
    for column in selected_cols:
        require_column(df, column)
    selected_set = set(selected_cols)

    if p.drop_constant:
        constant = []
        for c in df.columns:
            if c in selected_set and df[c].nunique(dropna=False) <= 1:
                if _protect_target(str(c)):
                    _mark_skipped("drop_constant", str(c))
                    continue
                constant.append(c)
        if constant:
            df = df.drop(columns=constant)
            actions.append(f"drop_constant:{len(constant)}")
            changes.append(
                {"kind": "drop_constant", "count": len(constant), "columns": [str(c) for c in constant]}
            )

    if p.duplicates:
        before_dup = len(df)
        df = df.drop_duplicates()
        removed = before_dup - len(df)
        if removed:
            actions.append(f"dedupe:{removed}")
            changes.append({"kind": "dedupe", "count": removed})

    target_cols = [c for c in selected_cols if c in df.columns]
    if p.missing != "none":
        if p.missing == "drop_rows":
            before_rows = len(df)
            drop_subset: list[str] = []
            for col in target_cols:
                if _protect_target(str(col)):
                    if int(df[col].isna().sum()) > 0:
                        _mark_skipped("missing_drop_rows", str(col))
                    continue
                drop_subset.append(col)
            df = df.dropna(subset=drop_subset) if drop_subset else df
            removed_rows = before_rows - len(df)
            if removed_rows:
                actions.append(f"missing:drop_rows:{removed_rows}")
                changes.append(
                    {
                        "kind": "drop_missing_rows",
                        "count": removed_rows,
                        "columns": [str(c) for c in target_cols],
                    }
                )
        else:
            filled: dict[str, int] = {}
            dropped: dict[str, float] = {}
            for col in target_cols:
                missing_count = int(df[col].isna().sum())
                if missing_count == 0:
                    continue
                if _protect_target(str(col)):
                    # Round-10 A-04: never fabricate labels for a target candidate
                    # through automatic/default imputation.
                    _mark_skipped(f"missing_{p.missing}", str(col))
                    continue
                if str(col) in target_candidates:
                    notes.append(f"target_processed_explicitly:missing:{col}")
                rate = missing_count / max(len(df), 1)

                if p.missing == "auto" and rate > 0.6:
                    # A column missing more than 60% cannot support reliable analysis;
                    # drop it from the copy and record the decision.
                    dropped[str(col)] = rate
                    continue

                if p.missing == "auto":
                    num = pd.to_numeric(df[col], errors="coerce")
                    observed = df[col].notna()
                    parsed_rate = num[observed].notna().mean() if observed.any() else 0.0
                    is_numeric = pd.api.types.is_numeric_dtype(df[col]) or parsed_rate == 1.0
                    if is_numeric and num[observed].notna().all():
                        df[col] = num.fillna(num.median())
                        filled[str(col)] = missing_count
                    else:
                        modes = df[col].mode(dropna=True)
                        observed = int(df[col].notna().sum())
                        unique = int(df[col].nunique(dropna=True))
                        if modes.empty:
                            dropped[str(col)] = rate
                            continue
                        if unique > 20 or (observed > 0 and unique / observed > 0.5):
                            # High-cardinality categorical: a random observed value is a
                            # poor fill, so use an explicit "unknown" category instead.
                            df[col] = df[col].fillna("未知" if ctx.locale != "en" else "Unknown")
                        else:
                            df[col] = df[col].fillna(modes.iloc[0])
                        filled[str(col)] = missing_count
                    continue

                if p.missing in ("median", "mean"):
                    num = pd.to_numeric(df[col], errors="coerce")
                    observed = df[col].notna()
                    if num[observed].notna().sum() != int(observed.sum()):
                        notes.append(f"skipped_mixed_type:{col}")
                        continue
                    if num.notna().sum() == 0:
                        notes.append(f"skipped_non_numeric:{col}")
                        continue
                    fill = num.median() if p.missing == "median" else num.mean()
                    df[col] = num.fillna(fill)
                    filled[str(col)] = missing_count
                elif p.missing == "mode":
                    modes = df[col].mode(dropna=True)
                    if not modes.empty:
                        df[col] = df[col].fillna(modes.iloc[0])
                        filled[str(col)] = missing_count

            if dropped:
                df = df.drop(columns=list(dropped))
                actions.append(f"drop_high_missing:{len(dropped)}")
                changes.append(
                    {
                        "kind": "drop_high_missing",
                        "count": len(dropped),
                        "columns": list(dropped),
                        "rates": {k: round(v * 100, 1) for k, v in dropped.items()},
                    }
                )

            if filled:
                total_filled = int(sum(filled.values()))
                label = "auto" if p.missing == "auto" else p.missing
                actions.append(f"missing:{label}:{total_filled}")
                changes.append(
                    {
                        "kind": "fill_missing",
                        "count": total_filled,
                        "columns": list(filled),
                        "per_column": filled,
                    }
                )

    if p.outlier != "none":
        outlier_values = 0
        outlier_rows = 0
        outlier_columns: dict[str, int] = {}
        numeric_targets = [c for c in (p.columns or numeric_columns(df)) if c in df.columns]
        if p.columns is None:
            # Only treat columns the profiler actually flags as containing
            # outliers (>1% beyond |z|>4). Otherwise IDs and skewed-but-valid
            # columns get repeatedly trimmed without improving quality.
            flagged = {
                str(column.name)
                for column in before_profile.columns
                if "outliers" in column.flags
            }
            numeric_targets = [c for c in numeric_targets if str(c) in flagged]
        protected_outliers = [c for c in numeric_targets if _protect_target(str(c))]
        if protected_outliers:
            for col in protected_outliers:
                _mark_skipped("outlier", str(col))
            numeric_targets = [c for c in numeric_targets if str(c) not in protected_outliers]
        if p.allow_target_processing:
            explicit_outliers = [str(c) for c in numeric_targets if str(c) in target_candidates]
            if explicit_outliers:
                notes.append("target_processed_explicitly:outlier:" + ",".join(explicit_outliers))

        def _fence(s: pd.Series) -> tuple[float, float] | None:
            """Return the (lo, hi) fence for the selected rule/method."""
            if p.outlier_method == "iqr":
                q1 = float(s.quantile(0.25))
                q3 = float(s.quantile(0.75))
                iqr = q3 - q1
                if not np.isfinite(iqr) or iqr <= 0:
                    return None
                return q1 - 1.5 * iqr, q3 + 1.5 * iqr
            if p.outlier_method == "quantile":
                q = float(p.outlier_quantile)
                lo, hi = float(s.quantile(q)), float(s.quantile(1 - q))
                if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
                    return None
                return lo, hi
            mean = float(s.mean())
            std = float(s.std())
            if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
                return None
            k = 3.0 if p.outlier == "clip" else 4.0
            return mean - k * std, mean + k * std

        if p.outlier == "clip":
            for col in numeric_targets:
                s = pd.to_numeric(df[col], errors="coerce")
                if s.notna().sum() < 30:
                    continue
                fence = _fence(s)
                if fence is None:
                    continue
                lo, hi = fence
                outside = int(((s < lo) | (s > hi)).sum())
                if outside == 0:
                    continue
                outlier_columns[str(col)] = outside
                outlier_values += outside
                df[col] = s.clip(lo, hi)
        else:
            # Remove rows outside the fence in one fixed pass. Recomputing the
            # fence after row removal would keep trimming legitimate tail
            # observations on repeated cleaning; cleanup must be deterministic
            # and idempotent.
            keep = pd.Series(True, index=df.index)
            pass_columns: dict[str, int] = {}
            for col in numeric_targets:
                if col not in df.columns:
                    continue
                s = pd.to_numeric(df[col], errors="coerce")
                if s.notna().sum() < 30:
                    continue
                fence = _fence(s)
                if fence is None:
                    continue
                lo, hi = fence
                good = s.isna() | ((s >= lo) & (s <= hi))
                bad_count = int((~good).sum())
                if bad_count:
                    pass_columns[str(col)] = bad_count
                    keep &= good
            removed = int((~keep).sum())
            if removed:
                outlier_rows += removed
                for name, count in pass_columns.items():
                    outlier_columns[name] = outlier_columns.get(name, 0) + count
                df = df[keep]
            outlier_values = outlier_rows
        if outlier_columns:
            rule_desc = {
                "zscore": "mean±3σ clip / |z|>4 remove",
                "iqr": "q1-1.5×IQR .. q3+1.5×IQR",
                "quantile": (
                    f"p{float(p.outlier_quantile) * 100:g} .. "
                    f"p{(1 - float(p.outlier_quantile)) * 100:g}"
                ),
            }[p.outlier_method]
            actions.append(f"outlier:{p.outlier}[{p.outlier_method}]:{outlier_values}")
            changes.append(
                {
                    "kind": "outliers",
                    "count": outlier_values,
                    "columns": list(outlier_columns),
                    "per_column": outlier_columns,
                    "method": p.outlier,
                    "outlier_method": p.outlier_method,
                    "rule": rule_desc,
                    "removed_rows": outlier_rows,
                }
            )

    # Imputation can make previously distinct rows identical; dedupe again so the
    # cleaned copy never carries duplicates introduced by filling missing values.
    if p.duplicates:
        before_final = len(df)
        df = df.drop_duplicates()
        extra_duplicates = before_final - len(df)
        if extra_duplicates:
            actions.append(f"dedupe_after_fill:{extra_duplicates}")
            changes.append({"kind": "dedupe_after_fill", "count": extra_duplicates})

    if skipped_by_step:
        skipped_columns = sorted({c for cols in skipped_by_step.values() for c in cols})
        for step, cols in skipped_by_step.items():
            for col in cols:
                notes.append(f"skipped_target:{step}:{col}")
        actions.append(f"skipped_target:{len(skipped_columns)}")
        changes.append(
            {
                "kind": "skipped_target",
                "count": len(skipped_columns),
                "columns": skipped_columns,
                "steps": {step: list(cols) for step, cols in skipped_by_step.items()},
                "reason": "target_candidates are protected from automatic cleaning",
            }
        )

    if df.empty or df.shape[1] == 0:
        raise ValueError("清洗后没有剩余数据或字段，请放宽清洗条件")

    if not actions:
        actions.append("copy_only")

    df = df.reset_index(drop=True)
    suffix = "清洗后" if ctx.locale != "en" else "cleaned"
    copy_file = ctx.store.write_copy_beside_source(ctx.dataset_id, df, "副本")
    meta = ctx.store.derive(
        ctx.dataset_id,
        df,
        suffix,
        name=p.copy_name,
        source_path=str(copy_file) if copy_file else None,
        derived_kind="clean",
        derivation_rule=json.dumps(
            {"kind": "clean", "params": p.model_dump(exclude={"copy_name"})},
            sort_keys=True, ensure_ascii=False, default=str,
        )[:2000],
    )
    new_meta = meta.model_dump()
    new_meta["has_profile"] = ctx.store.profile_path(meta.id).exists()
    after_profile = ctx.store.get_profile(meta.id, refresh=True)
    duplicates_after = int(df.duplicated().sum())

    def _missing_pct(profile) -> float:
        if not profile.columns:
            return 0.0
        return round(sum(c.missing for c in profile.columns) / len(profile.columns) * 100, 1)

    missing_before = _missing_pct(before_profile)
    missing_after = _missing_pct(after_profile)
    quality_before = int(before_profile.quality_score)
    quality_after = int(after_profile.quality_score)
    high_cardinality = [
        str(column.name)
        for column in after_profile.columns
        if "high_cardinality" in column.flags
    ]

    if ctx.locale == "en":
        bits = [
            f"quality {quality_before} -> {quality_after}",
            f"{before:,} -> {len(df):,} rows",
            f"missing {missing_before}% -> {missing_after}%",
        ]
        for change in changes:
            kind = change["kind"]
            count = change["count"]
            if kind == "dedupe":
                bits.append(f"removed {count:,} duplicate rows")
            elif kind == "dedupe_after_fill":
                bits.append(f"removed {count:,} duplicates created by imputation")
            elif kind == "fill_missing":
                bits.append(f"filled {count:,} missing cells in {len(change.get('columns', []))} columns")
            elif kind == "drop_constant":
                bits.append(f"dropped {count} constant columns")
            elif kind == "drop_high_missing":
                bits.append(f"dropped {count} columns missing >60%")
            elif kind == "drop_missing_rows":
                bits.append(f"dropped {count:,} rows with missing values")
            elif kind == "skipped_target":
                bits.append(f"skipped auto-cleaning for {count} target column(s) (skipped_target)")
            elif kind == "outliers":
                verb = "clipped" if change.get("method") == "clip" else "removed"
                om = change.get("outlier_method", "zscore")
                bits.append(
                    f"{verb} {count:,} outlier values in {len(change.get('columns', []))} columns ({om})"
                )
        summary = f"Created cleaned copy '{meta.name}': " + "; ".join(bits)
    else:
        bits = [f"质量分 {quality_before} → {quality_after}", f"{before:,} → {len(df):,} 行"]
        for change in changes:
            kind = change["kind"]
            count = change["count"]
            if kind == "dedupe":
                bits.append(f"删除重复 {count:,} 行")
            elif kind == "dedupe_after_fill":
                bits.append(f"填补后去重 {count:,} 行")
            elif kind == "fill_missing":
                bits.append(f"填充缺失 {count:,} 个（{len(change.get('columns', []))} 列）")
            elif kind == "drop_constant":
                bits.append(f"删除常量列 {count} 列")
            elif kind == "drop_high_missing":
                bits.append(f"删除高缺失列 {count} 列")
            elif kind == "drop_missing_rows":
                bits.append(f"删除含缺失行 {count:,} 行")
            elif kind == "skipped_target":
                bits.append(f"跳过目标列自动处理 {count} 列（skipped_target）")
            elif kind == "outliers":
                verb = "截断" if change.get("method") == "clip" else "删除"
                om = change.get("outlier_method", "zscore")
                bits.append(
                    f"{verb}异常值 {count:,} 个（{len(change.get('columns', []))} 列，规则 {om}）"
                )
        summary = f"已生成清洗副本「{meta.name}」：" + "；".join(bits)

    report_rows = []
    for change in changes:
        kind = change["kind"]
        count = change["count"]
        columns = change.get("columns") or []
        if kind == "drop_constant":
            area, label = "列处理", "删除常量列"
            detail = ", ".join(columns[:8])
        elif kind == "dedupe":
            area, label, detail = "行处理", "删除完全重复行", ""
        elif kind == "dedupe_after_fill":
            area, label, detail = "行处理", "填补后再次去重", ""
        elif kind == "fill_missing":
            area, label = "缺失值", "填充缺失"
            detail = ", ".join(f"{c} ({change.get('per_column', {}).get(c, 0)})" for c in columns[:8])
        elif kind == "drop_high_missing":
            area, label = "缺失值", "删除高缺失列（>60%）"
            rates = change.get("rates", {})
            detail = ", ".join(f"{c} ({rates.get(c)}%)" for c in columns[:8])
        elif kind == "drop_missing_rows":
            area, label, detail = "缺失值", "删除含缺失的行", ""
        elif kind == "skipped_target":
            area, label = "目标列保护", "跳过目标列自动处理（skipped_target）"
            detail = ", ".join(columns[:8])
        elif kind == "outliers":
            method = change.get("method")
            om = change.get("outlier_method", "zscore")
            labels = {
                ("clip", "zscore"): "截断到 ±3σ",
                ("clip", "iqr"): "截断到 1.5×IQR 边界",
                ("clip", "quantile"): "截断到分位边界",
                ("remove", "zscore"): "删除 |z|>4 异常行",
                ("remove", "iqr"): "删除 1.5×IQR 外异常行",
                ("remove", "quantile"): "删除分位外异常行",
            }
            area, label = "异常值", labels.get(
                (str(method), str(om)),
                "截断异常值" if method == "clip" else "删除异常行",
            )
            per_column = change.get("per_column", {})
            detail = ", ".join(f"{c} ({per_column.get(c, 0)})" for c in columns[:8])
            if method != "clip" and change.get("removed_rows"):
                detail = f"删除 {change['removed_rows']} 行；" + detail
        else:
            area, label, detail = "", kind, ""
        report_rows.append(
            {
                "环节": area,
                "处理": label,
                "数量": int(count),
                "说明": detail,
            }
        )
    if high_cardinality:
        report_rows.append(
            {
                "环节": "保留",
                "处理": "高基数字段（建模注意项）",
                "数量": len(high_cardinality),
                "说明": ", ".join(high_cardinality[:8]),
            }
        )
    if not report_rows:
        report_rows.append({"环节": "整体", "处理": "无需改动", "数量": 0, "说明": "仅生成副本"})
    report_df = pd.DataFrame(report_rows)
    report_artifact = save_table(
        ctx,
        report_df,
        title_zh="清洗报告",
        title_en="Cleaning report",
    )
    artifact = save_table(
        ctx,
        df.head(50),
        title_zh="清洗后数据预览",
        title_en="Cleaned preview",
    )
    retention = ctx.store.prune_superseded_copies(meta.id)
    for old_id in retention.get("removed_ids", []):
        ctx.artifacts.delete_for_dataset(old_id)
    meta = ctx.store.get(meta.id)
    new_meta = meta.model_dump()
    new_meta["has_profile"] = True
    if retention["removed_count"]:
        summary += f"; removed {retention['removed_count']} superseded copies"
    if retention["failed_files"]:
        notes.append(f"older_copy_cleanup_incomplete:{retention['failed_files']}")

    rules = {
        "missing_auto_drop_threshold_pct": 60,
        "missing_auto_numeric_fill": "median",
        "missing_auto_categorical_fill": "mode; explicit '未知' when unique>20 or unique/observed>0.5",
        "duplicate_handling": "drop_duplicates before imputation and again after imputation",
        "outlier_clip": (
            "zscore: mean ± 3σ; iqr: q1-1.5×IQR..q3+1.5×IQR; quantile: p_alpha..p_(1-alpha); "
            "only profiler-flagged numeric columns unless columns given, n>=30"
        ),
        "outlier_remove": (
            "zscore: |z|>4; iqr: outside 1.5×IQR; quantile: outside p_alpha..p_(1-alpha); "
            "on selected columns, n>=30, one fixed pass"
        ),
        "small_sample_guard": "outlier handling is skipped when non-null n < 30",
        "target_protection": (
            "profile.target_candidates are excluded from automatic missing imputation, "
            "missing row drops, constant drops and outlier handling; explicit "
            "allow_target_processing=True records a warning"
        ),
    }
    rule_evidence = {
        "missing_mode": p.missing,
        "duplicates": bool(p.duplicates),
        "drop_constant": bool(p.drop_constant),
        "outlier_mode": p.outlier,
        "outlier_method": p.outlier_method,
        "outlier_quantile": p.outlier_quantile if p.outlier_method == "quantile" else None,
        "selected_columns": (
            [ctx.alias_map.to_wire_name(c) for c in p.columns] if p.columns else "all"
        ),
        "outlier_columns_considered": (
            [
                ctx.alias_map.to_wire_name(str(c.name))
                for c in before_profile.columns
                if "outliers" in c.flags
            ]
            if p.outlier != "none" and p.columns is None
            else "explicit_columns"
        ),
    }

    clean_report = {
        "quality_before": quality_before,
        "quality_after": quality_after,
        "quality_gain": quality_after - quality_before,
        "rows_before": before,
        "rows_after": len(df),
        "columns_before": before_cols,
        "columns_after": int(df.shape[1]),
        "duplicates_before": duplicates_before,
        "duplicates_after": duplicates_after,
        "missing_pct_before": missing_before,
        "missing_pct_after": missing_after,
        "changes": changes,
        "notes": notes,
        "superseded_copies_removed": retention["removed_count"],
        "superseded_files_removed": retention["removed_files"],
        "cleanup_warnings": retention["failed_files"],
        "high_cardinality_columns": high_cardinality,
        "rules": rules,
        "rule_evidence": rule_evidence,
        "remaining_issues": [
            {
                "code": issue.code,
                "column": issue.column,
                "value": issue.value,
                "severity": issue.severity,
            }
            for issue in after_profile.issues
            if issue.severity != "info"
        ],
        "copy_file_path": str(copy_file) if copy_file else None,
    }

    return ToolResult(
        summary=summary,
        wire={
            "new_dataset_id": meta.id,
            "new_dataset_name": meta.name,
            "rows_before": before,
            "rows_after": len(df),
            "columns_after": int(df.shape[1]),
            "actions": actions,
            "notes": notes,
            "changes": changes,
            "quality_before": quality_before,
            "quality_after": quality_after,
            "quality_gain": quality_after - quality_before,
            "superseded_copies_removed": retention["removed_count"],
            "original_unchanged": True,
            "copy_location": "source_folder" if copy_file else "app_storage",
            "rules": rules,
            "rule_evidence": rule_evidence,
            "skipped_target_columns": sorted({c for cols in skipped_by_step.values() for c in cols}),
        },
        ui={
            "preview": table_dict(df, max_rows=30),
            "new_dataset": new_meta,
            "copy_file_path": str(copy_file) if copy_file else None,
            "clean_report": clean_report,
        },
        artifacts=[report_artifact, artifact],
    )


# --------------------------------------------------------------------------- explicit column removal
class DropColumnsParams(BaseModel):
    columns: list[str] = Field(
        min_length=1,
        description="列名清单。只删除用户明确指定的列；结果另存为副本，原数据集不修改。",
    )


@tool(
    "drop_columns",
    category="data",
    title_zh="删除指定列（生成副本）",
    title_en="Drop selected columns (copy)",
    description=(
        "When the user explicitly asks to remove, delete or drop named columns/features, create a NEW "
        "dataset copy with exactly those columns removed. Never modify the source dataset. Pass the "
        "column names the user specified; do not silently substitute a different feature."
    ),
    params=DropColumnsParams,
    cost="low",
    column_fields=("columns",),
    produces=("table", "dataset"),
)
def drop_columns(ctx: ToolContext, p: DropColumnsParams) -> ToolResult:
    requested = list(dict.fromkeys(p.columns))
    wire_requested = [ctx.alias_map.to_wire_name(column) for column in requested]
    df = ctx.pdf()
    for column in requested:
        require_column(df, column)
    if len(requested) >= len(df.columns):
        raise ValueError("至少保留一列，不能删除全部字段")

    before_profile = ctx.store.get_profile(ctx.dataset_id)
    before_rows, before_columns = int(len(df)), int(df.shape[1])
    duplicates_before = int(df.duplicated().sum())
    result_df = df.drop(columns=requested).copy().reset_index(drop=True)
    duplicates_after = int(result_df.duplicated().sum())
    copy_file = ctx.store.write_copy_beside_source(ctx.dataset_id, result_df, "副本")
    meta = ctx.store.derive(
        ctx.dataset_id,
        result_df,
        "特征删减后" if ctx.locale != "en" else "features_reduced",
        source_path=str(copy_file) if copy_file else None,
        derived_kind="drop_columns",
        derivation_rule=json.dumps(
            {"kind": "drop_columns", "columns": requested},
            sort_keys=True, ensure_ascii=False, default=str,
        )[:2000],
    )
    after_profile = ctx.store.get_profile(meta.id, refresh=True)
    new_meta = meta.model_dump()
    new_meta["has_profile"] = True

    changes = [
        {
            "kind": "drop_columns",
            "count": len(requested),
            "columns": requested,
        }
    ]
    report_df = pd.DataFrame(
        [
            {
                "环节": "特征处理" if ctx.locale != "en" else "Features",
                "处理": "删除用户指定列" if ctx.locale != "en" else "Dropped requested columns",
                "数量": len(requested),
                "说明": ", ".join(requested),
            }
        ]
    )
    report_artifact = save_table(
        ctx,
        report_df,
        title_zh="特征删减报告",
        title_en="Feature removal report",
    )
    preview_artifact = save_table(
        ctx,
        result_df.head(50),
        title_zh="删减后数据预览",
        title_en="Preview after feature removal",
    )
    retention = ctx.store.prune_superseded_copies(meta.id)
    for old_id in retention.get("removed_ids", []):
        ctx.artifacts.delete_for_dataset(old_id)
    meta = ctx.store.get(meta.id)
    new_meta = meta.model_dump()
    new_meta["has_profile"] = True

    quality_before = int(before_profile.quality_score)
    quality_after = int(after_profile.quality_score)
    missing_before = round(
        sum(column.missing for column in before_profile.columns) / max(len(before_profile.columns), 1)
        * 100,
        1,
    )
    missing_after = round(
        sum(column.missing for column in after_profile.columns) / max(len(after_profile.columns), 1)
        * 100,
        1,
    )
    remaining_issues = [
        {
            "code": issue.code,
            "column": issue.column,
            "value": issue.value,
            "severity": issue.severity,
        }
        for issue in after_profile.issues
        if issue.severity != "info"
    ]
    clean_report = {
        "operation": "drop_columns",
        "quality_before": quality_before,
        "quality_after": quality_after,
        "quality_gain": quality_after - quality_before,
        "rows_before": before_rows,
        "rows_after": before_rows,
        "columns_before": before_columns,
        "columns_after": int(result_df.shape[1]),
        "duplicates_before": duplicates_before,
        "duplicates_after": duplicates_after,
        "missing_pct_before": missing_before,
        "missing_pct_after": missing_after,
        "changes": changes,
        "superseded_copies_removed": retention["removed_count"],
        "superseded_files_removed": retention["removed_files"],
        "cleanup_warnings": retention["failed_files"],
        "remaining_issues": remaining_issues,
        "copy_file_path": str(copy_file) if copy_file else None,
    }
    summary = (
        f"removed {len(requested)} columns ({', '.join(wire_requested)}); "
        f"created a new dataset copy with {before_rows} rows and {result_df.shape[1]} columns; "
        f"quality {quality_before} -> {quality_after}"
    )
    if retention["removed_count"]:
        summary += f"; removed {retention['removed_count']} superseded copies"
    return ToolResult(
        summary=summary,
        wire={
            "new_dataset_id": meta.id,
            "new_dataset_name": meta.name,
            "removed_columns": wire_requested,
            "rows": before_rows,
            "columns_before": before_columns,
            "columns_after": int(result_df.shape[1]),
            "quality_before": quality_before,
            "quality_after": quality_after,
            "superseded_copies_removed": retention["removed_count"],
            "original_unchanged": True,
        },
        ui={
            "new_dataset": new_meta,
            "copy_file_path": str(copy_file) if copy_file else None,
            "clean_report": clean_report,
        },
        artifacts=[report_artifact, preview_artifact],
    )


# --------------------------------------------------------------------------- aggregation
class AggregateParams(BaseModel):
    group_by: list[str] = Field(description="One or more categorical columns to group by")
    value_columns: list[str] | None = Field(None, description="Numeric columns to aggregate; defaults to all numeric")
    agg: Literal["mean", "sum", "count", "median", "min", "max"] = "mean"
    save_as_dataset: bool = False


@tool(
    "aggregate",
    category="data",
    title_zh="分组汇总",
    title_en="Group aggregation",
    description="Group by one or more columns and aggregate numeric columns. Useful before plotting or modeling.",
    params=AggregateParams,
    cost="low",
    column_fields=("group_by", "value_columns"),
    produces=("table",),
)
def aggregate(ctx: ToolContext, p: AggregateParams) -> ToolResult:
    df = ctx.pdf()
    for col in p.group_by:
        require_column(df, col)
    ensure_not_pii(ctx, *p.group_by, *(p.value_columns or []))
    # R12-R4/A-06: never silently coerce an object/text column to NaN and
    # report a meaningless aggregate.  ``count`` is the legal replacement for
    # non-numeric columns; all other aggregations require numeric-convertible
    # values in every requested value column.
    numeric_aggs = {"mean", "sum", "median", "min", "max"}
    if p.value_columns is not None:
        value_cols = p.value_columns
    else:
        blocked = pii_names(ctx)
        if p.agg == "count":
            value_cols = [
                c for c in df.columns if c not in p.group_by and c not in blocked
            ]
        else:
            value_cols = [c for c in numeric_columns(df) if c not in p.group_by and c not in blocked]
    if not value_cols:
        raise ValueError(
            "没有可聚合的数值列"
            if p.agg in numeric_aggs
            else "没有可用于 count 的列"
        )

    working = df[p.group_by + value_cols].copy()
    if p.agg in numeric_aggs:
        for col in value_cols:
            require_column(df, col)
            raw = working[col]
            converted = pd.to_numeric(raw, errors="coerce")
            invalid_non_null = raw.notna() & converted.isna()
            if bool(invalid_non_null.any()):
                bad_count = int(invalid_non_null.sum())
                raise ValueError(
                    f"列「{ctx.alias_map.to_wire_name(col)}」不是数值列"
                    f"（{bad_count} 个非空值无法按数值处理），不能执行 agg={p.agg}；"
                    "请改用 agg='count' 统计非空记录数，或改选数值列。"
                )
            working[col] = converted

    sizes = working.groupby(p.group_by, dropna=False).size().reset_index(name="_n")
    grouped = working.groupby(p.group_by, dropna=False)[value_cols].agg(p.agg).reset_index()
    grouped = grouped.merge(sizes, on=p.group_by, how="left")
    grouped = grouped.sort_values(value_cols[0], ascending=False)
    # R12-R4/A-05: at L1/strict, numeric outputs are rounded to two
    # significant figures.  Distinct raw values can therefore become
    # indistinguishable on the wire; tell the model explicitly instead of
    # presenting a rounded tie as a reliable precise ranking.
    approx_level = ctx.broker.level in ("strict", "L1")
    approximate = None
    ranking_note = None
    top_distinguishable = None
    bottom_distinguishable = None
    ambiguous_extremes: list[str] = []
    if approx_level and value_cols:
        raw_values = []
        for val in grouped[value_cols[0]].tolist():
            try:
                fval = float(val)
            except (TypeError, ValueError):
                continue
            if pd.notna(fval) and math.isfinite(fval):
                raw_values.append(fval)
        if raw_values:
            coarse = [float(round_sig(v, 2)) for v in raw_values]
            high = max(coarse)
            low = min(coarse)
            top_distinguishable = coarse.count(high) == 1
            bottom_distinguishable = coarse.count(low) == 1
            if not top_distinguishable:
                ambiguous_extremes.append("max")
            if not bottom_distinguishable:
                ambiguous_extremes.append("min")
            approximate = {
                "level": ctx.broker.level,
                "significant_digits": 2,
                "method": "two_significant_figures",
            }
            if ambiguous_extremes:
                ranking_note = (
                    "L1 显示值约为两位有效数字，部分组在显示精度下相同/不可区分；"
                    "不得把这种近似值当作精确排名、唯一最大值或唯一最小值。"
                )
    artifact = save_table(ctx, grouped, title_zh="分组汇总结果", title_en="Aggregation result")
    if p.save_as_dataset:
        ctx.store.derive(
            ctx.dataset_id, grouped, "aggregated",
            derived_kind="aggregate",
            derivation_rule=json.dumps(
                {"kind": "aggregate", "group_by": p.group_by, "value_columns": value_cols, "agg": p.agg},
                sort_keys=True, ensure_ascii=False, default=str,
            )[:2000],
        )

    min_cell = ctx.broker.min_cell
    all_rows = table_dict(grouped, max_rows=12)["rows"]
    # Group labels are original cell values.  Even when they are stored as
    # integers (e.g. numeric cohort codes) they must not reach the model in a
    # standing tier; the UI/artifact keeps the real table for local display.
    if ctx.broker.level in ("strict", "aggregate", "L1", "L2"):
        group_positions = list(range(len(p.group_by)))
        all_rows = [
            [
                (f"group_{idx + 1}" if pos in group_positions else value)
                for pos, value in enumerate(row)
            ]
            for idx, row in enumerate(all_rows)
        ]
    kept_rows = [row for row in all_rows if int(row[-1]) >= min_cell]
    wire_columns = [ctx.alias_map.to_wire_name(str(c)) for c in grouped.columns]
    wire_group = [ctx.alias_map.to_wire_name(c) for c in p.group_by]
    return ToolResult(
        summary=(
            f"aggregated {len(grouped)} groups by {', '.join(wire_group)} ({p.agg}); "
            f"{len(all_rows) - len(kept_rows)} groups below min_cell={min_cell} suppressed"
        ),
        wire={
            "agg": p.agg,
            "value_columns": [ctx.alias_map.to_wire_name(str(c)) for c in value_cols],
            "rows": len(grouped),
            "columns": wire_columns,
            "top": kept_rows,
            "min_cell": min_cell,
            "suppressed_small_groups": len(all_rows) - len(kept_rows),
            "approximation": approximate,
            "top_distinguishable": top_distinguishable,
            "bottom_distinguishable": bottom_distinguishable,
            "ambiguous_extremes": ambiguous_extremes,
            "ranking_note": ranking_note,
            "note": (
                "group statistics only; groups with n < min_cell are suppressed; "
                "at most 12 groups are shown; PII columns are rejected before execution"
                + (f"; {ranking_note}" if ranking_note else "")
            ),
        },
        ui={"table": table_dict(grouped)},
        artifacts=[artifact],
    )


# --------------------------------------------------------------------------- head preview
class PreviewParams(BaseModel):
    limit: int = Field(10, ge=1, le=30)


@tool(
    "preview_rows",
    category="data",
    title_zh="查看数据样例行",
    title_en="Preview rows",
    description=(
        "Show a few rows to the UI only. Rows are never sent to the model; use it when the user asks "
        "to see the data. The returned summary contains no values."
    ),
    params=PreviewParams,
    cost="low",
)
def preview_rows(ctx: ToolContext, p: PreviewParams) -> ToolResult:
    table = table_dict(ctx.pdf(), max_rows=p.limit)
    return ToolResult(
        summary=f"showing {min(p.limit, table['total_rows'])} preview rows in the UI (values stay local)",
        wire={
            "columns": [ctx.alias_map.to_wire_name(str(c)) for c in table["columns"]],
            "note": "row values withheld from model",
        },
        ui={"table": table},
    )
