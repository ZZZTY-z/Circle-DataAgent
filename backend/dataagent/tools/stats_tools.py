from __future__ import annotations

import warnings
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy import stats

from ..charts.figures import corr_heatmap
from ..models import ToolResult
from ..profiling import round_sig
from .helpers import (
    date_series,
    ensure_not_pii,
    fmt,
    group_splits,
    numeric,
    numeric_columns,
    pii_names,
    require_column,
    table_dict,
)
from .registry import ToolContext, tool

Method = Literal["auto", "ttest", "welch", "mannwhitney", "anova", "kruskal"]


def _is_normal(arr: np.ndarray) -> bool:
    if arr.size < 8:
        return False
    try:
        if arr.size <= 5000:
            return float(stats.shapiro(arr).pvalue) > 0.05
        return abs(float(stats.skew(arr))) < 2 and abs(float(stats.kurtosis(arr))) < 7
    except (ValueError, RuntimeError):
        return False


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return 0.0
    pooled = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else 0.0


class CompareParams(BaseModel):
    value_column: str = Field(description="Numeric outcome column")
    group_column: str = Field(description="Categorical grouping column")
    method: Method = Field("auto", description="auto picks the test after checking assumptions")
    alpha: float = Field(0.05, ge=0.001, le=0.2)
    # Server-side R12 semantic contract only.  Hidden from the model schema so
    # the model cannot invent exclusions or weaken a confirmed definition.
    exclude_values: list[float] | None = Field(default=None, exclude=True)


@tool(
    "compare_groups",
    category="hypothesis",
    title_zh="组间差异检验",
    title_en="Compare groups",
    description=(
        "Compare a numeric outcome across groups. auto: checks normality and variance homogeneity, "
        "then picks t-test / Welch / Mann-Whitney / ANOVA / Kruskal-Wallis. Returns effect size and post-hoc. "
        "Use this (not test_relationship) whenever a categorical column has more than two levels: "
        "e.g. compare_groups(value_column='评分', group_column='订单平台')."
    ),
    params=CompareParams,
    cost="low",
    column_fields=("value_column", "group_column"),
    produces=("table",),
)
def compare_groups(ctx: ToolContext, p: CompareParams) -> ToolResult:
    ensure_not_pii(ctx, p.value_column, p.group_column)
    frame = ctx.pdf()
    raw_n = int(len(frame))
    excluded_count = 0
    missing_count = 0
    exclusions = list(p.exclude_values or [])
    if exclusions:
        value = pd.to_numeric(frame[p.value_column], errors="coerce")
        mask = value.isin([float(x) for x in exclusions])
        excluded_count = int(mask.fillna(False).sum())
        # Count missing outcome values within otherwise valid rows, before
        # exclusion, so the report exposes both sources of lost observations.
        missing_count = int((value.isna() & ~mask).sum())
        frame = frame.loc[~mask]
    splits = group_splits(frame, p.value_column, p.group_column)
    if len(splits) < 2:
        raise ValueError(f"分组列 {p.group_column} 至少需要 2 个组，当前 {len(splits)} 个")

    labels = [s[0] for s in splits]
    arrays = [s[1] for s in splits]
    normality = {label: _is_normal(arr) for label, arr in zip(labels, arrays, strict=False)}
    all_normal = all(normality.values())

    method = p.method
    assumptions: dict[str, object] = {"normality": normality}
    if method == "auto":
        if len(arrays) == 2:
            if all_normal:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    levene_p = float(stats.levene(*arrays).pvalue)
                assumptions["levene_p"] = round_sig(levene_p)
                method = "ttest" if levene_p > 0.05 else "welch"
            else:
                method = "mannwhitney"
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                levene_p = float(stats.levene(*arrays).pvalue)
            assumptions["levene_p"] = round_sig(levene_p)
            method = "anova" if all_normal and levene_p > 0.05 else "kruskal"

    if method in ("ttest", "welch", "mannwhitney") and len(arrays) != 2:
        raise ValueError(f"{method} 只适用于两组，当前有 {len(arrays)} 组")

    effect_name = "cohen_d"
    if method == "ttest":
        stat, pval = stats.ttest_ind(arrays[0], arrays[1], equal_var=True)
        effect = _cohens_d(arrays[0], arrays[1])
        test_name = "Student t-test"
    elif method == "welch":
        stat, pval = stats.ttest_ind(arrays[0], arrays[1], equal_var=False)
        effect = _cohens_d(arrays[0], arrays[1])
        test_name = "Welch t-test"
    elif method == "mannwhitney":
        stat, pval = stats.mannwhitneyu(arrays[0], arrays[1], alternative="two-sided")
        effect = 2 * float(stat) / (len(arrays[0]) * len(arrays[1])) - 1
        effect_name = "rank_biserial"
        test_name = "Mann-Whitney U"
    elif method == "anova":
        stat, pval = stats.f_oneway(*arrays)
        grand = np.concatenate(arrays)
        ss_total = float(((grand - grand.mean()) ** 2).sum())
        ss_between = float(sum(len(a) * (a.mean() - grand.mean()) ** 2 for a in arrays))
        effect = ss_between / ss_total if ss_total > 0 else 0.0
        effect_name = "eta_squared"
        test_name = "One-way ANOVA"
    else:
        stat, pval = stats.kruskal(*arrays)
        n = sum(len(a) for a in arrays)
        k = len(arrays)
        effect = (float(stat) - k + 1) / (n - k) if n > k else 0.0
        effect_name = "epsilon_squared"
        test_name = "Kruskal-Wallis"

    pval = float(pval)
    significant = pval < p.alpha

    group_stats = []
    for label, arr in zip(labels, arrays, strict=False):
        group_stats.append(
            {
                "group": label,
                "n": int(arr.size),
                "mean": round_sig(arr.mean()),
                "median": round_sig(np.median(arr)),
                "std": round_sig(arr.std(ddof=1)) if arr.size > 1 else None,
            }
        )

    posthoc: list[dict] = []
    if significant and len(arrays) > 2:
        if method == "anova":
            from statsmodels.stats.multicomp import pairwise_tukeyhsd

            values = np.concatenate(arrays)
            group_labels = np.concatenate([[label] * len(arr) for label, arr in zip(labels, arrays, strict=False)])
            try:
                tukey = pairwise_tukeyhsd(values, group_labels)
                for row in tukey.summary().data[1:]:
                    posthoc.append(
                        {
                            "a": str(row[0]),
                            "b": str(row[1]),
                            "meandiff": round_sig(float(row[2])),
                            "p_adj": round_sig(float(row[3])),
                            "significant": bool(row[6]),
                        }
                    )
            except (ValueError, TypeError):
                pass
        else:
            pairs = []
            for i in range(len(arrays)):
                for j in range(i + 1, len(arrays)):
                    _, adj_p = stats.mannwhitneyu(arrays[i], arrays[j], alternative="two-sided")
                    pairs.append(
                        {
                            "a": labels[i],
                            "b": labels[j],
                            "p_raw": round_sig(float(adj_p)),
                            "mean_a": round_sig(float(arrays[i].mean())),
                            "mean_b": round_sig(float(arrays[j].mean())),
                            "mean_diff": round_sig(float(arrays[i].mean() - arrays[j].mean())),
                            "direction": "a_higher" if float(arrays[i].mean()) > float(arrays[j].mean()) else ("b_higher" if float(arrays[i].mean()) < float(arrays[j].mean()) else "equal"),
                        }
                    )
            # Holm step-down family-wise correction over the actual post-hoc
            # family.  The old implementation multiplied every p by k, which
            # is not Holm and mislabelled raw Mann-Whitney p as adjusted p.
            from statsmodels.stats.multitest import multipletests

            if pairs:
                rejected, adjusted, _, _ = multipletests([r["p_raw"] for r in pairs], alpha=p.alpha, method="holm")
                for row, adj, is_rej in zip(pairs, adjusted, rejected, strict=False):
                    row["p_adj"] = round_sig(float(adj))
                    row["significant"] = bool(is_rej)
            pairs.sort(key=lambda r: r["p_adj"] or 1)
            posthoc = pairs[:8]

    ui_df = pd.DataFrame(group_stats)
    artifact = ctx.artifacts.save(
        dataset_id=ctx.dataset_id,
        kind="table",
        title={"zh": f"{p.group_column} 分组统计", "en": f"Group stats by {p.group_column}"},
        table=table_dict(ui_df),
    )

    wire = {
        "test": test_name,
        "value_column": p.value_column,
        "group_column": p.group_column,
        "n_total": raw_n,
        "n_effective": int(sum(len(a) for a in arrays)),
        "n_excluded": excluded_count,
        "n_missing": missing_count,
        "exclusions": exclusions,
        "groups": group_stats[:12],
        "statistic": round_sig(float(stat)),
        "p_value": round_sig(pval),
        "significant": significant,
        "effect": {"name": effect_name, "value": round_sig(effect)},
        "assumptions": assumptions,
        "posthoc": posthoc,
        "note": "p 值来自本地检验；请结合前提假设解释",
    }
    summary = f"{test_name}: p={fmt(pval, 3)}, {effect_name}={fmt(effect, 3)}, groups={len(arrays)}"
    return ToolResult(summary=summary, wire=wire, ui={"groups": group_stats, "posthoc": posthoc}, artifacts=[artifact.id])


# --------------------------------------------------------------------------- relationship
RelMethod = Literal["auto", "pearson", "spearman", "kendall", "chi2"]


class RelationshipParams(BaseModel):
    x: str
    y: str
    method: RelMethod = "auto"


@tool(
    "test_relationship",
    category="hypothesis",
    title_zh="变量关系检验",
    title_en="Test relationship",
    description=(
        "Test association between two columns. Numeric pairs use Pearson/Spearman/Kendall; "
        "categorical pairs use chi-square + Cramer's V; numeric+binary uses point-biserial."
    ),
    params=RelationshipParams,
    cost="low",
    column_fields=("x", "y"),
)
def test_relationship(ctx: ToolContext, p: RelationshipParams) -> ToolResult:
    ensure_not_pii(ctx, p.x, p.y)
    df = ctx.pdf()
    require_column(df, p.x)
    require_column(df, p.y)

    x_num = pd.to_numeric(df[p.x], errors="coerce")
    y_num = pd.to_numeric(df[p.y], errors="coerce")
    x_is_num = x_num.notna().mean() >= 0.8
    y_is_num = y_num.notna().mean() >= 0.8

    if x_is_num and y_is_num:
        frame = pd.DataFrame({"x": x_num, "y": y_num}).dropna()
        if len(frame) < 5:
            raise ValueError("有效样本不足（<5）")
        xv, yv = frame["x"].to_numpy(), frame["y"].to_numpy()
        method = p.method
        if method == "auto":
            method = "pearson" if _is_normal(xv) and _is_normal(yv) else "spearman"
        if method == "pearson":
            stat, pval = stats.pearsonr(xv, yv)
            test_name = "Pearson r"
        elif method == "spearman":
            stat, pval = stats.spearmanr(xv, yv)
            test_name = "Spearman rho"
        elif method == "kendall":
            stat, pval = stats.kendalltau(xv, yv)
            test_name = "Kendall tau"
        else:
            raise ValueError(f"{method} 不适用于两个数值列")
        slope = float(np.polyfit(xv, yv, 1)[0]) if xv.std() > 0 else 0.0
        wire = {
            "type": "numeric-numeric",
            "test": test_name,
            "statistic": round_sig(float(stat)),
            "p_value": round_sig(float(pval)),
            "n": int(len(frame)),
            "slope": round_sig(slope),
            "normal": {"x": _is_normal(xv), "y": _is_normal(yv)},
        }
        summary = f"{test_name}={fmt(float(stat), 3)}, p={fmt(float(pval), 3)}, n={len(frame)}"
        return ToolResult(summary=summary, wire=wire, ui={})

    if not x_is_num and not y_is_num:
        frame = pd.DataFrame({"x": df[p.x], "y": df[p.y]}).dropna()
        table = pd.crosstab(frame["x"], frame["y"])
        if table.shape[0] < 2 or table.shape[1] < 2:
            raise ValueError("列联表维度不足（某一列只有一个取值）")
        chi2, pval, dof, expected = stats.chi2_contingency(table.values, correction=False)
        n = int(table.values.sum())
        v = float(np.sqrt(chi2 / (n * (min(table.shape) - 1)))) if n > 0 and min(table.shape) > 1 else 0.0
        small = float((expected < 5).mean())
        wire = {
            "type": "categorical-categorical",
            "test": "Chi-square independence",
            "statistic": round_sig(float(chi2)),
            "p_value": round_sig(float(pval)),
            "dof": int(dof),
            "n": n,
            "cramers_v": round_sig(v),
            "cells_with_expected_lt_5": round_sig(small),
            "table_shape": list(table.shape),
        }
        summary = f"chi2={fmt(float(chi2), 3)}, p={fmt(float(pval), 3)}, V={fmt(v, 3)}"
        return ToolResult(summary=summary, wire=wire, ui={"table": table_dict(table)})

    # mixed: numeric + binary
    if x_is_num and not y_is_num:
        num_col, cat_col = p.x, p.y
        num_series = x_num
    else:
        num_col, cat_col = p.y, p.x
        num_series = y_num
    levels = df[cat_col].dropna().unique()
    if len(levels) != 2:
        raise ValueError(
            f"{cat_col} 有 {len(levels)} 个类别；test_relationship 仅支持二分类类别列。"
            f"请改用 compare_groups(value_column=\"{num_col}\", group_column=\"{cat_col}\") 做多组比较，"
            "或先合并类别后再检验"
        )
    binary = (df[cat_col] == levels[0]).astype(float)
    frame = pd.DataFrame({"n": num_series, "b": binary}).dropna()
    if len(frame) < 5:
        raise ValueError("有效样本不足（<5）")
    r, pval = stats.pointbiserialr(frame["b"], frame["n"])
    wire = {
        "type": "numeric-binary",
        "test": "Point-biserial r",
        "statistic": round_sig(float(r)),
        "p_value": round_sig(float(pval)),
        "n": int(len(frame)),
        "binary_level": str(levels[0]),
        "numeric_column": num_col,
    }
    summary = f"point-biserial r={fmt(float(r), 3)}, p={fmt(float(pval), 3)}"
    return ToolResult(summary=summary, wire=wire, ui={})


# --------------------------------------------------------------------------- distribution
class DistParams(BaseModel):
    column: str


@tool(
    "distribution_fit",
    category="hypothesis",
    title_zh="分布拟合与正态性",
    title_en="Distribution fit",
    description=(
        "Test normality and fit candidate distributions (normal, lognormal, gamma, Weibull, exponential) "
        "using KS statistics and AIC."
    ),
    params=DistParams,
    cost="low",
    column_fields=("column",),
)
def distribution_fit(ctx: ToolContext, p: DistParams) -> ToolResult:
    ensure_not_pii(ctx, p.column)
    arr = numeric(ctx.pdf(), p.column).dropna().to_numpy(dtype=float)
    if arr.size < 8:
        raise ValueError("有效样本不足（<8），无法进行分布拟合")
    if arr.size > 50_000:
        arr = np.random.default_rng(42).choice(arr, 50_000, replace=False)

    if arr.size <= 5000:
        normal_stat, normal_p = stats.shapiro(arr)
        normal_test = "Shapiro-Wilk"
    else:
        normal_stat, normal_p = stats.normaltest(arr)
        normal_test = "D'Agostino K^2"

    candidates = [("normal", stats.norm)]
    if arr.min() > 0:
        candidates += [
            ("lognormal", stats.lognorm),
            ("gamma", stats.gamma),
            ("weibull", stats.weibull_min),
            ("exponential", stats.expon),
        ]

    fits: list[dict] = []
    for name, dist in candidates:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                params = dist.fit(arr)
                loglik = float(np.sum(dist.logpdf(arr, *params)))
                if not np.isfinite(loglik):
                    continue
                aic = 2 * len(params) - 2 * loglik
                ks = stats.kstest(arr, dist.cdf, args=params)
            fits.append(
                {
                    "distribution": name,
                    "aic": round_sig(aic),
                    "ks_stat": round_sig(float(ks.statistic)),
                    "ks_p": round_sig(float(ks.pvalue)),
                }
            )
        except (ValueError, RuntimeError, FloatingPointError):
            continue

    fits.sort(key=lambda f: f["aic"] or float("inf"))
    best = fits[0] if fits else None
    wire = {
        "column": p.column,
        "n": int(arr.size),
        "mean": round_sig(float(arr.mean())),
        "std": round_sig(float(arr.std(ddof=1))),
        "skew": round_sig(float(stats.skew(arr))),
        "kurtosis": round_sig(float(stats.kurtosis(arr))),
        "normality": {
            "test": normal_test,
            "statistic": round_sig(float(normal_stat)),
            "p_value": round_sig(float(normal_p)),
            "normal_at_0.05": float(normal_p) > 0.05,
        },
        "best_fit": best,
        "fits": fits,
        "interpretation": "正态性 p<0.05 时优先使用非参数检验或对数据做变换",
    }
    summary = (
        f"{p.column}: normal p={fmt(float(normal_p), 3)}, skew={fmt(float(stats.skew(arr)), 3)}, "
        f"best={best['distribution'] if best else 'n/a'}"
    )
    return ToolResult(summary=summary, wire=wire, ui={"fits": fits})


# --------------------------------------------------------------------------- correlation matrix
class CorrParams(BaseModel):
    columns: list[str] | None = None
    method: Literal["pearson", "spearman"] = "pearson"


@tool(
    "correlation_matrix",
    category="hypothesis",
    title_zh="相关性矩阵",
    title_en="Correlation matrix",
    description="Compute a correlation matrix and generate a heatmap artifact.",
    params=CorrParams,
    cost="low",
    column_fields=("columns",),
    produces=("chart",),
)
def correlation_matrix(ctx: ToolContext, p: CorrParams) -> ToolResult:
    df = ctx.pdf()
    cols = p.columns or numeric_columns(df)
    blocked = pii_names(ctx)
    cols = [c for c in cols if c in df.columns and c not in blocked]
    if len(cols) < 2:
        raise ValueError("至少需要 2 个数值列")
    numeric_df = df[cols].apply(pd.to_numeric, errors="coerce")
    numeric_df = numeric_df.loc[:, numeric_df.notna().mean() > 0.5]
    if numeric_df.shape[1] < 2:
        raise ValueError("有效数值列不足 2 个")

    matrix = numeric_df.corr(method=p.method, min_periods=20)
    pairs = []
    labels = list(matrix.columns)
    for i, a in enumerate(labels):
        for b in labels[i + 1 :]:
            value = matrix.loc[a, b]
            if pd.notna(value):
                pairs.append({"a": a, "b": b, "r": round_sig(float(value))})
    pairs.sort(key=lambda item: abs(item["r"] or 0), reverse=True)

    fig = corr_heatmap(matrix, title=f"相关性矩阵 · {p.method}")
    artifact = ctx.artifacts.save(
        dataset_id=ctx.dataset_id,
        kind="chart",
        title={"zh": f"相关性矩阵（{p.method}）", "en": f"Correlation matrix ({p.method})"},
        caption={"zh": "颜色越深表示线性相关越强；相关不等于因果。", "en": "Darker means stronger linear association."},
        fig=fig,
        stats={"top_pairs": pairs[:5]},
    )
    return ToolResult(
        summary=f"{p.method} correlations for {len(labels)} columns; strongest {pairs[0]['a']}~{pairs[0]['b']} r={fmt(pairs[0]['r'], 3)}"
        if pairs
        else "correlation matrix computed",
        wire={"method": p.method, "columns": labels, "top_pairs": pairs[:8]},
        ui={"pairs": pairs},
        artifacts=[artifact.id],
    )


# --------------------------------------------------------------------------- outliers
class OutlierParams(BaseModel):
    column: str
    method: Literal["iqr", "zscore", "mad"] = "iqr"


@tool(
    "outlier_scan",
    category="hypothesis",
    title_zh="异常值检测",
    title_en="Outlier scan",
    description="Count outliers in a numeric column using IQR, z-score or MAD rules.",
    params=OutlierParams,
    cost="low",
    column_fields=("column",),
)
def outlier_scan(ctx: ToolContext, p: OutlierParams) -> ToolResult:
    ensure_not_pii(ctx, p.column)
    arr = numeric(ctx.pdf(), p.column).dropna().to_numpy(dtype=float)
    if arr.size < 10:
        raise ValueError("有效样本不足（<10）")
    if p.method == "iqr":
        q1, q3 = np.quantile(arr, [0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = (arr < lo) | (arr > hi)
    elif p.method == "zscore":
        mean, std = arr.mean(), arr.std(ddof=1)
        lo, hi = mean - 3 * std, mean + 3 * std
        mask = (arr < lo) | (arr > hi)
    else:
        med = np.median(arr)
        mad = np.median(np.abs(arr - med))
        scale = 1.4826 * mad
        lo, hi = med - 3 * scale, med + 3 * scale
        mask = (arr < lo) | (arr > hi)

    count = int(mask.sum())
    q1f, q3f = float(np.quantile(arr, 0.25)), float(np.quantile(arr, 0.75))
    medf = float(np.median(arr))
    madf = float(np.median(np.abs(arr - medf)))
    iqrf = q3f - q1f
    skewf = float(stats.skew(arr))
    kurtf = float(stats.kurtosis(arr))
    wire = {
        "column": p.column,
        "method": p.method,
        "n": int(arr.size),
        "outliers": count,
        "pct": round_sig(count / arr.size * 100),
        "lower_bound": round_sig(float(lo)),
        "upper_bound": round_sig(float(hi)),
        # Round-7: robust location/spread and tail diagnostics so heavy-tailed
        # columns are not judged by mean±σ alone.
        "robust": {
            "median": round_sig(medf),
            "q1": round_sig(q1f),
            "q3": round_sig(q3f),
            "iqr": round_sig(iqrf),
            "mad": round_sig(madf),
            "p5": round_sig(float(np.quantile(arr, 0.05))),
            "p95": round_sig(float(np.quantile(arr, 0.95))),
        },
        "skew": round_sig(skewf),
        "kurtosis": round_sig(kurtf),
        "heavy_tail": bool(arr.size >= 30 and (abs(skewf) > 2 or kurtf > 7)),
        "note": "边界由本地数据计算，仅汇总计数外发",
    }
    return ToolResult(
        summary=f"{p.column}: {count} outliers ({fmt(wire['pct'], 3)}%) by {p.method}",
        wire=wire,
        ui={},
    )


# --------------------------------------------------------------------------- time drift
class DriftParams(BaseModel):
    time_column: str = Field(description="时间列（日期/时间）")
    target: str | None = Field(
        default=None,
        description="目标/指标列：0/1 二分类列报告各期正类率；数值列报告各期均值",
    )
    period: Literal["auto", "year", "quarter", "month", "week", "day"] = "auto"
    min_count: int = Field(default=5, ge=5, le=100, description="每期最小样本数；不足期仅显示 n 并抑制指标")


@tool(
    "time_drift",
    category="hypothesis",
    title_zh="时间漂移检查",
    title_en="Time drift check",
    description=(
        "Check whether a 0/1 target rate (binary) or a metric mean (numeric) changes over time. "
        "Call it before modelling whenever the dataset has a time column: returns per-period n and "
        "rate/mean, a chi-square / Kruskal test, first-vs-last change and a drift verdict. "
        "Periods with n below min_count are suppressed."
    ),
    params=DriftParams,
    cost="low",
    column_fields=("time_column", "target"),
    produces=("table",),
)
def time_drift(ctx: ToolContext, p: DriftParams) -> ToolResult:
    ensure_not_pii(ctx, p.time_column, p.target)
    df = ctx.pdf()
    dates = date_series(df, p.time_column)
    min_n = max(int(p.min_count), int(getattr(ctx.broker, "min_cell", 5) or 5))
    mask = dates.notna()
    target_type: str | None = None
    y: pd.Series | None = None
    if p.target:
        require_column(df, p.target)
        raw = df[p.target]
        y = pd.to_numeric(raw, errors="coerce")
        non_null = raw.notna()
        if bool(non_null.any()) and int(y[non_null].notna().sum()) < 0.9 * int(non_null.sum()):
            raise ValueError(f"target 需为数值列或 0/1 二分类列（{p.target} 无法转为数值）")
        mask = mask & y.notna()
        uniq = sorted({float(v) for v in pd.unique(y[mask])})
        if len(uniq) >= 2 and set(uniq).issubset({0.0, 1.0}):
            target_type = "binary"
        elif len(uniq) >= 2:
            target_type = "numeric"
        else:
            raise ValueError("target 在有效时间范围内不足两个取值，无法检查时间漂移")
    span_days = int((dates[mask].max() - dates[mask].min()).days) if bool(mask.any()) else 0
    period = p.period
    if period == "auto":
        if span_days >= 730:
            period = "year"
        elif span_days >= 120:
            period = "month"
        elif span_days >= 21:
            period = "week"
        else:
            period = "day"
    if period == "year":
        keys = dates.dt.year.astype("Int64").astype(str)
    elif period == "quarter":
        keys = dates.dt.year.astype("Int64").astype(str) + "Q" + dates.dt.quarter.astype("Int64").astype(str)
    elif period == "month":
        keys = dates.dt.to_period("M").astype(str)
    elif period == "week":
        keys = dates.dt.to_period("W").astype(str)
    else:
        keys = dates.dt.strftime("%Y-%m-%d")
    frame = pd.DataFrame({"period": keys[mask], "y": (y[mask] if y is not None else np.nan)})
    rows: list[dict[str, Any]] = []
    for key, grp in frame.groupby("period", sort=True):
        n = int(len(grp))
        rec: dict[str, Any] = {"period": str(key), "n": n}
        if target_type == "binary":
            pos = int((grp["y"] == 1).sum())
            if n >= min_n:
                rec["positive"] = pos
                rec["rate"] = round_sig(pos / n, 4)
            else:
                rec["suppressed"] = True
        elif target_type == "numeric":
            if n >= min_n:
                rec["mean"] = round_sig(float(grp["y"].mean()), 4)
                rec["std"] = round_sig(float(grp["y"].std(ddof=1))) if n > 1 else 0.0
            else:
                rec["suppressed"] = True
        rows.append(rec)
    warnings_list: list[str] = []
    used = [r for r in rows if not r.get("suppressed")]
    max_rows = 24
    shown_rows = rows
    if len(rows) > max_rows:
        shown_rows = rows[-max_rows:]
        warnings_list.append(f"共 {len(rows)} 期，仅展示最近 {max_rows} 期；检验仍使用全部有效期。")
    test: dict[str, Any] | None = None
    detected = False
    direction = "none"
    first_last: dict[str, Any] | None = None
    if target_type and len(used) >= 2:
        a, b = used[0], used[-1]
        try:
            if target_type == "binary":
                table = np.array([[r["positive"], r["n"] - r["positive"]] for r in used], dtype=float)
                table = table[:, table.sum(axis=0) > 0]
                if table.shape[1] < 2:
                    raise ValueError("目标在有效期内无变异")
                chi2, pval, dof, expected = stats.chi2_contingency(table)
                effect = float(np.sqrt(max(0.0, chi2 / max(1.0, table.sum()))))
                test = {
                    "method": "chi-square",
                    "statistic": round_sig(float(chi2)),
                    "p_value": round_sig(float(pval)),
                    "dof": int(dof),
                    "effect": {"name": "cramers_v", "value": round_sig(effect)},
                }
                if bool((expected < 5).any()):
                    warnings_list.append("部分格期望频数 <5，卡方近似可能不稳；可合并相邻期或看首末差异。")
                diff = float(b["rate"] - a["rate"])
                rel = diff / a["rate"] if a["rate"] else None
                p_fl: float | None = None
                try:
                    t2 = np.array(
                        [
                            [a["positive"], a["n"] - a["positive"]],
                            [b["positive"], b["n"] - b["positive"]],
                        ],
                        dtype=float,
                    )
                    if t2[:, 0].sum() > 0 and t2[:, 1].sum() > 0:
                        p_fl = float(stats.chi2_contingency(t2)[1])
                except Exception:  # noqa: BLE001
                    p_fl = None
                first_last = {
                    "first_period": a["period"],
                    "first_rate": a["rate"],
                    "first_n": a["n"],
                    "last_period": b["period"],
                    "last_rate": b["rate"],
                    "last_n": b["n"],
                    "diff": round_sig(diff, 4),
                    "relative_change": round_sig(rel, 4) if rel is not None else None,
                    "p_value": round_sig(p_fl) if p_fl is not None else None,
                }
                direction = "up" if diff > 0 else ("down" if diff < 0 else "none")
                detected = bool(
                    (pval < 0.05 and abs(diff) >= 0.01 and (rel is None or abs(rel) >= 0.2))
                    or (p_fl is not None and p_fl < 0.05 and abs(diff) >= 0.01 and (rel is None or abs(rel) >= 0.2))
                )
            else:
                groups = [frame.loc[frame["period"] == r["period"], "y"].to_numpy(dtype=float) for r in used]
                h, pval = stats.kruskal(*groups)
                k, n_all = len(groups), sum(len(g) for g in groups)
                effect = max(0.0, (float(h) - k + 1) / max(1.0, n_all - k))
                test = {
                    "method": "kruskal-wallis",
                    "statistic": round_sig(float(h)),
                    "p_value": round_sig(float(pval)),
                    "effect": {"name": "epsilon_squared", "value": round_sig(effect)},
                }
                diff = float(b["mean"] - a["mean"])
                rel = diff / a["mean"] if a["mean"] else None
                p_fl = None
                try:
                    ga = frame.loc[frame["period"] == a["period"], "y"].to_numpy(dtype=float)
                    gb = frame.loc[frame["period"] == b["period"], "y"].to_numpy(dtype=float)
                    p_fl = float(stats.mannwhitneyu(ga, gb).pvalue)
                except Exception:  # noqa: BLE001
                    p_fl = None
                first_last = {
                    "first_period": a["period"],
                    "first_mean": a["mean"],
                    "first_n": a["n"],
                    "last_period": b["period"],
                    "last_mean": b["mean"],
                    "last_n": b["n"],
                    "diff": round_sig(diff, 4),
                    "relative_change": round_sig(rel, 4) if rel is not None else None,
                    "p_value": round_sig(p_fl) if p_fl is not None else None,
                }
                direction = "up" if diff > 0 else ("down" if diff < 0 else "none")
                detected = bool(
                    (pval < 0.05 and abs(diff) >= 0.01 and (rel is None or abs(rel) >= 0.2))
                    or (p_fl is not None and p_fl < 0.05 and abs(diff) >= 0.01 and (rel is None or abs(rel) >= 0.2))
                )
        except Exception as exc:  # noqa: BLE001 - a degenerate split must not fail the tool
            test = None
            first_last = None
            warnings_list.append(f"时间漂移检验不可用：{str(exc)[:80]}")
    elif target_type and len(used) < 2:
        warnings_list.append("有效期内样本不足（至少需要 2 个期），无法比较时间漂移。")
    if target_type == "binary" and used:
        pos_all = sum(int(r["positive"]) for r in used)
        n_all = sum(int(r["n"]) for r in used)
        if pos_all < 50:
            warnings_list.append(f"正类仅 {pos_all} 例（共 {n_all}），时间趋势估计不稳定，仅供描述。")
    if target_type == "binary" and detected:
        note = "检测到时间漂移：建议建模使用 split='time' + time_column 做时间外验证，并报告各期正类率。"
    elif target_type == "numeric" and detected:
        note = "检测到指标均值随时间变化：建议按时间切分验证，避免随机切分高估。"
    elif target_type:
        note = "未检测到显著漂移；仍建议在建模局限中说明时间范围与样本量。"
    else:
        note = "仅检查了各期样本量；提供 target 可进一步检查正类率/均值漂移。"
    wire = {
        "time_column": p.time_column,
        "target": p.target or None,
        "target_type": target_type,
        "period": period,
        "span": {
            "start": str(dates[mask].min().date()) if bool(mask.any()) else None,
            "end": str(dates[mask].max().date()) if bool(mask.any()) else None,
            "days": span_days,
        },
        "n_total": int(mask.sum()),
        "min_count": min_n,
        "periods": shown_rows,
        "test": test,
        "first_last": first_last,
        "drift": {"detected": detected, "direction": direction, "note": note},
        "warnings": warnings_list,
    }
    ui = {"table": table_dict(pd.DataFrame(shown_rows)), "drift": wire["drift"]}
    if target_type and first_last and test:
        if target_type == "binary":
            summary = (
                f"{p.target} 正类率随时间：{first_last['first_period']} {fmt(first_last['first_rate'], 3)} -> "
                f"{first_last['last_period']} {fmt(first_last['last_rate'], 3)}；{test['method']} p={fmt(test['p_value'], 3)}；"
                f"漂移={'是' if detected else '否'}"
            )
        else:
            summary = (
                f"{p.target} 均值随时间：{first_last['first_period']} {fmt(first_last['first_mean'], 3)} -> "
                f"{first_last['last_period']} {fmt(first_last['last_mean'], 3)}；{test['method']} p={fmt(test['p_value'], 3)}；"
                f"漂移={'是' if detected else '否'}"
            )
    else:
        summary = f"{p.time_column} 按期样本量：{len(rows)} 期（n_total={int(mask.sum())}，period={period}）"
    return ToolResult(summary=summary, wire=wire, ui=ui)


# --------------------------------------------------------------------------- bootstrap CI
class BootstrapParams(BaseModel):
    column: str = Field(description="数值列")
    stat: Literal["mean", "median"] = Field("mean", description="统计量：均值或中位数（重尾时用 median）")
    group_column: str | None = Field(default=None, description="可选分组列；给出时按组报告，并在两组时报告差值 CI")
    n_boot: int = Field(1000, ge=200, le=5000, description="Bootstrap 重采样次数")
    confidence: float = Field(0.95, ge=0.5, le=0.999, description="置信水平")
    seed: int = Field(42, ge=0, le=10**6)


def _bootstrap_stat(
    arr: np.ndarray, stat: str, n_boot: int, confidence: float, seed: int
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = arr.size
    idx = rng.integers(0, n, size=(n_boot, n))
    samples = arr[idx]
    values = samples.mean(axis=1) if stat == "mean" else np.median(samples, axis=1)
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(values, [alpha, 1.0 - alpha])
    point = float(arr.mean() if stat == "mean" else np.median(arr))
    return {
        "estimate": round_sig(point),
        "ci_low": round_sig(float(lo)),
        "ci_high": round_sig(float(hi)),
        "n": int(n),
        "standard_error": round_sig(float(values.std(ddof=1))),
        "n_boot": int(n_boot),
        "confidence": confidence,
    }


@tool(
    "bootstrap_ci",
    category="hypothesis",
    title_zh="Bootstrap 置信区间",
    title_en="Bootstrap confidence interval",
    description=(
        "Non-parametric bootstrap confidence interval for a mean or median (optionally per group, "
        "plus the difference between two groups). Use it to express uncertainty of effect sizes "
        "instead of reporting a point estimate alone, especially for skewed/heavy-tailed columns."
    ),
    params=BootstrapParams,
    cost="low",
    column_fields=("column", "group_column"),
    produces=("table",),
)
def bootstrap_ci(ctx: ToolContext, p: BootstrapParams) -> ToolResult:
    ensure_not_pii(ctx, p.column, p.group_column)
    df = ctx.pdf()
    require_column(df, p.column)
    min_cell = max(5, int(getattr(ctx.broker, "min_cell", 5) or 5))
    min_n = 10
    if p.group_column:
        require_column(df, p.group_column)
        splits = group_splits(df, p.column, p.group_column)
        rows: list[dict[str, Any]] = []
        valid: list[tuple[str, np.ndarray]] = []
        suppressed = 0
        for label, arr in splits:
            arr = arr[np.isfinite(arr)]
            if arr.size < max(min_n, min_cell):
                suppressed += 1
                rows.append({"group": label, "n": int(arr.size), "suppressed": True})
                continue
            rec = {"group": label, **_bootstrap_stat(arr, p.stat, p.n_boot, p.confidence, p.seed)}
            rows.append(rec)
            valid.append((label, arr))
        if not valid:
            raise ValueError("各分组样本量不足（<10），无法给出置信区间")
        difference: dict[str, Any] | None = None
        if len(valid) == 2:
            a, b = valid[0][1], valid[1][1]
            rng = np.random.default_rng(p.seed + 1)
            sa = a[rng.integers(0, a.size, size=(p.n_boot, a.size))]
            sb = b[rng.integers(0, b.size, size=(p.n_boot, b.size))]
            va = sa.mean(axis=1) if p.stat == "mean" else np.median(sa, axis=1)
            vb = sb.mean(axis=1) if p.stat == "mean" else np.median(sb, axis=1)
            diff = va - vb
            alpha = (1.0 - p.confidence) / 2.0
            lo, hi = np.quantile(diff, [alpha, 1.0 - alpha])
            point = float((a.mean() - b.mean()) if p.stat == "mean" else (np.median(a) - np.median(b)))
            difference = {
                "groups": [valid[0][0], valid[1][0]],
                "estimate": round_sig(point),
                "ci_low": round_sig(float(lo)),
                "ci_high": round_sig(float(hi)),
                "excludes_zero": bool(lo > 0 or hi < 0),
            }
        wire = {
            "column": p.column,
            "stat": p.stat,
            "group_column": p.group_column,
            "confidence": p.confidence,
            "n_boot": p.n_boot,
            "min_cell": min_cell,
            "groups": rows,
            "suppressed_small_groups": suppressed,
            "difference": difference,
            "note": "percentile bootstrap; intervals describe estimation uncertainty, not causal effects",
        }
        summary = (
            f"{p.column} {p.stat} 95%CI（{len(rows)} 组，n_boot={p.n_boot}"
            + (f"，差值 {fmt(difference['estimate'], 3)} [{fmt(difference['ci_low'], 3)}, {fmt(difference['ci_high'], 3)}]" if difference else "")
            + "）"
        )
        return ToolResult(
            summary=summary,
            wire=wire,
            ui={"table": table_dict(pd.DataFrame(rows))},
        )
    arr = numeric(df, p.column).dropna().to_numpy(dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < min_n:
        raise ValueError("有效样本不足（<10）")
    rec = _bootstrap_stat(arr, p.stat, p.n_boot, p.confidence, p.seed)
    wire = {
        "column": p.column,
        "stat": p.stat,
        "group_column": None,
        "confidence": p.confidence,
        "n_boot": p.n_boot,
        **rec,
        "note": "percentile bootstrap; interval describes estimation uncertainty, not causal effects",
    }
    summary = (
        f"{p.column} {p.stat}={fmt(rec['estimate'], 3)}，"
        f"{int(p.confidence * 100)}% CI [{fmt(rec['ci_low'], 3)}, {fmt(rec['ci_high'], 3)}]，n={rec['n']}"
    )
    return ToolResult(summary=summary, wire=wire, ui={})
