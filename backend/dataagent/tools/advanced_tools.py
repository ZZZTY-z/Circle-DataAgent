from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from ..charts.figures import biplot, scree_fig
from ..models import ToolResult
from ..profiling import round_sig
from .helpers import (
    ensure_not_pii,
    numeric_columns,
    pii_names,
    require_column,
    table_dict,
    wire_label,
)
from .registry import ToolContext, tool


# --------------------------------------------------------------------------- two-way ANOVA
class TwoWayParams(BaseModel):
    value_column: str
    factor_a: str
    factor_b: str


@tool(
    "two_way_anova",
    category="hypothesis",
    title_zh="双因素方差分析",
    title_en="Two-way ANOVA",
    description=(
        "Two-way ANOVA with interaction. Reports main effects, the interaction term, partial eta squared "
        "and cell means. Use it when two categorical dimensions may jointly affect a numeric outcome."
    ),
    params=TwoWayParams,
    cost="medium",
    column_fields=("value_column", "factor_a", "factor_b"),
    produces=("table",),
)
def two_way_anova(ctx: ToolContext, p: TwoWayParams) -> ToolResult:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    ensure_not_pii(ctx, p.value_column, p.factor_a, p.factor_b)
    df = ctx.pdf()
    require_column(df, p.value_column)
    frame = pd.DataFrame(
        {
            "y": pd.to_numeric(df[p.value_column], errors="coerce"),
            "A": df[p.factor_a].astype(str),
            "B": df[p.factor_b].astype(str),
        }
    ).dropna()
    if len(frame) < 60:
        raise ValueError("有效样本不足（<60）")
    if frame["A"].nunique() < 2 or frame["B"].nunique() < 2:
        raise ValueError("两个因子都至少需要 2 个水平")
    if frame["A"].nunique() > 12 or frame["B"].nunique() > 12:
        raise ValueError("因子水平过多（>12），建议先合并类别")
    cell_counts = frame.groupby(["A", "B"], observed=True).size()
    if cell_counts.empty or int(cell_counts.min()) < 3:
        raise ValueError("存在样本量小于 3 的组合，双因素方差分析不可靠")

    model = smf.ols("y ~ C(A) * C(B)", data=frame).fit()
    table = sm.stats.anova_lm(model, typ=2)
    residual_ss = float(table.loc["Residual", "sum_sq"])
    term_labels = {
        "C(A)": p.factor_a,
        "C(B)": p.factor_b,
        "C(A):C(B)": f"{p.factor_a} × {p.factor_b}",
    }
    rows = []
    for term, label in term_labels.items():
        if term not in table.index:
            continue
        ss = float(table.loc[term, "sum_sq"])
        df_term = float(table.loc[term, "df"])
        f_value = float(table.loc[term, "F"])
        p_value = float(table.loc[term, "PR(>F)"])
        rows.append(
            {
                "term": label,
                "ss": round_sig(ss),
                "df": int(df_term),
                "F": round_sig(f_value),
                "p_value": round_sig(p_value),
                "partial_eta2": round_sig(ss / (ss + residual_ss)) if ss + residual_ss > 0 else None,
                "significant": p_value < 0.05,
            }
        )

    means = (
        frame.groupby(["A", "B"], observed=True)["y"]
        .agg(["mean", "count"])
        .reset_index()
        .sort_values("mean", ascending=False)
    )
    cells = [
        {"a": str(row["A"]), "b": str(row["B"]), "mean": round_sig(float(row["mean"])), "n": int(row["count"])}
        for _, row in means.head(12).iterrows()
    ]
    interaction = next((r for r in rows if "×" in str(r["term"])), None)

    art = ctx.artifacts.save(
        dataset_id=ctx.dataset_id,
        kind="table",
        title={"zh": "双因素方差分析表", "en": "Two-way ANOVA table"},
        table=table_dict(pd.DataFrame(rows)),
    )

    summary = (
        f"two-way ANOVA: interaction p={interaction['p_value'] if interaction else 'n/a'}, "
        f"n={len(frame)}"
    )
    return ToolResult(
        summary=summary,
        wire={
            "value_column": p.value_column,
            "factor_a": p.factor_a,
            "factor_b": p.factor_b,
            "n": int(len(frame)),
            "terms": rows,
            "interaction_significant": bool(interaction and interaction["significant"]),
            "cell_means": cells,
        },
        ui={"terms": rows, "cells": cells},
        artifacts=[art.id],
    )


# --------------------------------------------------------------------------- PCA
class PcaParams(BaseModel):
    features: list[str] | None = None
    color_by: str | None = None
    n_components: int = Field(5, ge=2, le=10)


@tool(
    "pca_analysis",
    category="model",
    title_zh="主成分分析（PCA）",
    title_en="PCA",
    description=(
        "Standardize numeric features, run PCA, report explained variance and loadings, "
        "and produce a scree plot plus a PCA biplot."
    ),
    params=PcaParams,
    cost="medium",
    column_fields=("features", "color_by"),
    produces=("chart", "table"),
)
def pca_analysis(ctx: ToolContext, p: PcaParams) -> ToolResult:
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    ensure_not_pii(ctx, *(p.features or []), p.color_by)
    df = ctx.pdf()
    blocked = pii_names(ctx)
    cols = p.features or [c for c in numeric_columns(df) if c not in blocked]
    cols = [c for c in cols if c in df.columns and c not in blocked]
    if len(cols) < 2:
        raise ValueError("至少需要 2 个数值特征")

    frame = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    if len(frame) < 30:
        raise ValueError("有效样本不足（<30）")
    if len(frame) > 20_000:
        frame = frame.sample(20_000, random_state=42)

    X = StandardScaler().fit_transform(frame.to_numpy(dtype=float))
    components = int(min(p.n_components, X.shape[1], X.shape[0]))
    pca = PCA(n_components=components)
    coords = pca.fit_transform(X)
    explained = pca.explained_variance_ratio_
    cumulative = np.cumsum(explained)

    scree = scree_fig(
        explained, cumulative, title="主成分解释方差" if ctx.locale != "en" else "Explained variance"
    )
    scree_art = ctx.artifacts.save(
        dataset_id=ctx.dataset_id,
        kind="chart",
        title={"zh": "PCA 碎石图", "en": "PCA scree plot"},
        caption={
            "zh": "柱为单个主成分解释的方差，折线为累计解释率。",
            "en": "Bars show individual variance explained; the line is cumulative.",
        },
        fig=scree,
        stats={"pc1": round_sig(float(explained[0]))},
    )

    loadings = pca.components_[:2].T * np.sqrt(pca.explained_variance_[:2])
    labels = None
    if p.color_by and p.color_by in df.columns:
        labels = df.loc[frame.index, p.color_by].astype(str).to_numpy()
    plot = biplot(
        coords[:, :2],
        loadings,
        cols,
        title="PCA 双标图" if ctx.locale != "en" else "PCA biplot",
        labels=labels,
    )
    biplot_art = ctx.artifacts.save(
        dataset_id=ctx.dataset_id,
        kind="chart",
        title={"zh": "PCA 双标图", "en": "PCA biplot"},
        caption={
            "zh": "点为样本在 PC1/PC2 的投影，箭头为原始变量的载荷方向。",
            "en": "Points are samples projected on PC1/PC2; arrows show variable loadings.",
        },
        fig=plot,
        stats={"pc1_pct": round_sig(float(explained[0] * 100))},
    )

    loading_table = pd.DataFrame(
        {"feature": cols, "PC1": pca.components_[0], "PC2": pca.components_[1] if components > 1 else 0.0}
    )
    loading_table["abs_pc1"] = loading_table["PC1"].abs()
    loading_table = loading_table.sort_values("abs_pc1", ascending=False).drop(columns=["abs_pc1"])
    table_art = ctx.artifacts.save(
        dataset_id=ctx.dataset_id,
        kind="table",
        title={"zh": "PCA 载荷", "en": "PCA loadings"},
        table=table_dict(loading_table),
    )

    return ToolResult(
        summary=(
            f"PCA: PC1={round_sig(float(explained[0] * 100))}%, "
            f"PC1+PC2={round_sig(float(cumulative[min(1, len(cumulative) - 1)] * 100))}%, "
            f"n={len(frame)}"
        ),
        wire={
            "features": cols,
            "n": int(len(frame)),
            "explained_pct": [round_sig(float(v * 100)) for v in explained],
            "cumulative_pct": [round_sig(float(v * 100)) for v in cumulative],
            "top_loadings_pc1": loading_table.head(6).to_dict("records"),
            "note": "PCA 对量纲敏感；本工具已在本地标准化",
        },
        ui={"loadings": loading_table.to_dict("records")},
        artifacts=[scree_art.id, biplot_art.id, table_art.id],
    )


# --------------------------------------------------------------------------- power
class PowerParams(BaseModel):
    test: str = Field("ttest", description="ttest | anova | proportion")
    effect_size: float = Field(0.5, gt=0)
    alpha: float = Field(0.05, gt=0, lt=0.5)
    power: float = Field(0.8, gt=0.05, lt=0.999)
    groups: int = Field(2, ge=2, le=12)
    sample_size: int | None = Field(None, ge=2, description="Per-group n, to compute achieved power")


@tool(
    "power_analysis",
    category="hypothesis",
    title_zh="功效分析与样本量",
    title_en="Power analysis",
    description=(
        "Compute the required per-group sample size for a target power, or the achieved power "
        "for a given n. Supports t-test (d), ANOVA (f) and two-proportion (h)."
    ),
    params=PowerParams,
    cost="low",
)
def power_analysis(ctx: ToolContext, p: PowerParams) -> ToolResult:
    from statsmodels.stats.power import FTestAnovaPower, NormalIndPower, TTestIndPower

    test = p.test.lower()
    if test not in ("ttest", "anova", "proportion"):
        raise ValueError("test 必须是 ttest / anova / proportion")

    if test == "ttest":
        solver = TTestIndPower()
        required = float(
            solver.solve_power(effect_size=p.effect_size, alpha=p.alpha, power=p.power, ratio=1.0)
        )
        achieved = (
            float(
                solver.power(
                    effect_size=p.effect_size, nobs1=p.sample_size, alpha=p.alpha, ratio=1.0
                )
            )
            if p.sample_size
            else None
        )
        effect_label = "Cohen's d"
    elif test == "anova":
        solver = FTestAnovaPower()
        required = float(
            solver.solve_power(
                effect_size=p.effect_size, alpha=p.alpha, power=p.power, k_groups=p.groups
            )
        )
        achieved = (
            float(
                solver.power(
                    effect_size=p.effect_size, nobs=p.sample_size, alpha=p.alpha, k_groups=p.groups
                )
            )
            if p.sample_size
            else None
        )
        effect_label = "Cohen's f"
    else:
        solver = NormalIndPower()
        required = float(
            solver.solve_power(effect_size=p.effect_size, alpha=p.alpha, power=p.power, ratio=1.0)
        )
        achieved = (
            float(
                solver.power(
                    effect_size=p.effect_size, nobs1=p.sample_size, alpha=p.alpha, ratio=1.0
                )
            )
            if p.sample_size
            else None
        )
        effect_label = "Cohen's h"

    required_n = int(np.ceil(required))
    if p.sample_size:
        summary = (
            f"{test}: n={p.sample_size}/group → power={round_sig(achieved)}, "
            f"需要 {required_n}/group 才能达到 {p.power}"
        )
    else:
        summary = f"{test}: 每组需要 {required_n} 个样本（power={p.power}, alpha={p.alpha}）"

    return ToolResult(
        summary=summary,
        wire={
            "test": test,
            "effect_size": round_sig(p.effect_size),
            "effect_label": effect_label,
            "alpha": p.alpha,
            "target_power": p.power,
            "required_n_per_group": required_n,
            "achieved_power": round_sig(achieved) if achieved is not None else None,
            "groups": p.groups,
            "note": "样本量按每组计算；实际分析还需考虑脱落与多重比较",
        },
        ui={},
    )


# --------------------------------------------------------------------------- VIF
class VifParams(BaseModel):
    features: list[str] | None = None


@tool(
    "vif_report",
    category="hypothesis",
    title_zh="多重共线性诊断（VIF）",
    title_en="VIF report",
    description="Variance inflation factors for numeric features. VIF > 10 indicates serious multicollinearity.",
    params=VifParams,
    cost="low",
    column_fields=("features",),
    produces=("table",),
)
def vif_report(ctx: ToolContext, p: VifParams) -> ToolResult:
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    df = ctx.pdf()
    blocked = pii_names(ctx)
    cols = p.features or [c for c in numeric_columns(df) if c not in blocked]
    cols = [c for c in cols if c in df.columns and c not in blocked]
    if len(cols) < 2:
        raise ValueError("至少需要 2 个数值特征")
    frame = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    if len(frame) < 20:
        raise ValueError("有效样本不足（<20）")
    frame = frame.loc[:, frame.std() > 0]
    if frame.shape[1] < 2:
        raise ValueError("去掉常量列后不足 2 个特征")

    values = frame.to_numpy(dtype=float)
    rows = []
    for index, name in enumerate(frame.columns):
        try:
            vif = float(variance_inflation_factor(values, index))
        except (ValueError, ZeroDivisionError):
            vif = float("nan")
        rows.append(
            {
                "feature": name,
                "vif": round_sig(vif) if np.isfinite(vif) else None,
                "flag": "severe" if np.isfinite(vif) and vif > 10 else ("warn" if np.isfinite(vif) and vif > 5 else "ok"),
            }
        )
    table = pd.DataFrame(rows).sort_values("vif", ascending=False, na_position="last")
    art = ctx.artifacts.save(
        dataset_id=ctx.dataset_id,
        kind="table",
        title={"zh": "方差膨胀因子（VIF）", "en": "VIF table"},
        table=table_dict(table),
    )
    severe = int(sum(1 for r in rows if r["flag"] == "severe"))
    warn = int(sum(1 for r in rows if r["flag"] == "warn"))
    return ToolResult(
        summary=f"VIF: {severe} severe (>10), {warn} warn (5-10), max={table['vif'].max()}",
        wire={
            "features": rows,
            "severe_count": severe,
            "warn_count": warn,
            "max_vif": round_sig(float(table["vif"].max())) if table["vif"].notna().any() else None,
            "note": "VIF>10 建议删除/合并变量或使用正则化回归",
        },
        ui={"table": table.to_dict("records")},
        artifacts=[art.id],
    )


# --------------------------------------------------------------------------- A/B test
class AbParams(BaseModel):
    group_column: str
    success_column: str
    success_value: str | None = None
    alpha: float = Field(0.05, gt=0, lt=0.5)


@tool(
    "ab_test",
    category="hypothesis",
    title_zh="A/B 实验检验",
    title_en="A/B test",
    description=(
        "Compare conversion rates across 2+ groups with a two-proportion z-test or chi-square, "
        "including absolute lift and a confidence interval."
    ),
    params=AbParams,
    cost="low",
    column_fields=("group_column", "success_column"),
    produces=("table",),
)
def ab_test(ctx: ToolContext, p: AbParams) -> ToolResult:
    from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

    ensure_not_pii(ctx, p.group_column, p.success_column)
    df = ctx.pdf()
    require_column(df, p.group_column)
    require_column(df, p.success_column)

    raw = df[p.success_column]
    numeric_success = pd.to_numeric(raw, errors="coerce")
    if p.success_value is not None:
        success = raw.astype(str) == str(p.success_value)
    elif numeric_success.notna().mean() > 0.8 and set(numeric_success.dropna().unique()) <= {0, 1}:
        success = numeric_success == 1
    else:
        values = raw.dropna().astype(str).unique()
        if len(values) != 2:
            raise ValueError("成功列不是二值，请指定 success_value")
        preferred = next(
            (v for v in values if str(v).lower() in ("1", "yes", "true", "是", "成功", "converted")),
            values[-1],
        )
        success = raw.astype(str) == preferred

    frame = pd.DataFrame({"group": df[p.group_column].astype(str), "success": success}).dropna()
    frame = frame[frame["group"] != "nan"]
    groups = frame["group"].value_counts()
    if len(groups) < 2:
        raise ValueError("分组列至少需要 2 个组")
    if len(groups) > 6:
        frame = frame[frame["group"].isin(groups.head(6).index)]

    stats = (
        frame.groupby("group", observed=True)["success"]
        .agg(["sum", "count", "mean"])
        .sort_values("mean", ascending=False)
    )
    stats = stats.rename(columns={"sum": "conversions", "count": "n", "mean": "rate"})
    stats["rate"] = stats["rate"].astype(float)

    groups_list = list(stats.index)
    result: dict = {
        "group_column": p.group_column,
        "success_column": p.success_column,
        "groups": [
            {
                "group": str(name),
                "n": int(row["n"]),
                "conversions": int(row["conversions"]),
                "rate": round_sig(float(row["rate"])),
            }
            for name, row in stats.iterrows()
        ],
    }

    if len(groups_list) == 2:
        high, low = groups_list[0], groups_list[1]
        count_high = int(stats.loc[high, "conversions"])
        n_high = int(stats.loc[high, "n"])
        count_low = int(stats.loc[low, "conversions"])
        n_low = int(stats.loc[low, "n"])
        z_stat, p_value = proportions_ztest([count_high, count_low], [n_high, n_low])
        diff = float(stats.loc[high, "rate"] - stats.loc[low, "rate"])
        lift = diff / float(stats.loc[low, "rate"]) if float(stats.loc[low, "rate"]) > 0 else None
        try:
            ci_low, ci_high = confint_proportions_2indep(
                count_high, n_high, count_low, n_low, method="wald"
            )
            ci = [round_sig(float(ci_low)), round_sig(float(ci_high))]
        except (ValueError, ZeroDivisionError):
            ci = None
        result.update(
            {
                "test": "two-proportion z-test",
                "baseline": str(low),
                "variant": str(high),
                "absolute_diff": round_sig(diff),
                "relative_lift": round_sig(lift),
                "p_value": round_sig(float(p_value)),
                "significant": float(p_value) < p.alpha,
                "diff_ci_95": ci,
                "z_stat": round_sig(float(z_stat)),
            }
        )
        summary = (
            f"A/B: {wire_label(ctx, high)} {round_sig(float(stats.loc[high, 'rate']) * 100)}% vs "
            f"{wire_label(ctx, low)} {round_sig(float(stats.loc[low, 'rate']) * 100)}%, lift={round_sig(lift)}, "
            f"p={round_sig(float(p_value))}"
        )
    else:
        from scipy.stats import chi2_contingency

        table = pd.crosstab(frame["group"], frame["success"])
        chi2, p_value, dof, _ = chi2_contingency(table.values, correction=False)
        result.update(
            {
                "test": "chi-square",
                "chi2": round_sig(float(chi2)),
                "dof": int(dof),
                "p_value": round_sig(float(p_value)),
                "significant": float(p_value) < p.alpha,
            }
        )
        summary = f"A/B ({len(groups_list)} groups): chi2 p={round_sig(float(p_value))}"

    art = ctx.artifacts.save(
        dataset_id=ctx.dataset_id,
        kind="table",
        title={"zh": "A/B 分组转化", "en": "A/B group conversion"},
        table=table_dict(stats.reset_index()),
    )
    return ToolResult(
        summary=summary,
        wire=result,
        ui={"table": stats.reset_index().to_dict("records")},
        artifacts=[art.id],
    )
