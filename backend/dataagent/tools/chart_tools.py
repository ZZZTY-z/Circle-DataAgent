from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy import stats

from ..charts.figures import (
    acf_pacf,
    bar_categorical,
    box_plot,
    calendar_heatmap,
    calibration_fig,
    cluster_diagnostics_fig,
    ecdf_plot,
    grouped_bar_means,
    hexbin_plot,
    histogram,
    influence_fig,
    lag_plot_fig,
    learning_curve_fig,
    line_series,
    mean_ci,
    mosaic_plot,
    pairplot,
    pp_plot,
    pr_curve_fig,
    qq_plot,
    raincloud_plot,
    residual_panel,
    ridgeline_plot,
    roc_curve_fig,
    sankey_fig,
    scatter,
    seasonal_subseries_plot,
    violin_plot,
)
from ..charts.theme import base_layout
from ..models import ToolResult
from ..profiling import round_sig
from .helpers import (
    date_series,
    ensure_not_pii,
    group_splits,
    numeric,
    numeric_columns,
    pii_names,
    require_column,
    wire_label,
)
from .registry import ToolContext, tool


def L(ctx: ToolContext, zh: str, en: str) -> str:
    return zh if ctx.locale != "en" else en


def save_chart(
    ctx: ToolContext,
    fig,
    *,
    title_zh: str,
    title_en: str,
    caption_zh: str = "",
    caption_en: str = "",
    stats_payload: dict | None = None,
) -> str:
    artifact = ctx.artifacts.save(
        dataset_id=ctx.dataset_id,
        kind="chart",
        title={"zh": title_zh, "en": title_en},
        caption={"zh": caption_zh, "en": caption_en},
        fig=fig,
        stats=stats_payload or {},
    )
    return artifact.id


def _positions(ctx: ToolContext, column: str, group_by: str | None, max_groups: int = 8):
    df = ctx.pdf()
    require_column(df, column)
    if group_by is None:
        values = pd.to_numeric(df[column], errors="coerce").dropna().to_numpy(dtype=float)
        if values.size == 0:
            raise ValueError(f"列 {column} 没有有效数值")
        return [("全部", values)]
    splits = group_splits(df, column, group_by, max_groups=max_groups)
    if not splits:
        raise ValueError("分组后没有有效数值")
    return splits


# --------------------------------------------------------------------------- histogram
class HistParams(BaseModel):
    column: str
    group_by: str | None = None
    bins: int = Field(30, ge=5, le=120)
    kde: bool = True


@tool(
    "plot_histogram",
    category="chart",
    title_zh="直方图",
    title_en="Histogram",
    description="Histogram with optional KDE and grouping. Returns distribution stats for interpretation.",
    params=HistParams,
    cost="low",
    column_fields=("column", "group_by"),
    produces=("chart",),
)
def plot_histogram(ctx: ToolContext, p: HistParams) -> ToolResult:
    ensure_not_pii(ctx, p.column, p.group_by)
    splits = _positions(ctx, p.column, p.group_by)
    arr = splits[0][1]
    fig = histogram(
        splits,
        title=L(ctx, f"{p.column} 分布", f"Distribution of {p.column}"),
        x_title=p.column,
        bins=p.bins,
        kde=p.kde,
    )
    art_id = save_chart(
        ctx,
        fig,
        title_zh=f"{p.column} 直方图",
        title_en=f"Histogram of {p.column}",
        caption_zh="直方图展示分布形状；叠加曲线为核密度估计。",
        caption_en="Histogram of the distribution with a KDE overlay.",
        stats_payload={"column": p.column, "n": int(arr.size)},
    )
    wire = {
        "column": p.column,
        "n": int(arr.size),
        "mean": round_sig(float(arr.mean())),
        "std": round_sig(float(arr.std(ddof=1))),
        "skew": round_sig(float(stats.skew(arr))),
        "kurtosis": round_sig(float(stats.kurtosis(arr))),
        "min": round_sig(float(arr.min())),
        "max": round_sig(float(arr.max())),
        "p5": round_sig(float(np.quantile(arr, 0.05))),
        "p95": round_sig(float(np.quantile(arr, 0.95))),
        "groups": len(splits),
    }
    return ToolResult(
        summary=f"histogram {p.column}: n={arr.size}, skew={wire['skew']}, outliers beyond p5-p95",
        wire=wire,
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


# --------------------------------------------------------------------------- QQ / PP
class ProbPlotParams(BaseModel):
    column: str
    group_by: str | None = None


@tool(
    "plot_qq",
    category="chart",
    title_zh="Q-Q 图",
    title_en="Q-Q plot",
    description="Q-Q plot against the normal distribution. Points on the line imply normality.",
    params=ProbPlotParams,
    cost="low",
    column_fields=("column", "group_by"),
    produces=("chart",),
)
def plot_qq(ctx: ToolContext, p: ProbPlotParams) -> ToolResult:
    ensure_not_pii(ctx, p.column, p.group_by)
    splits = _positions(ctx, p.column, p.group_by)
    arr = np.concatenate([s[1] for s in splits])
    normal_p = float(stats.shapiro(arr).pvalue) if 8 <= arr.size <= 5000 else None
    fig = qq_plot(splits, title=L(ctx, f"{p.column} 正态 Q-Q 图", f"Normal Q-Q: {p.column}"))
    art_id = save_chart(
        ctx,
        fig,
        title_zh=f"{p.column} Q-Q 图",
        title_en=f"Q-Q plot of {p.column}",
        caption_zh="点越贴近虚线，越接近正态分布；两端偏离说明厚尾或偏态。",
        caption_en="Points close to the dashed line indicate normality; tail deviations mean skew or heavy tails.",
        stats_payload={"column": p.column, "shapiro_p": round_sig(normal_p)},
    )
    wire = {
        "column": p.column,
        "n": int(arr.size),
        "skew": round_sig(float(stats.skew(arr))),
        "kurtosis": round_sig(float(stats.kurtosis(arr))),
        "shapiro_p": round_sig(normal_p) if normal_p is not None else None,
        "normal_at_0.05": (normal_p > 0.05) if normal_p is not None else None,
    }
    return ToolResult(
        summary=f"QQ {p.column}: n={arr.size}, shapiro_p={wire['shapiro_p']}, skew={wire['skew']}",
        wire=wire,
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


@tool(
    "plot_pp",
    category="chart",
    title_zh="P-P 图",
    title_en="P-P plot",
    description="P-P plot of empirical vs theoretical normal CDF. A straight diagonal implies normality.",
    params=ProbPlotParams,
    cost="low",
    column_fields=("column", "group_by"),
    produces=("chart",),
)
def plot_pp(ctx: ToolContext, p: ProbPlotParams) -> ToolResult:
    ensure_not_pii(ctx, p.column, p.group_by)
    splits = _positions(ctx, p.column, p.group_by)
    arr = np.concatenate([s[1] for s in splits])
    fig = pp_plot(splits, title=L(ctx, f"{p.column} 正态 P-P 图", f"Normal P-P: {p.column}"))
    art_id = save_chart(
        ctx,
        fig,
        title_zh=f"{p.column} P-P 图",
        title_en=f"P-P plot of {p.column}",
        caption_zh="经验累积概率与理论累积概率的对比；偏离对角线说明分布不匹配。",
        caption_en="Empirical vs theoretical CDF; departure from the diagonal indicates non-normality.",
        stats_payload={"column": p.column},
    )
    wire = {
        "column": p.column,
        "n": int(arr.size),
        "skew": round_sig(float(stats.skew(arr))),
        "kurtosis": round_sig(float(stats.kurtosis(arr))),
    }
    return ToolResult(
        summary=f"PP {p.column}: n={arr.size}, skew={wire['skew']}, kurt={wire['kurtosis']}",
        wire=wire,
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


# --------------------------------------------------------------------------- mean CI
class MeanParams(BaseModel):
    value_column: str
    group_column: str
    kind: Literal["bar", "point"] = "bar"
    confidence: float = Field(0.95, ge=0.5, le=0.999)


@tool(
    "plot_mean_ci",
    category="chart",
    title_zh="均值与置信区间",
    title_en="Mean with CI",
    description="Group means with confidence interval error bars (the classic mean plot).",
    params=MeanParams,
    cost="low",
    column_fields=("value_column", "group_column"),
    produces=("chart",),
)
def plot_mean_ci(ctx: ToolContext, p: MeanParams) -> ToolResult:
    ensure_not_pii(ctx, p.value_column, p.group_column)
    splits = group_splits(ctx.pdf(), p.value_column, p.group_column)
    fig = mean_ci(
        splits,
        title=L(ctx, f"{p.group_column} 各组的 {p.value_column} 均值", f"Mean of {p.value_column} by {p.group_column}"),
        y_title=p.value_column,
        kind=p.kind,
        confidence=p.confidence,
    )
    groups = []
    for label, arr in splits:
        if arr.size < 2:
            continue
        se = arr.std(ddof=1) / np.sqrt(arr.size)
        margin = stats.t.ppf(0.5 + p.confidence / 2, arr.size - 1) * se
        groups.append(
            {
                "group": label,
                "n": int(arr.size),
                "mean": round_sig(float(arr.mean())),
                "ci_low": round_sig(float(arr.mean() - margin)),
                "ci_high": round_sig(float(arr.mean() + margin)),
            }
        )
    art_id = save_chart(
        ctx,
        fig,
        title_zh=f"{p.value_column} 分组均值（{int(p.confidence * 100)}% CI）",
        title_en=f"Mean of {p.value_column} by {p.group_column} ({int(p.confidence * 100)}% CI)",
        caption_zh="误差线为均值的置信区间；区间不重叠通常意味着差异显著。",
        caption_en="Error bars are confidence intervals; non-overlapping intervals suggest a real difference.",
        stats_payload={"groups": groups[:12]},
    )
    widest = max(groups, key=lambda g: abs((g["ci_high"] or 0) - (g["ci_low"] or 0))) if groups else None
    wire = {"value_column": p.value_column, "group_column": p.group_column, "groups": groups[:12], "widest_ci_group": widest["group"] if widest else None}
    return ToolResult(
        summary=f"mean plot: {len(groups)} groups, widest CI {wire_label(ctx, widest['group']) if widest else 'n/a'}",
        wire=wire,
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


# --------------------------------------------------------------------------- box
class BoxParams(BaseModel):
    value_column: str
    group_column: str


@tool(
    "plot_box",
    category="chart",
    title_zh="箱线图",
    title_en="Box plot",
    description="Box plot by group, showing median, IQR and outliers.",
    params=BoxParams,
    cost="low",
    column_fields=("value_column", "group_column"),
    produces=("chart",),
)
def plot_box(ctx: ToolContext, p: BoxParams) -> ToolResult:
    ensure_not_pii(ctx, p.value_column, p.group_column)
    splits = group_splits(ctx.pdf(), p.value_column, p.group_column)
    fig = box_plot(
        splits,
        title=L(ctx, f"{p.group_column} 各组的 {p.value_column}", f"{p.value_column} by {p.group_column}"),
        y_title=p.value_column,
    )
    stats_rows = []
    for label, arr in splits:
        q1, q3 = np.quantile(arr, [0.25, 0.75])
        stats_rows.append(
            {
                "group": label,
                "n": int(arr.size),
                "median": round_sig(float(np.median(arr))),
                "q1": round_sig(float(q1)),
                "q3": round_sig(float(q3)),
                "iqr": round_sig(float(q3 - q1)),
            }
        )
    art_id = save_chart(
        ctx,
        fig,
        title_zh=f"{p.value_column} 分组箱线图",
        title_en=f"Box plot of {p.value_column}",
        caption_zh="箱体为四分位距，中线为中位数，散点为离群值。",
        caption_en="Box = IQR, middle line = median, dots = outliers.",
        stats_payload={"groups": stats_rows},
    )
    return ToolResult(
        summary=f"box plot: {len(stats_rows)} groups",
        wire={"value_column": p.value_column, "group_column": p.group_column, "groups": stats_rows[:12]},
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


# --------------------------------------------------------------------------- scatter
class ScatterParams(BaseModel):
    x: str
    y: str
    color_by: str | None = None
    trendline: bool = True


@tool(
    "plot_scatter",
    category="chart",
    title_zh="散点图",
    title_en="Scatter plot",
    description="Scatter plot with optional least-squares trend line; returns correlation and slope.",
    params=ScatterParams,
    cost="low",
    column_fields=("x", "y", "color_by"),
    produces=("chart",),
)
def plot_scatter(ctx: ToolContext, p: ScatterParams) -> ToolResult:
    ensure_not_pii(ctx, p.x, p.y, p.color_by)
    df = ctx.pdf()
    xv = numeric(df, p.x)
    yv = numeric(df, p.y)
    frame = pd.DataFrame({"x": xv, "y": yv})
    if p.color_by:
        frame["c"] = df[p.color_by].astype(str)
        frame = frame.dropna(subset=["x", "y"])
        labels = frame["c"].tolist()
    else:
        frame = frame.dropna()
        labels = None
    if len(frame) < 5:
        raise ValueError("有效成对样本不足（<5）")
    if len(frame) > 5000:
        frame = frame.sample(5000, random_state=42)

    fig = scatter(
        frame["x"].to_numpy(),
        frame["y"].to_numpy(),
        title=L(ctx, f"{p.x} 与 {p.y} 的关系", f"{p.x} vs {p.y}"),
        x_title=p.x,
        y_title=p.y,
        labels=labels,
        trendline=p.trendline,
    )
    r, pval = stats.pearsonr(frame["x"], frame["y"])
    slope, intercept, _, _, _ = stats.linregress(frame["x"], frame["y"])
    art_id = save_chart(
        ctx,
        fig,
        title_zh=f"{p.x} vs {p.y} 散点图",
        title_en=f"{p.x} vs {p.y}",
        caption_zh=f"拟合线斜率 {slope:.3g}，Pearson r={r:.3f}。相关不代表因果。",
        caption_en=f"Slope {slope:.3g}, Pearson r={r:.3f}. Correlation is not causation.",
        stats_payload={"r": round_sig(float(r)), "n": int(len(frame))},
    )
    wire = {
        "x": p.x,
        "y": p.y,
        "n": int(len(frame)),
        "pearson_r": round_sig(float(r)),
        "p_value": round_sig(float(pval)),
        "slope": round_sig(float(slope)),
        "intercept": round_sig(float(intercept)),
    }
    return ToolResult(
        summary=f"scatter {p.x}~{p.y}: r={wire['pearson_r']}, p={wire['p_value']}, n={wire['n']}",
        wire=wire,
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


# --------------------------------------------------------------------------- line
class LineParams(BaseModel):
    x: str
    y: str
    group_by: str | None = None


@tool(
    "plot_line",
    category="chart",
    title_zh="折线图",
    title_en="Line chart",
    description="Line chart over time or an ordered numeric axis, optionally split by group.",
    params=LineParams,
    cost="low",
    column_fields=("x", "y", "group_by"),
    produces=("chart",),
)
def plot_line(ctx: ToolContext, p: LineParams) -> ToolResult:
    ensure_not_pii(ctx, p.x, p.y, p.group_by)
    df = ctx.pdf()
    require_column(df, p.x)
    yv = numeric(df, p.y)
    frame = pd.DataFrame({"x": df[p.x], "y": yv}).dropna()
    if frame.empty:
        raise ValueError("没有有效数据")

    parsed = pd.to_datetime(frame["x"], errors="coerce", format="mixed")
    use_dates = parsed.notna().mean() > 0.8
    frame["x"] = parsed if use_dates else frame["x"].astype(str)
    if use_dates:
        frame = frame.sort_values("x")
        xs = frame["x"].dt.strftime("%Y-%m-%d").tolist()
    else:
        xs = frame["x"].tolist()

    series: list[tuple[str, list, list]] = []
    if p.group_by:
        frame["g"] = df.loc[frame.index, p.group_by].astype(str)
        counts = frame["g"].value_counts()
        for label in counts.head(5).index:
            sub = frame[frame["g"] == label]
            if use_dates:
                sx = sub["x"].dt.strftime("%Y-%m-%d").tolist()
            else:
                sx = sub["x"].tolist()
            series.append((str(label), sx, sub["y"].tolist()))
    else:
        series.append((p.y, xs, frame["y"].tolist()))

    fig = line_series(
        series,
        title=L(ctx, f"{p.y} 趋势", f"Trend of {p.y}"),
        x_title=p.x,
        y_title=p.y,
    )
    first, last = frame["y"].iloc[0], frame["y"].iloc[-1]
    change = (float(last) - float(first)) / abs(float(first)) * 100 if first else None
    art_id = save_chart(
        ctx,
        fig,
        title_zh=f"{p.y} 趋势",
        title_en=f"Trend of {p.y}",
        caption_zh="折线展示随时间（或有序轴）的变化；注意缺失时间点会造成断点。",
        caption_en="Line chart over time; missing timestamps create gaps.",
        stats_payload={"first": round_sig(float(first)), "last": round_sig(float(last))},
    )
    wire = {
        "x": p.x,
        "y": p.y,
        "n": int(len(frame)),
        "first": round_sig(float(first)),
        "last": round_sig(float(last)),
        "change_pct": round_sig(change),
        "groups": len(series),
    }
    return ToolResult(
        summary=f"line {p.y}: n={len(frame)}, change={wire['change_pct']}%, groups={len(series)}",
        wire=wire,
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


# --------------------------------------------------------------------------- residual plot
class ResidualParams(BaseModel):
    target: str
    features: list[str] | None = None


@tool(
    "plot_residual",
    category="chart",
    title_zh="残差图",
    title_en="Residual plots",
    description="Fit OLS and draw the 4-panel residual diagnostics (residual vs fitted, QQ, scale-location, histogram).",
    params=ResidualParams,
    cost="medium",
    column_fields=("target", "features"),
    produces=("chart",),
)
def plot_residual(ctx: ToolContext, p: ResidualParams) -> ToolResult:
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import het_breuschpagan
    from statsmodels.stats.stattools import durbin_watson

    from .model_tools import _design_matrix, _numeric_target

    df = ctx.pdf()
    ensure_not_pii(ctx, p.target)
    X, y_raw = _design_matrix(df, p.target, p.features, exclude=pii_names(ctx))
    y = _numeric_target(y_raw)
    mask = y.notna()
    Xc = sm.add_constant(X.loc[mask], has_constant="add")
    y = y.loc[mask].astype(float)
    if len(y) < 20:
        raise ValueError("有效样本不足（<20）")
    model = sm.OLS(y, Xc).fit()
    fitted = np.asarray(model.fittedvalues, dtype=float)
    resid = np.asarray(model.resid, dtype=float)

    fig = residual_panel(fitted, resid, title=L(ctx, f"{p.target} 回归残差诊断", f"Residual diagnostics: {p.target}"))
    with np.errstate(all="ignore"):
        bp_p = float(het_breuschpagan(resid, Xc)[1])
    dw = float(durbin_watson(resid))
    art_id = save_chart(
        ctx,
        fig,
        title_zh=f"{p.target} 残差诊断",
        title_en=f"Residual diagnostics of {p.target}",
        caption_zh="残差应随机分布在 0 附近；若呈漏斗或曲线，说明异方差或模型设定不足。",
        caption_en="Residuals should be random around zero; funnels or curves indicate misspecification.",
        stats_payload={"r2": round_sig(float(model.rsquared)), "bp_p": round_sig(bp_p)},
    )
    wire = {
        "target": p.target,
        "n": int(len(y)),
        "r2": round_sig(float(model.rsquared)),
        "breusch_pagan_p": round_sig(bp_p),
        "durbin_watson": round_sig(dw),
        "flags": [
            *(["heteroskedasticity"] if bp_p < 0.05 else []),
            *(["autocorrelation"] if dw < 1.5 or dw > 2.5 else []),
        ],
    }
    return ToolResult(
        summary=f"residuals {p.target}: R2={wire['r2']}, BP p={wire['breusch_pagan_p']}, DW={wire['durbin_watson']}",
        wire=wire,
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


# --------------------------------------------------------------------------- ACF / PACF
class AcfParams(BaseModel):
    column: str
    lags: int = Field(40, ge=5, le=120)


@tool(
    "plot_acf_pacf",
    category="chart",
    title_zh="ACF / PACF",
    title_en="ACF / PACF",
    description="Autocorrelation and partial autocorrelation plots, used to choose ARIMA orders.",
    params=AcfParams,
    cost="low",
    column_fields=("column",),
    produces=("chart",),
)
def plot_acf_pacf(ctx: ToolContext, p: AcfParams) -> ToolResult:
    ensure_not_pii(ctx, p.column)
    from statsmodels.tsa.stattools import acf

    arr = numeric(ctx.pdf(), p.column, allow_partial=True).dropna().to_numpy(dtype=float)
    if arr.size < 20:
        raise ValueError("有效观测不足（<20）")
    fig = acf_pacf(arr, title=L(ctx, f"{p.column} 自相关", f"Autocorrelation: {p.column}"), lags=p.lags)
    values = acf(arr, nlags=min(p.lags, arr.size // 2 - 1), fft=True)
    peak = int(np.argmax(np.abs(values[1:])) + 1) if len(values) > 1 else 0
    art_id = save_chart(
        ctx,
        fig,
        title_zh=f"{p.column} ACF / PACF",
        title_en=f"ACF / PACF of {p.column}",
        caption_zh="超出虚线的滞后项通常显著；ACF 拖尾、PACF 截尾提示 AR 结构。",
        caption_en="Lags beyond the dashed band are significant; patterns guide ARIMA orders.",
        stats_payload={"peak_lag": peak, "peak_acf": round_sig(float(values[peak]))},
    )
    wire = {
        "column": p.column,
        "n": int(arr.size),
        "peak_lag": peak,
        "peak_acf": round_sig(float(values[peak])),
        "significant_lags": [i for i, v in enumerate(values[1:], start=1) if abs(v) > 1.96 / np.sqrt(arr.size)][:12],
    }
    return ToolResult(
        summary=f"ACF {p.column}: peak lag={peak}, acf={wire['peak_acf']}",
        wire=wire,
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


# --------------------------------------------------------------------------- missing
class MissingParams(BaseModel):
    top_n: int = Field(20, ge=5, le=50)


@tool(
    "plot_missing",
    category="chart",
    title_zh="缺失值概览",
    title_en="Missing values",
    description="Bar chart of missing rates per column plus an overall missing summary.",
    params=MissingParams,
    cost="low",
    produces=("chart",),
)
def plot_missing(ctx: ToolContext, p: MissingParams) -> ToolResult:
    import plotly.graph_objects as go

    df = ctx.pdf()
    missing = (df.isna().mean() * 100).sort_values(ascending=False)
    missing = missing[missing > 0].head(p.top_n)
    if missing.empty:
        return ToolResult(summary="no missing values", wire={"missing_pct": 0, "columns": []}, ui={})

    values = [float(v) for v in missing.values]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=[str(c) for c in missing.index],
            orientation="h",
            marker={"color": "#F0A868", "opacity": 0.85},
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        **base_layout(
            title=L(ctx, "缺失值比例", "Missing rate"),
            x_title="%",
            height=max(320, 26 * len(missing)),
            bargap=0.55,
        )
    )
    # A percentage axis must stay on 0–100 so a single 14% column is not
    # stretched across the whole card and mistaken for a full-solid bar.
    fig.update_xaxes(range=[0, 100], ticksuffix="%", autorange=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    art_id = save_chart(
        ctx,
        fig,
        title_zh="缺失值概览",
        title_en="Missing values overview",
        caption_zh="仅显示存在缺失的列；缺失机制（随机/非随机）会影响插补策略。",
        caption_en="Only columns with missing values are shown.",
        stats_payload={"overall_pct": round_sig(float(df.isna().to_numpy().mean() * 100))},
    )
    wire = {
        "overall_pct": round_sig(float(df.isna().to_numpy().mean() * 100)),
        "columns": [{"column": str(c), "missing_pct": round_sig(float(v))} for c, v in missing.items()],
    }
    return ToolResult(
        summary=f"missing: overall {wire['overall_pct']}%, worst {missing.index[0]} {missing.iloc[0]:.1f}%",
        wire=wire,
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


# --------------------------------------------------------------------------- grouped means
class GroupedMeanParams(BaseModel):
    value_column: str
    x_column: str
    group_column: str
    confidence: float = Field(0.95, ge=0.5, le=0.999)


@tool(
    "plot_grouped_means",
    category="chart",
    title_zh="分组均值对比",
    title_en="Grouped means",
    description=(
        "Grouped bar chart of a numeric value by two categorical dimensions (e.g. region × gender). "
        "Shows confidence intervals and is the natural follow-up to a significant interaction."
    ),
    params=GroupedMeanParams,
    cost="low",
    column_fields=("value_column", "x_column", "group_column"),
    produces=("chart",),
)
def plot_grouped_means(ctx: ToolContext, p: GroupedMeanParams) -> ToolResult:
    ensure_not_pii(ctx, p.value_column, p.x_column, p.group_column)
    df = ctx.pdf()
    value = numeric(df, p.value_column)
    frame = pd.DataFrame(
        {
            "x": df[p.x_column].astype(str),
            "g": df[p.group_column].astype(str),
            "v": value,
        }
    ).dropna()
    if frame.empty:
        raise ValueError("没有有效的交叉数据")

    x_levels = frame["x"].value_counts().head(6).index.tolist()
    g_levels = frame["g"].value_counts().head(3).index.tolist()
    frame = frame[frame["x"].isin(x_levels) & frame["g"].isin(g_levels)]

    series: list[tuple[str, list[float], list[float]]] = []
    cells: list[dict] = []
    for group in g_levels:
        means: list[float] = []
        errors: list[float] = []
        for level in x_levels:
            arr = frame[(frame["x"] == level) & (frame["g"] == group)]["v"].to_numpy()
            if arr.size >= 2:
                mean = float(arr.mean())
                se = float(arr.std(ddof=1) / np.sqrt(arr.size))
                margin = float(stats.t.ppf(0.5 + p.confidence / 2, arr.size - 1) * se)
            else:
                mean = float("nan")
                margin = 0.0
            means.append(mean)
            errors.append(margin)
            cells.append(
                {
                    "x": str(level),
                    "group": str(group),
                    "n": int(arr.size),
                    "mean": round_sig(mean),
                    "ci_margin": round_sig(margin),
                }
            )
        series.append((str(group), means, errors))

    fig = grouped_bar_means(
        [str(level) for level in x_levels],
        series,
        title=L(ctx, f"{p.x_column} × {p.group_column} 的 {p.value_column} 均值", f"{p.value_column} by {p.x_column} × {p.group_column}"),
        x_title=p.x_column,
        y_title=p.value_column,
    )
    art_id = save_chart(
        ctx,
        fig,
        title_zh=f"{p.value_column}：{p.x_column} × {p.group_column}",
        title_en=f"{p.value_column}: {p.x_column} × {p.group_column}",
        caption_zh="分组柱状图展示两个维度的组合差异；误差线为均值的置信区间。",
        caption_en="Grouped bars show how two dimensions jointly affect the mean; error bars are confidence intervals.",
        stats_payload={"cells": cells[:12]},
    )

    valid = [c for c in cells if c["mean"] is not None]
    best = max(valid, key=lambda c: c["mean"], default=None)
    worst = min(valid, key=lambda c: c["mean"], default=None)
    return ToolResult(
        summary=(
            f"grouped means {p.value_column} by {p.x_column}/{p.group_column}; "
            f"highest {wire_label(ctx, best['x'])}-{wire_label(ctx, best['group'])}={best['mean']}"
            if best
            else "grouped means computed"
        ),
        wire={
            "value_column": p.value_column,
            "x_column": p.x_column,
            "group_column": p.group_column,
            "cells": cells[:18],
            "highest_cell": best,
            "lowest_cell": worst,
        },
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


# --------------------------------------------------------------------------- categorical bar
class CatParams(BaseModel):
    column: str
    top_n: int = Field(12, ge=3, le=30)


@tool(
    "plot_categorical",
    category="chart",
    title_zh="类别分布图",
    title_en="Category bar chart",
    description="Bar chart of the most frequent categories with counts and share.",
    params=CatParams,
    cost="low",
    column_fields=("column",),
    produces=("chart",),
)
def plot_categorical(ctx: ToolContext, p: CatParams) -> ToolResult:
    ensure_not_pii(ctx, p.column)
    df = ctx.pdf()
    require_column(df, p.column)
    counts = df[p.column].astype(str).value_counts().head(p.top_n)
    fig = bar_categorical(counts.index.tolist(), counts.tolist(), title=L(ctx, f"{p.column} 类别分布", f"Categories of {p.column}"))
    total = int(df[p.column].notna().sum())
    art_id = save_chart(
        ctx,
        fig,
        title_zh=f"{p.column} 类别分布",
        title_en=f"Category distribution: {p.column}",
        caption_zh=f"共 {total} 个非空值，显示前 {len(counts)} 类。",
        caption_en=f"{total} non-null values, top {len(counts)} categories shown.",
        stats_payload={"total": total},
    )
    shares = [
        {"value": str(k), "count": int(v), "pct": round_sig(v / max(total, 1) * 100)}
        for k, v in counts.items()
    ]
    return ToolResult(
        summary=(
            f"{p.column}: {len(shares)} categories, "
            f"top={wire_label(ctx, shares[0]['value'])} ({shares[0]['pct']}%)"
        ),
        wire={"column": p.column, "categories": shares, "total": total},
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


# --------------------------------------------------------------------------- decomposition
class DecomposeParams(BaseModel):
    time_column: str
    value_column: str
    period: int | None = Field(None, ge=2, le=365)
    model: Literal["additive", "multiplicative"] = "additive"


@tool(
    "plot_decomposition",
    category="chart",
    title_zh="时间序列分解",
    title_en="Time series decomposition",
    description="Classical decomposition into trend, seasonal and residual components.",
    params=DecomposeParams,
    cost="medium",
    column_fields=("time_column", "value_column"),
    produces=("chart",),
)
def plot_decomposition(ctx: ToolContext, p: DecomposeParams) -> ToolResult:
    ensure_not_pii(ctx, p.time_column, p.value_column)
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from statsmodels.tsa.seasonal import seasonal_decompose

    df = ctx.pdf()
    frame = pd.DataFrame(
        {"t": date_series(df, p.time_column), "v": numeric(df, p.value_column, allow_partial=True)}
    ).dropna()
    series = frame.groupby("t")["v"].mean().sort_index()
    if len(series) < 24:
        raise ValueError("时间点不足（<24）")

    period = p.period
    if period is None:
        freq = pd.infer_freq(series.index)
        period = 12 if freq and freq.upper().startswith(("M", "MS")) else 7

    if p.model == "multiplicative" and (series <= 0).any():
        raise ValueError("乘法分解要求所有值为正；请改用 additive")

    result = seasonal_decompose(series, model=p.model, period=period, extrapolate_trend="period")
    xs = [d.strftime("%Y-%m-%d") for d in series.index]
    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.05,
        subplot_titles=("观测值", "趋势", "季节项", "残差"),
    )
    panels = [(result.observed, "#5B8DEF"), (result.trend, "#7C6CF0"), (result.seasonal, "#3DBFA8"), (result.resid, "#F0A868")]
    for i, (values, color) in enumerate(panels, start=1):
        fig.add_trace(go.Scatter(x=xs, y=values.to_numpy(), mode="lines", line={"color": color, "width": 1.5}, name=""), row=i, col=1)
    fig.update_layout(**base_layout(title=L(ctx, f"{p.value_column} 序列分解", f"Decomposition: {p.value_column}"), height=680))
    fig.update_annotations(font={"size": 11.5, "color": "#8F95A3"})
    fig.update_xaxes(gridcolor="#EDEBE6")
    fig.update_yaxes(gridcolor="#EDEBE6")

    resid = result.resid.dropna()
    detrended = (result.observed - result.trend).dropna()
    seasonal_strength = max(0.0, 1 - float(resid.var() / detrended.var())) if detrended.var() > 0 else 0.0
    trend_strength = max(0.0, 1 - float(resid.var() / result.observed.dropna().var())) if result.observed.var() > 0 else 0.0

    art_id = save_chart(
        ctx,
        fig,
        title_zh=f"{p.value_column} 时间序列分解",
        title_en=f"Decomposition of {p.value_column}",
        caption_zh=f"周期={period}；季节强度 {seasonal_strength:.2f}，趋势强度 {trend_strength:.2f}。",
        caption_en=f"Period={period}; seasonal strength {seasonal_strength:.2f}, trend strength {trend_strength:.2f}.",
        stats_payload={"period": period, "seasonal_strength": round_sig(seasonal_strength)},
    )
    wire = {
        "time_column": p.time_column,
        "value_column": p.value_column,
        "period": period,
        "model": p.model,
        "n": int(len(series)),
        "seasonal_strength": round_sig(seasonal_strength),
        "trend_strength": round_sig(trend_strength),
        "interpretation": "seasonal_strength>0.3 说明季节性明显，建模时需要季节性项",
    }
    return ToolResult(
        summary=f"decompose {p.value_column}: period={period}, seasonal_strength={wire['seasonal_strength']}",
        wire=wire,
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


# --------------------------------------------------------------------------- violin
class ViolinParams(BaseModel):
    value_column: str
    group_column: str


@tool(
    "plot_violin",
    category="chart",
    title_zh="小提琴图",
    title_en="Violin plot",
    description="Violin plot with embedded box plot and mean line, comparing a numeric value across groups.",
    params=ViolinParams,
    cost="low",
    column_fields=("value_column", "group_column"),
    produces=("chart",),
)
def plot_violin(ctx: ToolContext, p: ViolinParams) -> ToolResult:
    ensure_not_pii(ctx, p.value_column, p.group_column)
    splits = group_splits(ctx.pdf(), p.value_column, p.group_column)
    fig = violin_plot(
        splits,
        title=L(ctx, f"{p.group_column} 各组的 {p.value_column} 分布", f"{p.value_column} by {p.group_column}"),
        y_title=p.value_column,
    )
    rows = []
    for label, arr in splits:
        q1, q3 = np.quantile(arr, [0.25, 0.75])
        rows.append(
            {
                "group": label,
                "n": int(arr.size),
                "median": round_sig(float(np.median(arr))),
                "iqr": round_sig(float(q3 - q1)),
                "min": round_sig(float(arr.min())),
                "max": round_sig(float(arr.max())),
            }
        )
    art_id = save_chart(
        ctx,
        fig,
        title_zh=f"{p.value_column} 小提琴图",
        title_en=f"Violin plot of {p.value_column}",
        caption_zh="小提琴展示完整分布形状，内部箱体为四分位距，白点为中位数。",
        caption_en="The violin shows the full distribution; the inner box is the IQR and the white dot the median.",
        stats_payload={"groups": rows},
    )
    return ToolResult(
        summary=(
            f"violin: {len(rows)} groups, widest spread "
            f"{wire_label(ctx, max(rows, key=lambda r: (r['max'] or 0) - (r['min'] or 0))['group'])}"
        ),
        wire={"value_column": p.value_column, "group_column": p.group_column, "groups": rows[:12]},
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


# --------------------------------------------------------------------------- ECDF
class EcdfParams(BaseModel):
    column: str
    group_by: str | None = None


@tool(
    "plot_ecdf",
    category="chart",
    title_zh="经验累积分布（ECDF）",
    title_en="ECDF",
    description="Empirical cumulative distribution function; useful for comparing full distributions and quantiles.",
    params=EcdfParams,
    cost="low",
    column_fields=("column", "group_by"),
    produces=("chart",),
)
def plot_ecdf(ctx: ToolContext, p: EcdfParams) -> ToolResult:
    ensure_not_pii(ctx, p.column, p.group_by)
    splits = _positions(ctx, p.column, p.group_by)
    fig = ecdf_plot(
        splits,
        title=L(ctx, f"{p.column} 经验累积分布", f"ECDF of {p.column}"),
        x_title=p.column,
    )
    quantiles = []
    for label, arr in splits[:6]:
        quantiles.append(
            {
                "group": label,
                "n": int(arr.size),
                "p25": round_sig(float(np.quantile(arr, 0.25))),
                "p50": round_sig(float(np.quantile(arr, 0.5))),
                "p90": round_sig(float(np.quantile(arr, 0.9))),
            }
        )
    art_id = save_chart(
        ctx,
        fig,
        title_zh=f"{p.column} ECDF",
        title_en=f"ECDF of {p.column}",
        caption_zh="曲线越陡表示该区间样本越集中；两条曲线的水平距离就是分位数差异。",
        caption_en="Steeper segments are denser; horizontal gaps between curves are quantile differences.",
        stats_payload={"quantiles": quantiles},
    )
    return ToolResult(
        summary=f"ECDF {p.column}: {len(splits)} groups",
        wire={"column": p.column, "groups": quantiles},
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


# --------------------------------------------------------------------------- hexbin
class HexParams(BaseModel):
    x: str
    y: str


@tool(
    "plot_hexbin",
    category="chart",
    title_zh="二维密度六边形图",
    title_en="Hexbin",
    description="Hexagonal binning for large scatter plots; reveals density and non-linear structure without overplotting.",
    params=HexParams,
    cost="low",
    column_fields=("x", "y"),
    produces=("chart",),
)
def plot_hexbin(ctx: ToolContext, p: HexParams) -> ToolResult:
    ensure_not_pii(ctx, p.x, p.y)
    xv = numeric(ctx.pdf(), p.x)
    yv = numeric(ctx.pdf(), p.y)
    frame = pd.DataFrame({"x": xv, "y": yv}).dropna()
    if len(frame) < 20:
        raise ValueError("有效样本不足（<20）")
    fig = hexbin_plot(
        frame["x"], frame["y"],
        title=L(ctx, f"{p.x} 与 {p.y} 的二维密度", f"Density of {p.x} vs {p.y}"),
        x_title=p.x,
        y_title=p.y,
    )
    r = float(frame["x"].corr(frame["y"])) if len(frame) > 2 else 0.0
    art_id = save_chart(
        ctx,
        fig,
        title_zh=f"{p.x} × {p.y} 六边形密度",
        title_en=f"{p.x} × {p.y} hexbin",
        caption_zh="颜色越深表示落入该六边形的样本越多，适合大数据量散点。",
        caption_en="Darker hexagons contain more points; useful for large scatter plots.",
        stats_payload={"pearson_r": round_sig(r)},
    )
    return ToolResult(
        summary=f"hexbin {p.x}~{p.y}: n={len(frame)}, r={round_sig(r)}",
        wire={"x": p.x, "y": p.y, "n": int(len(frame)), "pearson_r": round_sig(r)},
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


# --------------------------------------------------------------------------- pairplot
class PairParams(BaseModel):
    columns: list[str] | None = None
    color_by: str | None = None


@tool(
    "plot_pairplot",
    category="chart",
    title_zh="散点矩阵",
    title_en="Pair plot",
    description="Scatter matrix for up to 4 numeric columns with histograms on the diagonal; optional color grouping.",
    params=PairParams,
    cost="medium",
    column_fields=("columns", "color_by"),
    produces=("chart",),
)
def plot_pairplot(ctx: ToolContext, p: PairParams) -> ToolResult:
    ensure_not_pii(ctx, *(p.columns or []), p.color_by)
    df = ctx.pdf()
    blocked = pii_names(ctx)
    cols = p.columns or [c for c in numeric_columns(df) if c not in blocked]
    cols = [c for c in cols if c in df.columns and c not in blocked][:4]
    if len(cols) < 2:
        raise ValueError("至少需要 2 个数值列")
    frame = df[cols + ([p.color_by] if p.color_by else [])].copy()
    for col in cols:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna()
    if len(frame) > 3000:
        frame = frame.sample(3000, random_state=42)
    fig = pairplot(
        frame, cols,
        title=L(ctx, "数值变量散点矩阵", "Pair plot"),
        color_by=p.color_by,
    )
    art_id = save_chart(
        ctx,
        fig,
        title_zh="散点矩阵",
        title_en="Pair plot",
        caption_zh="对角线是单变量分布，其余是两两散点；可快速发现非线性与异常聚集。",
        caption_en="Diagonal: univariate distribution. Off-diagonal: pairwise scatter.",
        stats_payload={"columns": cols, "n": int(len(frame))},
    )
    return ToolResult(
        summary=f"pairplot: {len(cols)} columns, n={len(frame)}",
        wire={"columns": cols, "n": int(len(frame)), "color_by": p.color_by},
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


# --------------------------------------------------------------------------- mosaic
class MosaicParams(BaseModel):
    a: str
    b: str


@tool(
    "plot_mosaic",
    category="chart",
    title_zh="马赛克图",
    title_en="Mosaic plot",
    description="Mosaic plot for two categorical variables. Rectangular areas are proportional to cell counts; useful for contingency structure.",
    params=MosaicParams,
    cost="low",
    column_fields=("a", "b"),
    produces=("chart",),
)
def plot_mosaic(ctx: ToolContext, p: MosaicParams) -> ToolResult:
    ensure_not_pii(ctx, p.a, p.b)
    df = ctx.pdf()
    frame = pd.DataFrame({"a": df[p.a].astype(str), "b": df[p.b].astype(str)}).dropna()
    if frame.empty:
        raise ValueError("没有有效的分类数据")
    for col in ("a", "b"):
        counts = frame[col].value_counts()
        if len(counts) > 6:
            keep = counts.head(5).index
            frame[col] = frame[col].where(frame[col].isin(keep), "其他")
    fig = mosaic_plot(frame, "a", "b", title=L(ctx, f"{p.a} × {p.b} 马赛克图", f"Mosaic: {p.a} × {p.b}"))
    table = pd.crosstab(frame["a"], frame["b"])
    try:
        from scipy.stats import chi2_contingency

        chi2, pval, dof, _ = chi2_contingency(table.values, correction=False)
        pval = float(pval)
    except (ValueError, TypeError):
        chi2, pval, dof = 0.0, 1.0, 0
    art_id = save_chart(
        ctx,
        fig,
        title_zh=f"{p.a} × {p.b} 马赛克图",
        title_en=f"Mosaic: {p.a} × {p.b}",
        caption_zh="每个竖条的宽度代表该组的样本占比，内部高度代表另一变量的构成。",
        caption_en="Bar width is the group share; internal heights are the composition of the other variable.",
        stats_payload={"chi2": round_sig(float(chi2)), "p_value": round_sig(pval)},
    )
    return ToolResult(
        summary=f"mosaic {p.a} × {p.b}: chi2 p={round_sig(pval)}",
        wire={
            "a": p.a,
            "b": p.b,
            "chi2": round_sig(float(chi2)),
            "p_value": round_sig(pval),
            "dof": int(dof),
            "levels_a": int(table.shape[0]),
            "levels_b": int(table.shape[1]),
        },
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


# --------------------------------------------------------------------------- calendar
class CalendarParams(BaseModel):
    time_column: str
    value_column: str
    agg: Literal["sum", "mean", "count"] = "sum"


@tool(
    "plot_calendar",
    category="chart",
    title_zh="日历热力图",
    title_en="Calendar heatmap",
    description="Calendar heatmap of a daily metric; good for weekday effects, holidays and long-term rhythm.",
    params=CalendarParams,
    cost="low",
    column_fields=("time_column", "value_column"),
    produces=("chart",),
)
def plot_calendar(ctx: ToolContext, p: CalendarParams) -> ToolResult:
    ensure_not_pii(ctx, p.time_column, p.value_column)
    df = ctx.pdf()
    dates = date_series(df, p.time_column)
    values = numeric(df, p.value_column, allow_partial=True)
    frame = pd.DataFrame({"d": dates, "v": values}).dropna()
    if len(frame) < 20:
        raise ValueError("有效样本不足（<20）")
    fig = calendar_heatmap(
        frame["d"], frame["v"],
        title=L(ctx, f"{p.value_column} 日历热力图", f"Calendar heatmap: {p.value_column}"),
        agg=p.agg,
    )
    daily = frame.assign(d=frame["d"].dt.normalize()).groupby("d")["v"].agg(p.agg)
    peak_day = daily.idxmax()
    art_id = save_chart(
        ctx,
        fig,
        title_zh=f"{p.value_column} 日历热力图",
        title_en=f"Calendar heatmap of {p.value_column}",
        caption_zh="每一格是一天，颜色越深数值越高；可观察周内节律与季节性。",
        caption_en="Each cell is a day; darker means higher value.",
        stats_payload={"peak_day": str(peak_day), "days": int(len(daily))},
    )
    return ToolResult(
        summary=f"calendar {p.value_column}: {len(daily)} days, peak {peak_day.date()}",
        wire={
            "value_column": p.value_column,
            "days": int(len(daily)),
            "peak_day": str(peak_day.date()),
            "peak_value": round_sig(float(daily.max())),
            "mean": round_sig(float(daily.mean())),
        },
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


# --------------------------------------------------------------------------- binary model plots
class BinaryModelParams(BaseModel):
    target: str
    features: list[str] | None = None
    model: Literal["tree", "logit"] = "tree"
    max_depth: int = Field(4, ge=1, le=10)
    # R12-R4/A-02: optional explicit reference to a fitted train_tree state.
    # Without it the latest compatible tree state in this run is reused; a
    # caller that explicitly requests different settings gets an error rather
    # than a silently refitted, different model.
    model_id: str | None = None
    split: Literal["auto", "random", "time"] = "auto"
    class_weight: Literal["auto", "none", "balanced"] = "auto"
    min_samples_leaf: int | None = Field(None, ge=1, le=100)
    test_size: float | None = Field(None, ge=0.1, le=0.5)
    time_column: str | None = None
    positive_label: str | None = Field(None, description="正类标签（默认少数类；可用数据卡别名）")
    positive_class: str | None = Field(None, description="positive_label 的别名")


def _binary_fit(ctx: ToolContext, p: BinaryModelParams):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    from .model_tools import _design_matrix, _positive_param, resolve_explicit_positive, resolve_positive_label

    ensure_not_pii(ctx, p.target)
    if p.model == "tree":
        try:
            version = ctx.store.version(ctx.dataset_id)
        except Exception:
            version = ""
        state = (
            ctx.artifacts.get_model_state(p.model_id)
            if p.model_id
            else ctx.artifacts.latest_model_state(
                dataset_id=ctx.dataset_id,
                run_id=ctx.run_id,
                kind="tree_binary",
                target=p.target,
                dataset_version=version,
            )
        )
        if p.model_id and state is None:
            raise ValueError(
                f"未找到模型状态 model_id={p.model_id}；请先在同一运行/数据集/版本下调用 train_tree。"
            )
        if state is not None:
            if (
                state.get("kind") != "tree_binary"
                or state.get("dataset_id") != ctx.dataset_id
                or state.get("run_id") != ctx.run_id
                or state.get("target") != p.target
                or state.get("dataset_version") != version
            ):
                raise ValueError("模型状态与当前运行/数据集版本/目标不兼容；请重新 train_tree，不能使用旧模型。")
            explicit_fields = set(getattr(p, "model_fields_set", set()))
            mismatches: list[str] = []
            if "max_depth" in explicit_fields and int(p.max_depth) != int(state.get("max_depth")):
                mismatches.append("max_depth")
            if "features" in explicit_fields and list(p.features or []) != list(state.get("requested_features") or []):
                mismatches.append("features")
            if "min_samples_leaf" in explicit_fields and p.min_samples_leaf is not None and int(p.min_samples_leaf) != int(state.get("min_samples_leaf")):
                mismatches.append("min_samples_leaf")
            if "test_size" in explicit_fields and p.test_size is not None and abs(float(p.test_size) - float(state.get("test_size"))) > 1e-12:
                mismatches.append("test_size")
            if p.split != "auto" and p.split != state.get("split"):
                mismatches.append("split")
            if p.time_column is not None and p.time_column != state.get("time_column"):
                mismatches.append("time_column")
            if p.class_weight != "auto" and p.class_weight != state.get("class_weight"):
                mismatches.append("class_weight")
            requested_positive = _positive_param(p)
            if requested_positive:
                resolved_requested = resolve_explicit_positive(ctx, requested_positive, [state.get("positive_label")])
                if str(resolved_requested) != str(state.get("positive_label")):
                    mismatches.append("positive_label")
            if mismatches:
                raise ValueError(
                    "与已训练模型设置不一致（" + ", ".join(mismatches)
                    + "）；请传入 train_tree 返回的 model_id 并使用相同设置，或重新训练后再评估。"
                )
            estimator = state["estimator"]
            estimator._r12_meta = {
                "model_id": state.get("model_id"),
                "reused_trained_model": True,
                "n_train": state.get("n_train"),
                "n_test": state.get("n_test"),
                "split": state.get("split"),
                "time_column": state.get("time_column"),
                "class_weight": state.get("class_weight"),
                "max_depth": state.get("max_depth"),
                "min_samples_leaf": state.get("min_samples_leaf"),
                "test_size": state.get("test_size"),
                "positive_label": state.get("positive_label"),
            }
            return (
                state["X"], state["y_binary"], state["X_test"], state["y_test"],
                state["test_proba"], estimator, state["positive_label"], state["positive_definition"],
            )
    X, y_raw = _design_matrix(ctx.pdf(), p.target, p.features, exclude=pii_names(ctx))
    y = y_raw.astype(str)
    counts = y.value_counts()
    if len(counts) != 2:
        raise ValueError("该图需要二分类目标变量")
    positive, positive_definition = resolve_positive_label(
        y, resolve_explicit_positive(ctx, _positive_param(p), y.unique())
    )
    yb = (y == positive).astype(int)
    stratify = yb if int(yb.value_counts().min()) >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, yb, test_size=0.25, random_state=42, stratify=stratify
    )
    if p.model == "tree":
        estimator = DecisionTreeClassifier(
            max_depth=p.max_depth, min_samples_leaf=5, random_state=42
        )
    else:
        estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    estimator.fit(X_train, y_train)
    proba = estimator.predict_proba(X_test)[:, 1]
    # Direct one-step chart calls remain supported (the legacy public API);
    # this metadata makes explicit that no train_tree state was reused.
    estimator._r12_meta = {
        "model_id": None,
        "reused_trained_model": False,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "split": "random",
        "time_column": None,
        "class_weight": "none",
        "max_depth": p.max_depth if p.model == "tree" else None,
        "min_samples_leaf": 5 if p.model == "tree" else None,
        "test_size": 0.25,
        "positive_label": positive,
    }
    return X, yb, X_test, y_test, proba, estimator, positive, positive_definition


def _binary_wire_meta(estimator) -> dict:
    """R12-R4/A-02 provenance: which fitted state produced this evaluation."""
    meta = getattr(estimator, "_r12_meta", {}) or {}
    keys = (
        "model_id", "reused_trained_model", "n_train", "n_test", "split",
        "time_column", "class_weight", "max_depth", "min_samples_leaf",
        "test_size", "positive_label",
    )
    return {key: meta[key] for key in keys if key in meta}


@tool(
    "plot_roc",
    category="chart",
    title_zh="ROC 曲线",
    title_en="ROC curve",
    description="Train a tree/logistic classifier and plot the ROC curve with AUC.",
    params=BinaryModelParams,
    cost="medium",
    column_fields=("target", "features"),
    produces=("chart",),
)
def plot_roc(ctx: ToolContext, p: BinaryModelParams) -> ToolResult:
    from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve

    _, _, _, y_test, proba, estimator, positive, positive_definition = _binary_fit(ctx, p)
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = float(roc_auc_score(y_test, proba))
    acc = float(accuracy_score(y_test, (proba >= 0.5).astype(int)))
    fig = roc_curve_fig(fpr, tpr, auc, title=L(ctx, "ROC 曲线", "ROC curve"))
    art_id = save_chart(
        ctx,
        fig,
        title_zh="ROC 曲线",
        title_en="ROC curve",
        caption_zh="曲线越靠近左上角越好；AUC=0.5 相当于随机猜测。",
        caption_en="Closer to the top-left is better; AUC 0.5 is random.",
        stats_payload={"auc": round_sig(auc), "positive_class": positive},
    )
    return ToolResult(
        summary=f"ROC AUC={round_sig(auc)}, accuracy={round_sig(acc)}",
        wire={
            "target": p.target,
            "model": p.model,
            "auc": round_sig(auc),
            "accuracy": round_sig(acc),
            "positive_class": positive,
            "positive_definition": positive_definition,
            "positive_rate": round_sig(float(y_test.mean())),
            "n_test": int(len(y_test)),
            **_binary_wire_meta(estimator),
        },
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


@tool(
    "plot_pr",
    category="chart",
    title_zh="精确率-召回率曲线",
    title_en="Precision-recall curve",
    description="Train a binary classifier and plot the precision-recall curve with average precision.",
    params=BinaryModelParams,
    cost="medium",
    column_fields=("target", "features"),
    produces=("chart",),
)
def plot_pr(ctx: ToolContext, p: BinaryModelParams) -> ToolResult:
    from sklearn.metrics import average_precision_score, precision_recall_curve

    _, _, _, y_test, proba, estimator, positive, positive_definition = _binary_fit(ctx, p)
    precision, recall, _ = precision_recall_curve(y_test, proba)
    ap = float(average_precision_score(y_test, proba))
    fig = pr_curve_fig(recall[::-1], precision[::-1], ap, title=L(ctx, "精确率-召回率曲线", "Precision-recall curve"))
    art_id = save_chart(
        ctx,
        fig,
        title_zh="PR 曲线",
        title_en="Precision-recall curve",
        caption_zh="类别不平衡时比 ROC 更敏感；AP 越高越好。",
        caption_en="More informative than ROC under class imbalance; higher AP is better.",
        stats_payload={"average_precision": round_sig(ap)},
    )
    return ToolResult(
        summary=f"PR AP={round_sig(ap)}, positive={wire_label(ctx, positive)}",
        wire={
            "target": p.target,
            "model": p.model,
            "average_precision": round_sig(ap),
            "positive_class": positive,
            "positive_definition": positive_definition,
            "positive_rate": round_sig(float(y_test.mean())),
            "n_test": int(len(y_test)),
            **_binary_wire_meta(estimator),
        },
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


@tool(
    "plot_calibration",
    category="chart",
    title_zh="校准曲线",
    title_en="Calibration curve",
    description="Reliability diagram: compare predicted probabilities with observed frequencies, plus Brier score.",
    params=BinaryModelParams,
    cost="medium",
    column_fields=("target", "features"),
    produces=("chart",),
)
def plot_calibration(ctx: ToolContext, p: BinaryModelParams) -> ToolResult:
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import brier_score_loss

    _, _, _, y_test, proba, estimator, positive, positive_definition = _binary_fit(ctx, p)
    prob_true, prob_pred = calibration_curve(y_test, proba, n_bins=8, strategy="quantile")
    brier = float(brier_score_loss(y_test, proba))
    fig = calibration_fig(prob_true, prob_pred, title=L(ctx, "概率校准曲线", "Calibration curve"))
    art_id = save_chart(
        ctx,
        fig,
        title_zh="概率校准曲线",
        title_en="Calibration curve",
        caption_zh="点越贴近对角线，预测概率越可信；Brier 分数越低越好。",
        caption_en="Closer to the diagonal means better calibrated probabilities.",
        stats_payload={"brier": round_sig(brier)},
    )
    return ToolResult(
        summary=f"calibration Brier={round_sig(brier)}, positive={wire_label(ctx, positive)}",
        wire={
            "target": p.target,
            "model": p.model,
            "brier_score": round_sig(brier),
            "positive_class": positive,
            "positive_definition": positive_definition,
            "positive_rate": round_sig(float(y_test.mean())),
            "n_bins": int(len(prob_true)),
            **_binary_wire_meta(estimator),
        },
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


@tool(
    "plot_learning_curve",
    category="chart",
    title_zh="学习曲线",
    title_en="Learning curve",
    description="Plot train/validation score against training-set size to diagnose overfitting or data hunger.",
    params=BinaryModelParams,
    cost="high",
    column_fields=("target", "features"),
    produces=("chart",),
)
def plot_learning_curve(ctx: ToolContext, p: BinaryModelParams) -> ToolResult:
    from sklearn.model_selection import learning_curve

    X, yb, _, y_test, _, estimator, positive, positive_definition = _binary_fit(ctx, p)
    sizes, train_scores, test_scores = learning_curve(
        estimator,
        X,
        yb,
        cv=3,
        train_sizes=np.linspace(0.2, 1.0, 5),
        scoring="accuracy",
        shuffle=True,
        random_state=42,
    )
    fig = learning_curve_fig(
        sizes,
        train_scores.mean(axis=1),
        test_scores.mean(axis=1),
        train_scores.std(axis=1),
        test_scores.std(axis=1),
        title=L(ctx, "学习曲线", "Learning curve"),
        y_title="准确率",
    )
    gap = float(train_scores.mean(axis=1)[-1] - test_scores.mean(axis=1)[-1])
    art_id = save_chart(
        ctx,
        fig,
        title_zh="学习曲线",
        title_en="Learning curve",
        caption_zh="两条线收敛且都低 → 欠拟合；训练高、验证低 → 过拟合或样本不足。",
        caption_en="Converged and low: underfitting. Large gap: overfitting or too little data.",
        stats_payload={"final_gap": round_sig(gap)},
    )
    return ToolResult(
        summary=f"learning curve: final test acc={round_sig(float(test_scores.mean(axis=1)[-1]))}, gap={round_sig(gap)}",
        wire={
            "target": p.target,
            "model": p.model,
            "train_sizes": [int(s) for s in sizes],
            "final_train_accuracy": round_sig(float(train_scores.mean(axis=1)[-1])),
            "final_test_accuracy": round_sig(float(test_scores.mean(axis=1)[-1])),
            "gap": round_sig(gap),
            "positive_class": positive,
            "positive_definition": positive_definition,
            "positive_rate": round_sig(float(y_test.mean())),
        },
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


# --------------------------------------------------------------------------- cluster diagnostics
class ClusterDiagParams(BaseModel):
    features: list[str] | None = None
    k_max: int = Field(8, ge=2, le=12)


@tool(
    "plot_cluster_diagnostics",
    category="chart",
    title_zh="聚类诊断（肘部 + 轮廓）",
    title_en="Cluster diagnostics",
    description="Elbow curve and silhouette scores over k=2..k_max, used to choose the number of clusters.",
    params=ClusterDiagParams,
    cost="medium",
    column_fields=("features",),
    produces=("chart",),
)
def plot_cluster_diagnostics(ctx: ToolContext, p: ClusterDiagParams) -> ToolResult:
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    df = ctx.pdf()
    blocked = pii_names(ctx)
    cols = p.features or [c for c in numeric_columns(df) if c not in blocked]
    cols = [c for c in cols if c in df.columns and c not in blocked]
    if len(cols) < 2:
        raise ValueError("至少需要 2 个数值特征")
    numeric_df = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    if len(numeric_df) < 30:
        raise ValueError("有效样本不足（<30）")
    if len(numeric_df) > 20_000:
        numeric_df = numeric_df.sample(20_000, random_state=42)
    X = StandardScaler().fit_transform(numeric_df.to_numpy(dtype=float))

    ks, inertias, silhouettes = [], [], []
    for k in range(2, p.k_max + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = model.fit_predict(X)
        ks.append(k)
        inertias.append(float(model.inertia_))
        silhouettes.append(float(silhouette_score(X, labels)) if len(set(labels)) > 1 else 0.0)

    best_index = int(np.argmax(silhouettes))
    fig = cluster_diagnostics_fig(ks, inertias, silhouettes, title=L(ctx, "聚类数选择", "Choosing k"))
    art_id = save_chart(
        ctx,
        fig,
        title_zh="聚类诊断",
        title_en="Cluster diagnostics",
        caption_zh="肘部图找拐点，轮廓系数取最大；两者一致时 k 最可信。",
        caption_en="Look for the elbow and the highest silhouette; agreement is reassuring.",
        stats_payload={"best_k": ks[best_index], "best_silhouette": round_sig(silhouettes[best_index])},
    )
    return ToolResult(
        summary=f"cluster diagnostics: best k={ks[best_index]} (silhouette={round_sig(silhouettes[best_index])})",
        wire={
            "k_values": ks,
            "inertia": [round_sig(v) for v in inertias],
            "silhouette": [round_sig(v) for v in silhouettes],
            "best_k": ks[best_index],
            "best_silhouette": round_sig(silhouettes[best_index]),
        },
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


# --------------------------------------------------------------------------- influence
class InfluenceParams(BaseModel):
    target: str
    features: list[str] | None = None


@tool(
    "plot_influence",
    category="chart",
    title_zh="影响点诊断",
    title_en="Influence plot",
    description="Leverage vs Cook's distance for an OLS model; identifies observations that distort the fit.",
    params=InfluenceParams,
    cost="medium",
    column_fields=("target", "features"),
    produces=("chart",),
)
def plot_influence(ctx: ToolContext, p: InfluenceParams) -> ToolResult:
    import statsmodels.api as sm

    from .model_tools import _design_matrix, _numeric_target

    ensure_not_pii(ctx, p.target)
    X, y_raw = _design_matrix(ctx.pdf(), p.target, p.features, exclude=pii_names(ctx))
    y = _numeric_target(y_raw)
    mask = y.notna()
    Xc = sm.add_constant(X.loc[mask], has_constant="add")
    y = y.loc[mask].astype(float)
    if len(y) < 20:
        raise ValueError("有效样本不足（<20）")
    model = sm.OLS(y, Xc).fit()
    influence = model.get_influence()
    leverage = np.asarray(influence.hat_matrix_diag, dtype=float)
    cooks = np.asarray(influence.cooks_distance[0], dtype=float)
    fig = influence_fig(leverage, cooks, title=L(ctx, "影响点诊断", "Influence plot"))
    threshold = 4 / max(len(y), 1)
    above = int((cooks > threshold).sum())
    art_id = save_chart(
        ctx,
        fig,
        title_zh="影响点诊断",
        title_en="Influence plot",
        caption_zh="右上角的点既有高杠杆又有高 Cook 距离，最可能扭曲回归结果。",
        caption_en="Top-right points combine high leverage with high Cook's distance.",
        stats_payload={"above_threshold": above},
    )
    return ToolResult(
        summary=f"influence: {above} points above Cook's D threshold, max={round_sig(float(cooks.max()))}",
        wire={
            "target": p.target,
            "n": int(len(y)),
            "cooks_threshold": round_sig(threshold),
            "points_above_threshold": above,
            "max_cooks_distance": round_sig(float(cooks.max())),
            "max_leverage": round_sig(float(leverage.max())),
        },
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


# --------------------------------------------------------------------------- ridgeline
@tool(
    "plot_ridgeline",
    category="chart",
    title_zh="山脊图",
    title_en="Ridgeline plot",
    description="Overlapping density curves by group; excellent for comparing many distributions compactly.",
    params=ViolinParams,
    cost="low",
    column_fields=("value_column", "group_column"),
    produces=("chart",),
)
def plot_ridgeline(ctx: ToolContext, p: ViolinParams) -> ToolResult:
    ensure_not_pii(ctx, p.value_column, p.group_column)
    splits = group_splits(ctx.pdf(), p.value_column, p.group_column, max_groups=12)
    fig = ridgeline_plot(
        splits,
        title=L(ctx, f"{p.group_column} 各组的 {p.value_column} 分布", f"{p.value_column} by {p.group_column}"),
        x_title=p.value_column,
    )
    rows = [
        {"group": label, "n": int(arr.size), "median": round_sig(float(np.median(arr)))}
        for label, arr in splits
    ]
    art_id = save_chart(
        ctx,
        fig,
        title_zh=f"{p.value_column} 山脊图",
        title_en=f"Ridgeline of {p.value_column}",
        caption_zh="每条曲线是一个组的核密度；重叠区域越多，分布越接近。",
        caption_en="Each ridge is a group's KDE; more overlap means more similar distributions.",
        stats_payload={"groups": rows},
    )
    return ToolResult(
        summary=f"ridgeline: {len(rows)} groups",
        wire={"value_column": p.value_column, "group_column": p.group_column, "groups": rows[:12]},
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


# --------------------------------------------------------------------------- raincloud
@tool(
    "plot_raincloud",
    category="chart",
    title_zh="雨云图",
    title_en="Raincloud plot",
    description="Half violin + box + jittered points. A richer alternative to the box plot for group comparison.",
    params=ViolinParams,
    cost="low",
    column_fields=("value_column", "group_column"),
    produces=("chart",),
)
def plot_raincloud(ctx: ToolContext, p: ViolinParams) -> ToolResult:
    ensure_not_pii(ctx, p.value_column, p.group_column)
    splits = group_splits(ctx.pdf(), p.value_column, p.group_column, max_groups=8)
    fig = raincloud_plot(
        splits,
        title=L(ctx, f"{p.group_column} 各组的 {p.value_column}", f"{p.value_column} by {p.group_column}"),
        y_title=p.value_column,
    )
    rows = [
        {
            "group": label,
            "n": int(arr.size),
            "median": round_sig(float(np.median(arr))),
            "mean": round_sig(float(arr.mean())),
        }
        for label, arr in splits
    ]
    art_id = save_chart(
        ctx,
        fig,
        title_zh=f"{p.value_column} 雨云图",
        title_en=f"Raincloud of {p.value_column}",
        caption_zh="左侧为半小提琴（分布形状），中间箱体为四分位距，右侧散点为原始观测。",
        caption_en="Left: half violin; middle: box; right: raw observations.",
        stats_payload={"groups": rows},
    )
    return ToolResult(
        summary=f"raincloud: {len(rows)} groups, n={sum(r['n'] for r in rows)}",
        wire={"value_column": p.value_column, "group_column": p.group_column, "groups": rows},
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


# --------------------------------------------------------------------------- sankey
class SankeyParams(BaseModel):
    source: str
    target: str
    value_column: str | None = None
    agg: Literal["sum", "mean", "count"] = "sum"


@tool(
    "plot_sankey",
    category="chart",
    title_zh="桑基图",
    title_en="Sankey diagram",
    description="Flow diagram between two categorical dimensions, optionally weighted by a numeric column (e.g. sales).",
    params=SankeyParams,
    cost="low",
    column_fields=("source", "target", "value_column"),
    produces=("chart",),
)
def plot_sankey(ctx: ToolContext, p: SankeyParams) -> ToolResult:
    ensure_not_pii(ctx, p.source, p.target, p.value_column)
    df = ctx.pdf()
    columns = [p.source, p.target] + ([p.value_column] if p.value_column else [])
    frame = df[columns].copy()
    for col in (p.source, p.target):
        frame[col] = frame[col].astype(str)
    if p.value_column:
        frame[p.value_column] = pd.to_numeric(frame[p.value_column], errors="coerce")
        frame = frame.dropna()
        flows = frame.groupby([p.source, p.target], observed=True)[p.value_column].agg(p.agg).reset_index(name="value")
    else:
        frame = frame.dropna()
        flows = frame.groupby([p.source, p.target], observed=True).size().reset_index(name="value")
    flows = flows[flows["value"] > 0].sort_values("value", ascending=False).head(24)
    if flows.empty:
        raise ValueError("没有可绘制的流量")

    labels = list(dict.fromkeys(list(flows[p.source]) + list(flows[p.target])))[:24]
    index = {label: i for i, label in enumerate(labels)}
    flows = flows[flows[p.source].isin(index) & flows[p.target].isin(index)]
    fig = sankey_fig(
        labels,
        [index[s] for s in flows[p.source]],
        [index[t] for t in flows[p.target]],
        flows["value"].tolist(),
        title=L(ctx, f"{p.source} → {p.target} 流量", f"{p.source} → {p.target} flow"),
    )
    top = [
        {"source": str(row[p.source]), "target": str(row[p.target]), "value": round_sig(float(row["value"]))}
        for _, row in flows.head(8).iterrows()
    ]
    art_id = save_chart(
        ctx,
        fig,
        title_zh=f"{p.source} → {p.target} 桑基图",
        title_en=f"Sankey: {p.source} → {p.target}",
        caption_zh="流带宽度表示流量大小；适合看两个维度之间的构成与流向。",
        caption_en="Link width is flow volume; useful for composition between two dimensions.",
        stats_payload={"top_flows": top},
    )
    return ToolResult(
        summary=f"sankey {p.source}→{p.target}: {len(flows)} links, total={round_sig(float(flows['value'].sum()))}",
        wire={
            "source": p.source,
            "target": p.target,
            "metric": p.value_column or "count",
            "links": len(flows),
            "total": round_sig(float(flows["value"].sum())),
            "top_flows": top,
        },
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


# --------------------------------------------------------------------------- seasonal subseries
class SeasonalSubParams(BaseModel):
    time_column: str
    value_column: str
    agg: Literal["mean", "sum"] = "mean"


@tool(
    "plot_seasonal_subseries",
    category="chart",
    title_zh="季节子序列图",
    title_en="Seasonal subseries",
    description="Small multiples of each calendar month across years, used to inspect seasonality and changing seasonal patterns.",
    params=SeasonalSubParams,
    cost="low",
    column_fields=("time_column", "value_column"),
    produces=("chart",),
)
def plot_seasonal_subseries(ctx: ToolContext, p: SeasonalSubParams) -> ToolResult:
    ensure_not_pii(ctx, p.time_column, p.value_column)
    df = ctx.pdf()
    frame = pd.DataFrame(
        {"t": date_series(df, p.time_column), "v": numeric(df, p.value_column, allow_partial=True)}
    ).dropna()
    if frame.empty:
        raise ValueError("没有有效数据")
    series = frame.groupby("t")["v"].mean().sort_index()
    monthly = series.resample("MS").agg(p.agg).dropna()
    if len(monthly) < 24:
        raise ValueError("至少需要 24 个月的数据")
    fig = seasonal_subseries_plot(
        monthly, title=L(ctx, f"{p.value_column} 月度季节子序列", f"Seasonal subseries: {p.value_column}")
    )
    monthly_means = monthly.groupby(monthly.index.month).mean()
    overall = float(monthly.mean())
    amplitude = float(monthly_means.max() - monthly_means.min()) / abs(overall) if overall else None
    peak_month = int(monthly_means.idxmax())
    art_id = save_chart(
        ctx,
        fig,
        title_zh=f"{p.value_column} 季节子序列",
        title_en=f"Seasonal subseries of {p.value_column}",
        caption_zh="每个小图是一个月份，折线是不同年份；平行走势说明季节模式稳定。",
        caption_en="Each panel is a month; lines are years. Parallel lines indicate a stable seasonal pattern.",
        stats_payload={"peak_month": peak_month, "amplitude": round_sig(amplitude)},
    )
    return ToolResult(
        summary=f"seasonal subseries: {len(monthly)} months, peak month={peak_month}, amplitude={round_sig(amplitude)}",
        wire={
            "value_column": p.value_column,
            "months": int(len(monthly)),
            "peak_month": peak_month,
            "seasonal_amplitude": round_sig(amplitude),
            "monthly_means": [
                {"month": int(m), "mean": round_sig(float(v))} for m, v in monthly_means.items()
            ],
        },
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


# --------------------------------------------------------------------------- lag plot
class LagParams(BaseModel):
    column: str
    lag: int = Field(1, ge=1, le=60)


@tool(
    "plot_lag",
    category="chart",
    title_zh="滞后散点图",
    title_en="Lag plot",
    description="Scatter of x_t against x_(t-lag) with the lag autocorrelation; a quick check for serial dependence.",
    params=LagParams,
    cost="low",
    column_fields=("column",),
    produces=("chart",),
)
def plot_lag(ctx: ToolContext, p: LagParams) -> ToolResult:
    ensure_not_pii(ctx, p.column)
    arr = numeric(ctx.pdf(), p.column, allow_partial=True).dropna().to_numpy(dtype=float)
    if arr.size <= p.lag + 5:
        raise ValueError("观测数量不足以计算该滞后")
    x = arr[: -p.lag]
    y = arr[p.lag :]
    corr = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else 0.0
    fig = lag_plot_fig(
        x,
        y,
        lag=p.lag,
        correlation=corr,
        title=L(ctx, f"{p.column} 滞后 {p.lag} 期", f"{p.column} at lag {p.lag}"),
        x_title="x(t)",
        y_title=f"x(t+{p.lag})",
    )
    art_id = save_chart(
        ctx,
        fig,
        title_zh=f"{p.column} 滞后图（lag={p.lag}）",
        title_en=f"Lag plot of {p.column} (lag={p.lag})",
        caption_zh="点越贴近拟合线，序列在该滞后上的自相关越强。",
        caption_en="The closer the points to the fit line, the stronger the serial correlation.",
        stats_payload={"lag": p.lag, "autocorrelation": round_sig(corr)},
    )
    return ToolResult(
        summary=f"lag plot {p.column} lag={p.lag}: r={round_sig(corr)}",
        wire={"column": p.column, "lag": p.lag, "autocorrelation": round_sig(corr), "n": int(x.size)},
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )
