from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from ..charts.figures import gain_lift_fig, pdp_plot, permutation_importance_fig
from ..models import ToolResult
from ..profiling import round_sig
from .chart_tools import BinaryModelParams, _binary_fit, save_chart
from .helpers import ensure_not_pii, pii_names
from .registry import ToolContext, tool


def _task_and_model(ctx: ToolContext, target: str, features: list[str] | None, max_samples: int):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    from .model_tools import _design_matrix

    ensure_not_pii(ctx, target)
    X, y_raw = _design_matrix(ctx.pdf(), target, features, exclude=pii_names(ctx))
    if len(X) < 50:
        raise ValueError("有效样本不足（<50）")
    if len(X) > max_samples:
        keep = np.random.default_rng(42).choice(len(X), max_samples, replace=False)
        X = X.iloc[keep]
        y_raw = y_raw.iloc[keep]

    is_numeric = pd.api.types.is_numeric_dtype(y_raw)
    task = "regression" if is_numeric and int(y_raw.nunique()) > 2 else "classification"
    if task == "regression":
        y = pd.to_numeric(y_raw, errors="coerce")
        mask = y.notna()
        X, y = X.loc[mask], y.loc[mask].astype(float)
        model = RandomForestRegressor(
            n_estimators=100, max_depth=7, min_samples_leaf=3, n_jobs=-1, random_state=42
        )
    else:
        y = y_raw.astype(str)
        model = RandomForestClassifier(
            n_estimators=100, max_depth=7, min_samples_leaf=3, n_jobs=-1, random_state=42
        )
    model.fit(X, y)
    return X, y, model, task


class PdpParams(BaseModel):
    target: str
    feature: str
    features: list[str] | None = None
    max_samples: int = Field(4000, ge=100, le=20000)


@tool(
    "plot_pdp",
    category="chart",
    title_zh="部分依赖图（PDP / ICE）",
    title_en="Partial dependence (PDP/ICE)",
    description=(
        "Train a random forest and plot the partial dependence of one feature, "
        "with individual conditional expectation (ICE) lines in the background."
    ),
    params=PdpParams,
    cost="high",
    column_fields=("target", "feature", "features"),
    produces=("chart",),
)
def plot_pdp(ctx: ToolContext, p: PdpParams) -> ToolResult:
    from sklearn.inspection import partial_dependence

    X, y, model, task = _task_and_model(ctx, p.target, p.features, p.max_samples)
    if p.feature not in X.columns:
        raise ValueError("该特征在编码后不存在（分类变量会被 one-hot）；请选择数值特征")
    index = list(X.columns).index(p.feature)
    response = "predict_proba" if task == "classification" else "auto"
    try:
        result = partial_dependence(
            model,
            X.to_numpy(dtype=float),
            [index],
            kind="both",
            grid_resolution=30,
            response_method=response,
        )
    except TypeError:
        result = partial_dependence(
            model,
            X.to_numpy(dtype=float),
            [index],
            kind="both",
            grid_resolution=30,
            method=response,
        )

    grid = np.asarray(result["grid_values"][0], dtype=float)
    average = np.asarray(result["average"], dtype=float)
    individual = np.asarray(result["individual"], dtype=float)
    if task == "classification":
        if average.ndim == 2:
            average = average[:, -1]
        if individual.ndim == 3:
            individual = individual[:, :, -1]
    else:
        if average.ndim == 2:
            average = average[0] if average.shape[0] == 1 else average[:, -1]
        if individual.ndim == 3:
            individual = individual[0]

    fig = pdp_plot(
        grid,
        average,
        individual,
        title=(
            f"{p.feature} 的部分依赖"
            if ctx.locale != "en"
            else f"Partial dependence of {p.feature}"
        ),
        x_title=p.feature,
        y_title="预测值" if task == "regression" else "正例概率",
    )
    delta = float(average[-1] - average[0])
    art_id = save_chart(
        ctx,
        fig,
        title_zh=f"{p.feature} 部分依赖图",
        title_en=f"Partial dependence: {p.feature}",
        caption_zh="粗线是平均效应，细线是单个样本的 ICE；细线方向不一致说明存在异质效应。",
        caption_en="Thick line is the average effect; thin lines are ICE curves. Diverging ICE lines imply heterogeneous effects.",
        stats_payload={"feature": p.feature, "delta": round_sig(delta)},
    )
    return ToolResult(
        summary=(
            f"PDP {p.feature}: range {round_sig(float(average.min()))}→{round_sig(float(average.max()))}, "
            f"delta {round_sig(delta)} ({task})"
        ),
        wire={
            "target": p.target,
            "feature": p.feature,
            "task": task,
            "n": int(len(X)),
            "grid_min": round_sig(float(grid.min())),
            "grid_max": round_sig(float(grid.max())),
            "average_min": round_sig(float(average.min())),
            "average_max": round_sig(float(average.max())),
            "delta": round_sig(delta),
            "direction": "increasing" if delta > 0 else "decreasing",
        },
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


class PermParams(BaseModel):
    target: str
    features: list[str] | None = None
    n_repeats: int = Field(8, ge=3, le=30)
    max_samples: int = Field(4000, ge=100, le=20000)


@tool(
    "plot_permutation_importance",
    category="chart",
    title_zh="排列重要性",
    title_en="Permutation importance",
    description=(
        "Model-agnostic feature importance: shuffle each feature repeatedly and measure the drop in model "
        "performance. More trustworthy than impurity importance for high-cardinality features."
    ),
    params=PermParams,
    cost="high",
    column_fields=("target", "features"),
    produces=("chart",),
)
def plot_permutation_importance(ctx: ToolContext, p: PermParams) -> ToolResult:
    from sklearn.inspection import permutation_importance

    X, y, model, task = _task_and_model(ctx, p.target, p.features, p.max_samples)
    result = permutation_importance(
        model, X, y, n_repeats=p.n_repeats, random_state=42, n_jobs=-1
    )
    table = pd.DataFrame(
        {"feature": X.columns, "importance": result.importances_mean, "std": result.importances_std}
    ).sort_values("importance", ascending=False)
    top = table.head(12)
    fig = permutation_importance_fig(
        top["feature"].tolist(),
        top["importance"].tolist(),
        top["std"].tolist(),
        title="排列重要性" if ctx.locale != "en" else "Permutation importance",
    )
    art_id = save_chart(
        ctx,
        fig,
        title_zh="排列重要性",
        title_en="Permutation importance",
        caption_zh="误差线是多次打乱的标准差；接近 0 的特征基本可以移除。",
        caption_en="Error bars are the standard deviation across shuffles; features near zero can be dropped.",
        stats_payload={"top": top.head(6).to_dict("records")},
    )
    return ToolResult(
        summary=f"permutation importance: top={top.iloc[0]['feature']} ({round_sig(float(top.iloc[0]['importance']))})",
        wire={
            "target": p.target,
            "task": task,
            "n": int(len(X)),
            "n_repeats": p.n_repeats,
            "importances": [
                {
                    "feature": str(row["feature"]),
                    "importance": round_sig(float(row["importance"])),
                    "std": round_sig(float(row["std"])),
                }
                for _, row in top.iterrows()
            ],
        },
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )


class GainParams(BinaryModelParams):
    pass


@tool(
    "plot_gain_lift",
    category="chart",
    title_zh="增益与提升曲线",
    title_en="Gain & lift",
    description=(
        "Cumulative gain and lift curves for a binary classifier. Shows how much of the positive class "
        "is captured by targeting the top-scored fraction."
    ),
    params=GainParams,
    cost="medium",
    column_fields=("target", "features"),
    produces=("chart",),
)
def plot_gain_lift(ctx: ToolContext, p: GainParams) -> ToolResult:
    _, _, _, y_test, proba, _, positive, positive_definition = _binary_fit(ctx, p)
    order = np.argsort(proba)[::-1]
    y_sorted = np.asarray(y_test)[order]
    total_positives = int(y_sorted.sum())
    if total_positives == 0:
        raise ValueError("测试集中没有正例，无法绘制增益曲线")
    cumulative = np.cumsum(y_sorted) / total_positives
    fractions = np.arange(1, len(y_sorted) + 1) / len(y_sorted)
    lift = cumulative / fractions

    step = max(1, len(fractions) // 200)
    sample = slice(0, None, step)
    fig = gain_lift_fig(
        fractions[sample], cumulative[sample], lift[sample],
        title="累计增益与提升" if ctx.locale != "en" else "Cumulative gain & lift",
    )

    def at(fraction: float) -> float:
        index = min(len(fractions) - 1, max(0, int(fraction * len(fractions)) - 1))
        return float(cumulative[index])

    art_id = save_chart(
        ctx,
        fig,
        title_zh="增益与提升曲线",
        title_en="Gain & lift",
        caption_zh="横轴是按模型分数排序后的样本比例；前 20% 的增益越高，模型越适合精准营销。",
        caption_en="X axis is the top-scored fraction; higher gain at 20% means better targeting.",
        stats_payload={"gain_at_10": round_sig(at(0.1)), "gain_at_20": round_sig(at(0.2))},
    )
    return ToolResult(
        summary=(
            f"gain/lift: top10% captures {round_sig(at(0.1) * 100)}% of positives, "
            f"top20% captures {round_sig(at(0.2) * 100)}%"
        ),
        wire={
            "target": p.target,
            "model": p.model,
            "positive_class": positive,
            "positive_definition": positive_definition,
            "n_test": int(len(y_test)),
            "positive_rate": round_sig(float(np.mean(y_test))),
            "gain_at_10pct": round_sig(at(0.1)),
            "gain_at_20pct": round_sig(at(0.2)),
            "gain_at_50pct": round_sig(at(0.5)),
            "lift_at_10pct": round_sig(at(0.1) / 0.1),
        },
        ui={"chart_id": art_id},
        artifacts=[art_id],
    )
