from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

from .theme import GRID, INK, MUTED, PALETTE, apply, base_layout


def _clean(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(list(values), dtype=float)
    return arr[np.isfinite(arr)]


def _groups(groups: list[tuple[str, Sequence[float]]]) -> list[tuple[str, np.ndarray]]:
    out = [(str(label), _clean(vals)) for label, vals in groups]
    out = [(label, arr) for label, arr in out if arr.size > 0]
    if not out:
        raise ValueError("没有可用于绘图的数值（全部为空值）")
    return out


def histogram(
    groups: list[tuple[str, Sequence[float]]],
    *,
    title: str,
    x_title: str,
    bins: int = 30,
    kde: bool = True,
    height: int = 380,
) -> go.Figure:
    cleaned = _groups(groups)
    fig = go.Figure()
    for i, (label, arr) in enumerate(cleaned):
        color = PALETTE[i % len(PALETTE)]
        fig.add_trace(
            go.Histogram(
                x=arr,
                name=label,
                nbinsx=max(5, min(int(bins), 120)),
                marker={"color": color, "line": {"color": "rgba(255,255,255,0.55)", "width": 0.6}},
                opacity=0.55 if len(cleaned) > 1 else 0.78,
            )
        )
        if kde and arr.size > 8 and arr.std() > 0:
            kde_fn = stats.gaussian_kde(arr)
            xs = np.linspace(arr.min(), arr.max(), 200)
            density = kde_fn(xs) * arr.size * (arr.max() - arr.min()) / max(1, min(int(bins), 120))
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=density,
                    mode="lines",
                    name=f"{label} KDE" if len(cleaned) > 1 else None,
                    line={"color": color, "width": 2, "shape": "spline"},
                    showlegend=False,
                )
            )
    apply(
        fig,
        title=title,
        x_title=x_title,
        y_title="频数",
        height=height,
        showlegend=len(cleaned) > 1,
        barmode="overlay",
    )
    return fig


def qq_plot(
    groups: list[tuple[str, Sequence[float]]], *, title: str, height: int = 400
) -> go.Figure:
    cleaned = _groups(groups)
    fig = go.Figure()
    for i, (label, arr) in enumerate(cleaned):
        (osm, osr), (slope, intercept, r) = stats.probplot(arr, dist="norm")
        color = PALETTE[i % len(PALETTE)]
        fig.add_trace(
            go.Scatter(
                x=osm,
                y=osr,
                mode="markers",
                name=label,
                marker={"color": color, "size": 5.5, "opacity": 0.65},
            )
        )
        fig.add_trace(
            go.Scatter(
                x=osm,
                y=slope * osm + intercept,
                mode="lines",
                name=f"参考线 R²={r:.3f}",
                line={"color": color, "width": 1.4, "dash": "dot"},
                showlegend=len(cleaned) == 1,
            )
        )
    apply(
        fig,
        title=title,
        x_title="理论分位数",
        y_title="样本分位数",
        height=height,
        showlegend=True,
    )
    return fig


def pp_plot(groups: list[tuple[str, Sequence[float]]], *, title: str, height: int = 400) -> go.Figure:
    cleaned = _groups(groups)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="y = x",
            line={"color": MUTED, "width": 1.2, "dash": "dash"},
        )
    )
    for i, (label, arr) in enumerate(cleaned):
        if arr.size < 5 or arr.std() == 0:
            continue
        ordered = np.sort(arr)
        empirical = np.arange(1, ordered.size + 1) / ordered.size
        theoretical = stats.norm.cdf((ordered - ordered.mean()) / ordered.std())
        fig.add_trace(
            go.Scatter(
                x=theoretical,
                y=empirical,
                mode="markers",
                name=label,
                marker={"color": PALETTE[i % len(PALETTE)], "size": 5.5, "opacity": 0.65},
            )
        )
    apply(fig, title=title, x_title="理论累积概率", y_title="经验累积概率", height=height, showlegend=True)
    return fig


def mean_ci(
    groups: list[tuple[str, Sequence[float]]],
    *,
    title: str,
    y_title: str,
    kind: str = "bar",
    confidence: float = 0.95,
    height: int = 400,
) -> go.Figure:
    cleaned = _groups(groups)
    labels, means, errors = [], [], []
    for label, arr in cleaned:
        if arr.size < 2:
            continue
        labels.append(label)
        means.append(float(arr.mean()))
        se = float(arr.std(ddof=1) / np.sqrt(arr.size))
        errors.append(float(stats.t.ppf(0.5 + confidence / 2, arr.size - 1) * se))
    if not labels:
        raise ValueError("每组至少需要 2 个有效值才能计算置信区间")

    fig = go.Figure()
    if kind == "point":
        fig.add_trace(
            go.Scatter(
                x=labels,
                y=means,
                mode="markers",
                error_y={"type": "data", "array": errors, "visible": True, "color": MUTED, "thickness": 1.4},
                marker={"color": PALETTE[0], "size": 9, "line": {"color": "white", "width": 1.2}},
                hovertemplate="%{x}<br>均值 %{y:.4g}<extra></extra>",
            )
        )
    else:
        fig.add_trace(
            go.Bar(
                x=labels,
                y=means,
                marker={"color": PALETTE[0], "opacity": 0.82, "cornerradius": 8},
                error_y={"type": "data", "array": errors, "visible": True, "color": MUTED, "thickness": 1.4},
                hovertemplate="%{x}<br>均值 %{y:.4g}<extra></extra>",
            )
        )
    apply(fig, title=title, y_title=y_title, height=height)
    return fig


def box_plot(
    groups: list[tuple[str, Sequence[float]]], *, title: str, y_title: str, height: int = 400
) -> go.Figure:
    cleaned = _groups(groups)
    fig = go.Figure()
    for i, (label, arr) in enumerate(cleaned):
        fig.add_trace(
            go.Box(
                y=arr,
                name=label,
                marker={"color": PALETTE[i % len(PALETTE)], "size": 3.5, "opacity": 0.55},
                boxmean="sd",
                jitter=0.28,
                pointpos=0,
                fillcolor=_rgba(PALETTE[i % len(PALETTE)], 0.16),
                line={"width": 1.3},
                opacity=0.95,
            )
        )
    apply(fig, title=title, y_title=y_title, height=height, showlegend=False)
    return fig


def scatter(
    x: Sequence[float],
    y: Sequence[float],
    *,
    title: str,
    x_title: str,
    y_title: str,
    labels: Sequence[str] | None = None,
    trendline: bool = True,
    height: int = 400,
) -> go.Figure:
    xv = np.asarray(list(x), dtype=float)
    yv = np.asarray(list(y), dtype=float)
    mask = np.isfinite(xv) & np.isfinite(yv)
    xv, yv = xv[mask], yv[mask]
    if xv.size == 0:
        raise ValueError("没有有效的成对数值")
    fig = go.Figure()
    if labels is not None:
        lab = np.asarray(list(labels), dtype=object)[mask]
        for i, group in enumerate(pd.unique(lab)):
            sel = lab == group
            fig.add_trace(
                go.Scatter(
                    x=xv[sel],
                    y=yv[sel],
                    mode="markers",
                    name=str(group),
                    marker={"color": PALETTE[i % len(PALETTE)], "size": 5.5, "opacity": 0.58},
                )
            )
    else:
        fig.add_trace(
            go.Scatter(
                x=xv,
                y=yv,
                mode="markers",
                marker={"color": PALETTE[0], "size": 5.5, "opacity": 0.55},
                name="观测值",
            )
        )
    if trendline and xv.size >= 5 and xv.std() > 0:
        slope, intercept, r, p, _ = stats.linregress(xv, yv)
        xs = np.linspace(xv.min(), xv.max(), 100)
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=slope * xs + intercept,
                mode="lines",
                name=f"拟合 r={r:.3f}",
                line={"color": PALETTE[2], "width": 2, "shape": "spline"},
            )
        )
    apply(fig, title=title, x_title=x_title, y_title=y_title, height=height, showlegend=labels is not None or trendline)
    return fig


def corr_heatmap(matrix: pd.DataFrame, *, title: str, height: int = 460) -> go.Figure:
    labels = [str(c) for c in matrix.columns]
    values = np.round(matrix.to_numpy(dtype=float), 3)
    fig = go.Figure(
        go.Heatmap(
            z=values,
            x=labels,
            y=labels,
            zmin=-1,
            zmax=1,
            colorscale=[
                [0.0, "#B06A6A"],
                [0.25, "#D9A9A4"],
                [0.5, "#F7F4EE"],
                [0.75, "#9CC0B8"],
                [1.0, "#4F8A80"],
            ],
            text=values,
            texttemplate="%{text}",
            textfont={"size": 9.5},
            hovertemplate="%{y} × %{x}<br>r = %{z}<extra></extra>",
            colorbar={"thickness": 6, "len": 0.7, "outlinewidth": 0},
            xgap=2,
            ygap=2,
        )
    )
    apply(
        fig,
        title=title,
        height=height,
        xaxis={"tickangle": -35, "gridcolor": "rgba(0,0,0,0)"},
        yaxis={"autorange": "reversed", "gridcolor": "rgba(0,0,0,0)"},
    )
    return fig


def residual_panel(
    fitted: Sequence[float], residuals: Sequence[float], *, title: str
) -> go.Figure:
    fitted_arr = np.asarray(list(fitted), dtype=float)
    resid = np.asarray(list(residuals), dtype=float)
    mask = np.isfinite(fitted_arr) & np.isfinite(resid)
    fitted_arr, resid = fitted_arr[mask], resid[mask]
    if fitted_arr.size < 5:
        raise ValueError("残差诊断至少需要 5 个样本")

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=("残差 vs 拟合值", "残差 Q-Q 图", "尺度-位置图", "残差分布"),
        vertical_spacing=0.16,
        horizontal_spacing=0.1,
    )
    fig.add_trace(
        go.Scatter(
            x=fitted_arr,
            y=resid,
            mode="markers",
            marker={"color": PALETTE[0], "size": 4.5, "opacity": 0.5},
            name="残差",
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=0, line={"color": MUTED, "width": 1, "dash": "dot"}, row=1, col=1)

    (osm, osr), (slope, intercept, _) = stats.probplot(resid, dist="norm")
    fig.add_trace(
        go.Scatter(x=osm, y=osr, mode="markers", marker={"color": PALETTE[1], "size": 4.5, "opacity": 0.55}, name="Q-Q"),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=osm,
            y=slope * osm + intercept,
            mode="lines",
            line={"color": PALETTE[1], "width": 1.4, "dash": "dash"},
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    fig.add_trace(
        go.Scatter(
            x=fitted_arr,
            y=np.sqrt(np.abs(resid)),
            mode="markers",
            marker={"color": PALETTE[2], "size": 4.5, "opacity": 0.5},
            name="√|残差|",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Histogram(
            x=resid,
            marker={"color": PALETTE[3], "opacity": 0.65, "line": {"color": "white", "width": 0.5}},
            nbinsx=28,
            name="分布",
        ),
        row=2,
        col=2,
    )

    fig.update_layout(**base_layout(title=title, height=620))
    fig.update_annotations(font={"size": 11.5, "color": MUTED})
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def acf_pacf(
    series: Sequence[float], *, title: str, lags: int = 40, height: int = 520
) -> go.Figure:
    from statsmodels.tsa.stattools import acf, pacf

    arr = _clean(series)
    if arr.size < 10:
        raise ValueError("自相关分析至少需要 10 个观测")
    nlags = int(min(lags, max(4, arr.size // 2 - 1)))
    acf_vals = acf(arr, nlags=nlags, fft=True)
    pacf_vals = pacf(arr, nlags=nlags, method="ywm")
    ci = 1.96 / np.sqrt(arr.size)

    fig = make_subplots(rows=2, cols=1, subplot_titles=("自相关 ACF", "偏自相关 PACF"), vertical_spacing=0.16)
    for row, vals, color in ((1, acf_vals, PALETTE[0]), (2, pacf_vals, PALETTE[1])):
        fig.add_trace(
            go.Bar(
                x=list(range(len(vals))),
                y=vals,
                marker={"color": color, "opacity": 0.72, "cornerradius": 2},
                name="",
            ),
            row=row,
            col=1,
        )
        fig.add_hline(
            y=ci, line={"color": MUTED, "width": 1, "dash": "dot"}, row=row, col=1
        )
        fig.add_hline(
            y=-ci, line={"color": MUTED, "width": 1, "dash": "dot"}, row=row, col=1
        )
    fig.update_layout(**base_layout(title=title, height=height))
    fig.update_annotations(font={"size": 11.5, "color": MUTED})
    fig.update_xaxes(title_text="滞后期", gridcolor=GRID)
    fig.update_yaxes(gridcolor=GRID)
    return fig


def line_series(
    series: list[tuple[str, Sequence, Sequence[float]]],
    *,
    title: str,
    x_title: str = "",
    y_title: str = "",
    height: int = 420,
) -> go.Figure:
    fig = go.Figure()
    for i, (label, x, y) in enumerate(series):
        fig.add_trace(
            go.Scatter(
                x=list(x),
                y=list(y),
                mode="lines",
                name=str(label),
                line={"color": PALETTE[i % len(PALETTE)], "width": 2.1, "shape": "spline"},
            )
        )
    apply(fig, title=title, x_title=x_title, y_title=y_title, height=height, showlegend=len(series) > 1)
    return fig


def feature_importance(
    names: Sequence[str], values: Sequence[float], *, title: str, height: int = 400
) -> go.Figure:
    pairs = sorted(zip(names, values, strict=False), key=lambda p: abs(float(p[1])))
    fig = go.Figure(
        go.Bar(
            x=[float(v) for _, v in pairs],
            y=[str(n) for n, _ in pairs],
            orientation="h",
            marker={
                "color": [float(v) for _, v in pairs],
                "colorscale": [[0, "#E3EAF6"], [1, "#6F8FD3"]],
                "showscale": False,
                "cornerradius": 6,
            },
            hovertemplate="%{y}: %{x:.4g}<extra></extra>",
        )
    )
    apply(fig, title=title, x_title="重要性", height=height)
    return fig


def actual_vs_pred(
    y_true: Sequence[float], y_pred: Sequence[float], *, title: str, height: int = 420
) -> go.Figure:
    a = np.asarray(list(y_true), dtype=float)
    b = np.asarray(list(y_pred), dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if a.size == 0:
        raise ValueError("没有可比较的预测值")
    lo, hi = float(min(a.min(), b.min())), float(max(a.max(), b.max()))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=a,
            y=b,
            mode="markers",
            marker={"color": PALETTE[0], "size": 6, "opacity": 0.65},
            name="样本",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            line={"color": PALETTE[4], "width": 1.5, "dash": "dash"},
            name="理想线",
        )
    )
    apply(fig, title=title, x_title="真实值", y_title="预测值", height=height, showlegend=True)
    return fig


def confusion_matrix_fig(
    matrix: Sequence[Sequence[int]], labels: Sequence[str], *, title: str, height: int = 420
) -> go.Figure:
    arr = np.asarray(matrix, dtype=float)
    fig = go.Figure(
        go.Heatmap(
            z=arr,
            x=[str(x) for x in labels],
            y=[str(x) for x in labels],
            colorscale=[[0, "#F7F4EE"], [1, "#6F8FD3"]],
            text=arr.astype(int),
            texttemplate="%{text}",
            textfont={"size": 12},
            hovertemplate="真实 %{y} / 预测 %{x}: %{z}<extra></extra>",
            colorbar={"thickness": 6, "outlinewidth": 0},
            xgap=3,
            ygap=3,
        )
    )
    apply(
        fig,
        title=title,
        x_title="预测",
        y_title="真实",
        height=height,
        yaxis={"autorange": "reversed"},
    )
    return fig


def forecast_fig(
    history_x: Sequence,
    history_y: Sequence[float],
    future_x: Sequence,
    future_y: Sequence[float],
    *,
    lower: Sequence[float],
    upper: Sequence[float],
    title: str,
    x_title: str = "",
    y_title: str = "",
    height: int = 430,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(future_x) + list(reversed(list(future_x))),
            y=list(upper) + list(reversed(list(lower))),
            fill="toself",
            fillcolor="rgba(111,143,211,0.10)",
            line={"color": "rgba(0,0,0,0)"},
            hoverinfo="skip",
            name="95% 区间",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=list(history_x),
            y=list(history_y),
            mode="lines",
            name="历史",
            line={"color": PALETTE[0], "width": 1.8},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=list(future_x),
            y=list(future_y),
            mode="lines+markers",
            name="预测",
            line={"color": PALETTE[1], "width": 2, "dash": "dot"},
            marker={"size": 4.5},
        )
    )
    apply(fig, title=title, x_title=x_title, y_title=y_title, height=height, showlegend=True)
    return fig


def tree_figure(model, feature_names: Sequence[str], *, title: str, height: int = 460) -> go.Figure:
    tree = model.tree_
    positions: dict[int, tuple[float, float]] = {}
    counter = [0]

    def walk(node: int, depth: int) -> float:
        left, right = tree.children_left[node], tree.children_right[node]
        if left == -1 and right == -1:
            x = float(counter[0])
            counter[0] += 1
        else:
            x = (walk(left, depth + 1) + walk(right, depth + 1)) / 2
        positions[node] = (x, -float(depth))
        return x

    walk(0, 0)

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for node in range(tree.node_count):
        left, right = tree.children_left[node], tree.children_right[node]
        for child in (left, right):
            if child != -1:
                x0, y0 = positions[node]
                x1, y1 = positions[child]
                edge_x += [x0, x1, None]
                edge_y += [y0, y1, None]

    node_x, node_y, texts, colors = [], [], [], []
    for node, (x, y) in positions.items():
        node_x.append(x)
        node_y.append(y)
        if tree.children_left[node] == -1:
            counts = tree.value[node][0]
            if counts.ndim == 0:
                value = float(counts)
                label = f"n={int(tree.n_node_samples[node])}\n{value:.3g}"
            else:
                idx = int(np.argmax(counts))
                total = float(counts.sum())
                label = f"n={int(tree.n_node_samples[node])}\n{model.classes_[idx] if hasattr(model, 'classes_') else idx}"
                if total > 0:
                    label += f"\n{counts[idx] / total:.0%}"
            colors.append(PALETTE[2])
        else:
            feat = feature_names[tree.feature[node]]
            label = f"{feat}\n≤ {tree.threshold[node]:.4g}"
            colors.append(PALETTE[0])
        texts.append(label)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line={"color": "#DCD8CF", "width": 1.1},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            marker={"size": 32, "color": colors, "line": {"color": "white", "width": 1.2}},
            text=texts,
            textposition="bottom center",
            textfont={"size": 9, "color": MUTED},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    apply(fig, title=title, height=height)
    fig.update_xaxes(visible=False, showgrid=False)
    fig.update_yaxes(visible=False, showgrid=False)
    return fig


def bar_categorical(
    labels: Sequence[str], counts: Sequence[float], *, title: str, height: int = 380
) -> go.Figure:
    order = np.argsort(counts)[::-1]
    fig = go.Figure(
        go.Bar(
            x=[str(labels[i]) for i in order],
            y=[float(counts[i]) for i in order],
            marker={"color": PALETTE[0], "opacity": 0.78, "cornerradius": 6},
            hovertemplate="%{x}: %{y}<extra></extra>",
        )
    )
    apply(fig, title=title, height=height)
    fig.update_xaxes(tickangle=-30)
    return fig


def grouped_bar_means(
    categories: Sequence[str],
    series: list[tuple[str, Sequence[float], Sequence[float]]],
    *,
    title: str,
    x_title: str,
    y_title: str,
    height: int = 430,
) -> go.Figure:
    fig = go.Figure()
    for index, (label, means, errors) in enumerate(series):
        fig.add_trace(
            go.Bar(
                name=str(label),
                x=[str(c) for c in categories],
                y=list(means),
                error_y={"type": "data", "array": list(errors), "visible": True, "color": MUTED},
                marker={"color": PALETTE[index % len(PALETTE)], "opacity": 0.8, "cornerradius": 6},
                hovertemplate="%{x} · " + str(label) + "<br>%{y:.4g}<extra></extra>",
            )
        )
    apply(
        fig,
        title=title,
        x_title=x_title,
        y_title=y_title,
        height=height,
        barmode="group",
        showlegend=True,
    )
    return fig


def violin_plot(
    groups: list[tuple[str, Sequence[float]]], *, title: str, y_title: str, height: int = 430
) -> go.Figure:
    cleaned = _groups(groups)
    fig = go.Figure()
    for index, (label, arr) in enumerate(cleaned):
        color = PALETTE[index % len(PALETTE)]
        fig.add_trace(
            go.Violin(
                y=arr,
                name=label,
                box_visible=True,
                meanline_visible=True,
                points="outliers",
                line={"color": color, "width": 1.3},
                fillcolor=color,
                opacity=0.5,
                hovertemplate="%{y:.4g}<extra>" + str(label) + "</extra>",
            )
        )
    apply(fig, title=title, y_title=y_title, height=height, showlegend=False)
    return fig


def ecdf_plot(
    groups: list[tuple[str, Sequence[float]]], *, title: str, x_title: str, height: int = 400
) -> go.Figure:
    cleaned = _groups(groups)
    fig = go.Figure()
    for index, (label, arr) in enumerate(cleaned):
        ordered = np.sort(arr)
        cumulative = np.arange(1, ordered.size + 1) / ordered.size
        fig.add_trace(
            go.Scatter(
                x=ordered,
                y=cumulative,
                mode="lines",
                name=label,
                line={"color": PALETTE[index % len(PALETTE)], "width": 2, "shape": "hv"},
                hovertemplate="x=%{x:.4g}<br>F(x)=%{y:.1%}<extra>" + str(label) + "</extra>",
            )
        )
    apply(
        fig,
        title=title,
        x_title=x_title,
        y_title="累积概率",
        height=height,
        showlegend=len(cleaned) > 1,
    )
    return fig


def hexbin_plot(
    x: Sequence[float],
    y: Sequence[float],
    *,
    title: str,
    x_title: str,
    y_title: str,
    height: int = 430,
) -> go.Figure:
    xv = np.asarray(list(x), dtype=float)
    yv = np.asarray(list(y), dtype=float)
    mask = np.isfinite(xv) & np.isfinite(yv)
    xv, yv = xv[mask], yv[mask]
    if xv.size == 0:
        raise ValueError("没有有效的成对数值")
    fig = go.Figure(
        go.Histogram2d(
            x=xv,
            y=yv,
            nbinsx=32,
            nbinsy=32,
            colorscale=[
                [0.0, "#F4F1EA"],
                [0.35, "#CBD9EE"],
                [0.7, "#7E9FD2"],
                [1.0, "#4F6FA8"],
            ],
            showscale=False,
            hovertemplate="x=%{x}<br>y=%{y}<br>count=%{z}<extra></extra>",
        )
    )
    apply(fig, title=title, x_title=x_title, y_title=y_title, height=height)
    return fig


def pairplot(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    title: str,
    color_by: str | None = None,
    height: int | None = None,
) -> go.Figure:
    cols = [str(c) for c in columns][:4]
    if len(cols) < 2:
        raise ValueError("散点矩阵至少需要 2 个数值列")
    k = len(cols)
    fig = make_subplots(
        rows=k,
        cols=k,
        shared_xaxes=False,
        shared_yaxes=False,
        vertical_spacing=0.055,
        horizontal_spacing=0.055,
    )
    groups: list[tuple[str, pd.DataFrame]] = [("", frame)]
    if color_by and color_by in frame.columns:
        groups = [(str(label), sub) for label, sub in frame.groupby(color_by, observed=True)][:4]

    for i, y_col in enumerate(cols):
        for j, x_col in enumerate(cols):
            for index, (label, sub) in enumerate(groups):
                color = PALETTE[index % len(PALETTE)]
                if i == j:
                    fig.add_trace(
                        go.Histogram(
                            x=sub[x_col],
                            name=label or None,
                            nbinsx=20,
                            marker={"color": color, "opacity": 0.55},
                            showlegend=False,
                        ),
                        row=i + 1,
                        col=j + 1,
                    )
                else:
                    fig.add_trace(
                        go.Scattergl(
                            x=sub[x_col],
                            y=sub[y_col],
                            mode="markers",
                            name=label or None,
                            marker={"size": 3.5, "color": color, "opacity": 0.45},
                            showlegend=False,
                        ),
                        row=i + 1,
                        col=j + 1,
                    )
            if i == k - 1:
                fig.update_xaxes(title_text=x_col, row=i + 1, col=j + 1, title_font={"size": 10})
            if j == 0:
                fig.update_yaxes(title_text=y_col, row=i + 1, col=j + 1, title_font={"size": 10})

    apply(fig, title=title, height=height or 205 * k + 110)
    fig.update_xaxes(gridcolor=GRID, zeroline=False, tickfont={"size": 9})
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont={"size": 9})
    return fig


def mosaic_plot(
    frame: pd.DataFrame, a: str, b: str, *, title: str, height: int = 430
) -> go.Figure:
    table = pd.crosstab(frame[a].astype(str), frame[b].astype(str))
    if table.shape[0] < 2 or table.shape[1] < 2:
        raise ValueError("列联表维度不足，无法绘制马赛克图")
    table = table.loc[table.sum(axis=1) > 0, table.sum(axis=0) > 0]
    column_totals = table.sum(axis=0)
    table = table[column_totals.sort_values(ascending=False).index]
    row_totals = table.sum(axis=1)
    a_sizes = (row_totals / row_totals.sum()).to_dict()
    total = float(table.values.sum())
    x_cursor = 0.0
    fig = go.Figure()
    b_levels = list(table.columns)
    for i, (a_level, row) in enumerate(table.iterrows()):
        width = a_sizes[a_level]
        y0 = 0.0
        row_total = float(row.sum())
        for j, b_level in enumerate(b_levels):
            value = float(row[b_level])
            if value <= 0:
                continue
            frac = value / row_total
            fig.add_trace(
                go.Bar(
                    x=[x_cursor + width / 2],
                    y=[frac],
                    width=[width * 0.96],
                    base=[y0],
                    orientation="v",
                    name=str(b_level),
                    legendgroup=str(b_level),
                    showlegend=i == 0,
                    marker={"color": PALETTE[j % len(PALETTE)], "opacity": 0.78, "line": {"color": "white", "width": 0.8}},
                    text=[f"{value / total:.1%}" if frac > 0.08 else ""],
                    textposition="inside",
                    insidetextfont={"size": 10, "color": "white"},
                    hovertemplate=f"{a}={a_level}<br>{b}={b_level}<br>占比 %{{y:.1%}}<extra></extra>",
                )
            )
            y0 += frac
        x_cursor += width
    fig.update_layout(
        **base_layout(title=title, x_title=a, y_title=f"组内占比 · {b}", height=height, barmode="overlay", showlegend=True)
    )
    fig.update_xaxes(tickvals=[], showgrid=False, zeroline=False)
    fig.update_yaxes(tickformat=".0%", gridcolor=GRID)
    return fig


def calendar_heatmap(
    dates: Sequence,
    values: Sequence[float],
    *,
    title: str,
    agg: str = "sum",
    height: int = 300,
) -> go.Figure:
    frame = pd.DataFrame({"date": pd.to_datetime(list(dates), errors="coerce"), "v": list(values)}).dropna()
    if frame.empty:
        raise ValueError("没有有效的日期数值对")
    frame["date"] = frame["date"].dt.normalize()
    daily = frame.groupby("date")["v"].agg(agg)
    index = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(index).fillna(0.0)
    weeks = ((index - index[0]).days // 7).to_numpy()
    z = np.full((7, int(weeks.max()) + 1), np.nan)
    hover = np.full((7, int(weeks.max()) + 1), "", dtype=object)
    for day, week in zip(index, weeks, strict=False):
        weekday = day.weekday()
        z[weekday, week] = float(daily.loc[day])
        hover[weekday, week] = day.strftime("%Y-%m-%d")
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=[f"W{w + 1}" for w in range(z.shape[1])],
            y=["周一", "周二", "周三", "周四", "周五", "周六", "周日"],
            customdata=hover,
            colorscale=[[0.0, "#F6F3EC"], [0.4, "#CBD9EE"], [0.75, "#7E9FD2"], [1.0, "#4F6FA8"]],
            showscale=False,
            xgap=2,
            ygap=2,
            hovertemplate="%{customdata}<br>值 %{z:.4g}<extra></extra>",
        )
    )
    apply(fig, title=title, height=height)
    fig.update_xaxes(showticklabels=False, showgrid=False)
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return fig


def roc_curve_fig(
    fpr: Sequence[float], tpr: Sequence[float], auc: float, *, title: str, height: int = 420
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(fpr),
            y=list(tpr),
            mode="lines",
            name=f"AUC = {auc:.3f}",
            line={"color": PALETTE[0], "width": 2.4},
            fill="tozeroy",
            fillcolor="rgba(111,143,211,0.10)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line={"color": MUTED, "width": 1.2, "dash": "dash"},
            name="随机基线",
        )
    )
    apply(fig, title=title, x_title="假阳性率 FPR", y_title="真阳性率 TPR", height=height, showlegend=True)
    return fig


def pr_curve_fig(
    recall: Sequence[float], precision: Sequence[float], ap: float, *, title: str, height: int = 420
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(recall),
            y=list(precision),
            mode="lines",
            name=f"AP = {ap:.3f}",
            line={"color": PALETTE[2], "width": 2.4},
            fill="tozeroy",
            fillcolor="rgba(61,191,168,0.12)",
        )
    )
    apply(fig, title=title, x_title="召回率 Recall", y_title="精确率 Precision", height=height, showlegend=True)
    return fig


def calibration_fig(
    prob_true: Sequence[float], prob_pred: Sequence[float], *, title: str, height: int = 400
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line={"color": MUTED, "width": 1.2, "dash": "dash"},
            name="完美校准",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=list(prob_pred),
            y=list(prob_true),
            mode="lines+markers",
            name="模型",
            line={"color": PALETTE[3], "width": 2},
            marker={"size": 7},
        )
    )
    apply(fig, title=title, x_title="预测概率", y_title="实际正例比例", height=height, showlegend=True)
    return fig


def learning_curve_fig(
    sizes: Sequence[float],
    train_mean: Sequence[float],
    test_mean: Sequence[float],
    train_std: Sequence[float] | None = None,
    test_std: Sequence[float] | None = None,
    *,
    title: str,
    y_title: str = "得分",
    height: int = 400,
) -> go.Figure:
    fig = go.Figure()
    for label, mean, std, color in (
        ("训练集", train_mean, train_std, PALETTE[0]),
        ("验证集", test_mean, test_std, PALETTE[4]),
    ):
        fig.add_trace(
            go.Scatter(
                x=list(sizes),
                y=list(mean),
                mode="lines+markers",
                name=label,
                line={"color": color, "width": 2},
                marker={"size": 6},
            )
        )
        if std is not None:
            fig.add_trace(
                go.Scatter(
                    x=list(sizes) + list(reversed(list(sizes))),
                    y=[m + s for m, s in zip(mean, std, strict=False)]
                    + list(reversed([m - s for m, s in zip(mean, std, strict=False)])),
                    fill="toself",
                    fillcolor=color,
                    opacity=0.1,
                    line={"color": "rgba(0,0,0,0)"},
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
    apply(fig, title=title, x_title="训练样本量", y_title=y_title, height=height, showlegend=True)
    return fig


def cluster_diagnostics_fig(
    ks: Sequence[int],
    inertias: Sequence[float],
    silhouettes: Sequence[float],
    *,
    title: str,
    height: int = 380,
) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, subplot_titles=("肘部法则", "轮廓系数"))
    fig.add_trace(
        go.Scatter(
            x=list(ks),
            y=list(inertias),
            mode="lines+markers",
            line={"color": PALETTE[0], "width": 2},
            marker={"size": 6},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=list(ks),
            y=list(silhouettes),
            mode="lines+markers",
            line={"color": PALETTE[2], "width": 2},
            marker={"size": 6},
        ),
        row=1,
        col=2,
    )
    fig.update_layout(**base_layout(title=title, height=height))
    fig.update_annotations(font={"size": 11.5, "color": MUTED})
    fig.update_xaxes(title_text="k", gridcolor=GRID)
    fig.update_yaxes(gridcolor=GRID)
    return fig


def scree_fig(
    explained: Sequence[float], cumulative: Sequence[float], *, title: str, height: int = 380
) -> go.Figure:
    components = [f"PC{i + 1}" for i in range(len(explained))]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(x=components, y=list(explained), name="解释方差", marker={"color": PALETTE[0], "opacity": 0.78, "cornerradius": 5}),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=components,
            y=list(cumulative),
            mode="lines+markers",
            name="累计解释",
            line={"color": PALETTE[4], "width": 2},
        ),
        secondary_y=True,
    )
    fig.update_layout(**base_layout(title=title, height=height, showlegend=True))
    fig.update_yaxes(title_text="单个主成分", tickformat=".0%", gridcolor=GRID, secondary_y=False)
    fig.update_yaxes(title_text="累计", tickformat=".0%", range=[0, 1.02], secondary_y=True, showgrid=False)
    return fig


def biplot(
    coords: np.ndarray,
    loadings: np.ndarray,
    feature_names: Sequence[str],
    *,
    title: str,
    labels: Sequence | None = None,
    height: int = 430,
) -> go.Figure:
    fig = go.Figure()
    if labels is not None:
        labels_arr = np.asarray(list(labels))
        for index, label in enumerate(pd.unique(labels_arr)):
            mask = labels_arr == label
            fig.add_trace(
                go.Scatter(
                    x=coords[mask, 0],
                    y=coords[mask, 1],
                    mode="markers",
                    name=str(label),
                    marker={"size": 5, "opacity": 0.6, "color": PALETTE[index % len(PALETTE)]},
                )
            )
    else:
        fig.add_trace(
            go.Scatter(
                x=coords[:, 0],
                y=coords[:, 1],
                mode="markers",
                name="样本",
                marker={"size": 5, "opacity": 0.55, "color": PALETTE[0]},
            )
        )
    scale = 0.9 * float(np.abs(coords).max()) if coords.size else 1.0
    for index, name in enumerate(feature_names):
        x_end = float(loadings[index, 0]) * scale
        y_end = float(loadings[index, 1]) * scale
        fig.add_trace(
            go.Scatter(
                x=[0, x_end],
                y=[0, y_end],
                mode="lines+text",
                text=["", str(name)],
                textposition="top center",
                textfont={"size": 9.5, "color": INK},
                line={"color": PALETTE[3], "width": 1.2},
                showlegend=False,
                hoverinfo="skip",
            )
        )
    apply(fig, title=title, x_title="PC1", y_title="PC2", height=height, showlegend=labels is not None)
    return fig


def influence_fig(
    leverage: Sequence[float], cooks: Sequence[float], *, title: str, height: int = 400
) -> go.Figure:
    lev = np.asarray(list(leverage), dtype=float)
    cd = np.asarray(list(cooks), dtype=float)
    fig = go.Figure(
        go.Scatter(
            x=lev,
            y=cd,
            mode="markers",
            marker={"size": 6, "opacity": 0.65, "color": PALETTE[3]},
            hovertemplate="杠杆 %{x:.4g}<br>Cook's D %{y:.4g}<extra></extra>",
        )
    )
    if lev.size:
        fig.add_vline(x=float(np.mean(lev)) * 2, line={"color": MUTED, "width": 1, "dash": "dash"})
    if cd.size:
        fig.add_hline(y=4 / max(cd.size, 1), line={"color": MUTED, "width": 1, "dash": "dash"})
    apply(fig, title=title, x_title="杠杆值", y_title="Cook's D", height=height)
    return fig


def _rgba(hex_color: str, alpha: float) -> str:
    value = hex_color.lstrip("#")
    r, g, b = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def ridgeline_plot(
    groups: list[tuple[str, Sequence[float]]], *, title: str, x_title: str, height: int | None = None
) -> go.Figure:
    cleaned = _groups(groups)[:12]
    if len(cleaned) < 2:
        raise ValueError("山脊图至少需要 2 个分组")
    all_values = np.concatenate([arr for _, arr in cleaned])
    lo, hi = np.quantile(all_values, [0.01, 0.99])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(np.min(all_values)), float(np.max(all_values)) + 1.0
    grid = np.linspace(lo, hi, 220)
    fig = go.Figure()
    ordered = list(reversed(cleaned))
    for index, (label, arr) in enumerate(ordered):
        color = PALETTE[index % len(PALETTE)]
        if arr.size > 8 and arr.std() > 0:
            density = stats.gaussian_kde(arr)(grid)
            density = density / density.max() * 0.92 if density.max() > 0 else density
        else:
            density = np.zeros_like(grid)
        offset = float(index)
        fig.add_trace(
            go.Scatter(
                x=grid,
                y=np.full_like(grid, offset),
                mode="lines",
                line={"color": "rgba(0,0,0,0)"},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=grid,
                y=density + offset,
                mode="lines",
                fill="tonexty",
                fillcolor=_rgba(color, 0.45),
                line={"color": color, "width": 1.6},
                name=str(label),
                hovertemplate="%{x:.4g}<extra>" + str(label) + "</extra>",
            )
        )
    fig.update_layout(**base_layout(title=title, x_title=x_title, height=height or 120 + 55 * len(cleaned)))
    fig.update_yaxes(
        tickvals=list(range(len(cleaned))),
        ticktext=[str(label) for label, _ in cleaned],
        gridcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(gridcolor=GRID)
    return fig


def raincloud_plot(
    groups: list[tuple[str, Sequence[float]]], *, title: str, y_title: str, height: int = 430
) -> go.Figure:
    cleaned = _groups(groups)
    fig = go.Figure()
    for index, (label, arr) in enumerate(cleaned):
        color = PALETTE[index % len(PALETTE)]
        fig.add_trace(
            go.Violin(
                y=arr,
                name=str(label),
                side="negative",
                points="all",
                jitter=0.32,
                pointpos=1.15,
                box_visible=True,
                meanline_visible=True,
                fillcolor=_rgba(color, 0.28),
                line={"color": color, "width": 1.3},
                marker={"size": 3, "color": color, "opacity": 0.45},
                opacity=1,
                hovertemplate="%{y:.4g}<extra>" + str(label) + "</extra>",
            )
        )
    apply(fig, title=title, y_title=y_title, height=height, showlegend=False)
    fig.update_xaxes(showgrid=False)
    return fig


def sankey_fig(
    labels: Sequence[str],
    sources: Sequence[int],
    targets: Sequence[int],
    values: Sequence[float],
    *,
    title: str,
    height: int = 480,
) -> go.Figure:
    node_colors = [PALETTE[i % len(PALETTE)] for i in range(len(labels))]
    link_colors = [_rgba(PALETTE[s % len(PALETTE)], 0.35) for s in sources]
    fig = go.Figure(
        go.Sankey(
            arrangement="snap",
            node={
                "label": [str(label) for label in labels],
                "pad": 16,
                "thickness": 14,
                "color": node_colors,
                "line": {"color": "white", "width": 1},
            },
            link={
                "source": list(sources),
                "target": list(targets),
                "value": [float(v) for v in values],
                "color": link_colors,
            },
        )
    )
    fig.update_layout(
        **base_layout(title=title, height=height, margin={"l": 12, "r": 12, "t": 46, "b": 12})
    )
    return fig


def pdp_plot(
    grid: Sequence[float],
    average: Sequence[float],
    individual: np.ndarray | None,
    *,
    title: str,
    x_title: str,
    y_title: str,
    height: int = 400,
) -> go.Figure:
    fig = go.Figure()
    if individual is not None and individual.size:
        lines = individual[: min(80, individual.shape[0])]
        for line in lines:
            fig.add_trace(
                go.Scatter(
                    x=list(grid),
                    y=list(line),
                    mode="lines",
                    line={"color": "#CFD8E6", "width": 0.7},
                    opacity=0.3,
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
    fig.add_trace(
        go.Scatter(
            x=list(grid),
            y=list(average),
            mode="lines",
            name="平均效应",
            line={"color": PALETTE[0], "width": 2.6},
        )
    )
    apply(fig, title=title, x_title=x_title, y_title=y_title, height=height, showlegend=False)
    return fig


def permutation_importance_fig(
    names: Sequence[str],
    means: Sequence[float],
    stds: Sequence[float],
    *,
    title: str,
    height: int = 400,
) -> go.Figure:
    order = np.argsort(means)
    fig = go.Figure(
        go.Bar(
            x=[float(means[i]) for i in order],
            y=[str(names[i]) for i in order],
            orientation="h",
            error_x={"type": "data", "array": [float(stds[i]) for i in order], "color": MUTED},
            marker={"color": [float(means[i]) for i in order], "colorscale": [[0, "#E3EAF6"], [1, "#6F8FD3"]], "showscale": False, "cornerradius": 5},
            hovertemplate="%{y}: %{x:.4g}<extra></extra>",
        )
    )
    apply(fig, title=title, x_title="打乱该特征后模型性能下降", height=height)
    return fig


def seasonal_subseries_plot(
    monthly: pd.Series, *, title: str, height: int = 620
) -> go.Figure:
    months = monthly.index.month
    years = monthly.index.year
    periods = sorted(set(int(m) for m in months))
    cols = 4
    rows = int(np.ceil(len(periods) / cols))
    fig = make_subplots(
        rows=rows,
        cols=cols,
        shared_yaxes=True,
        vertical_spacing=0.08,
        horizontal_spacing=0.05,
        subplot_titles=[f"{m:02d}" for m in periods],
    )
    for index, month in enumerate(periods):
        row = index // cols + 1
        col = index % cols + 1
        mask = months == month
        fig.add_trace(
            go.Scatter(
                x=years[mask],
                y=monthly[mask],
                mode="lines+markers",
                line={"color": PALETTE[0], "width": 1.6},
                marker={"size": 4},
                showlegend=False,
            ),
            row=row,
            col=col,
        )
    fig.update_layout(**base_layout(title=title, height=height))
    fig.update_annotations(font={"size": 11, "color": MUTED})
    fig.update_xaxes(gridcolor=GRID, tickfont={"size": 9})
    fig.update_yaxes(gridcolor=GRID, tickfont={"size": 9})
    return fig


def lag_plot_fig(
    lagged: Sequence[float],
    current: Sequence[float],
    *,
    lag: int,
    correlation: float,
    title: str,
    x_title: str,
    y_title: str,
    height: int = 400,
) -> go.Figure:
    xv = np.asarray(list(lagged), dtype=float)
    yv = np.asarray(list(current), dtype=float)
    mask = np.isfinite(xv) & np.isfinite(yv)
    xv, yv = xv[mask], yv[mask]
    if xv.size < 5:
        raise ValueError("有效样本不足（<5）")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=xv,
            y=yv,
            mode="markers",
            marker={"size": 5.5, "opacity": 0.55, "color": PALETTE[0]},
            name="观测",
        )
    )
    if xv.std() > 0:
        slope, intercept = np.polyfit(xv, yv, 1)
        grid = np.linspace(xv.min(), xv.max(), 60)
        fig.add_trace(
            go.Scatter(
                x=grid,
                y=slope * grid + intercept,
                mode="lines",
                name=f"r = {correlation:.3f}",
                line={"color": PALETTE[2], "width": 1.8},
            )
        )
    apply(fig, title=title, x_title=x_title, y_title=y_title, height=height, showlegend=True)
    return fig


def gain_lift_fig(
    fractions: Sequence[float],
    gains: Sequence[float],
    lifts: Sequence[float],
    *,
    title: str,
    height: int = 380,
) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, subplot_titles=("累计增益", "累计提升"))
    fig.add_trace(
        go.Scatter(
            x=list(fractions),
            y=list(gains),
            mode="lines",
            line={"color": PALETTE[0], "width": 2.4},
            fill="tozeroy",
            fillcolor="rgba(111,143,211,0.10)",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line={"color": MUTED, "width": 1.2, "dash": "dash"},
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=list(fractions),
            y=list(lifts),
            mode="lines",
            line={"color": PALETTE[2], "width": 2.4},
        ),
        row=1,
        col=2,
    )
    fig.add_hline(y=1.0, line={"color": MUTED, "width": 1, "dash": "dash"}, row=1, col=2)
    fig.update_layout(**base_layout(title=title, height=height))
    fig.update_annotations(font={"size": 11.5, "color": MUTED})
    fig.update_xaxes(title_text="样本比例", tickformat=".0%", gridcolor=GRID)
    fig.update_yaxes(tickformat=".0%", gridcolor=GRID)
    return fig
