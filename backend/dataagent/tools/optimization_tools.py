from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from ..charts.figures import scatter
from ..models import ToolResult
from .chart_tools import save_chart
from .helpers import ensure_not_pii, require_column, save_table, table_dict
from .registry import ToolContext, tool


class SelectionParams(BaseModel):
    value_column: str = Field(description="Numeric column with the value/gain of each row")
    cost_column: str = Field(description="Numeric column with the cost/budget consumed by each row")
    budget: float = Field(gt=0, description="Maximum total cost")
    max_items: int | None = Field(None, ge=1, description="Optional cap on the number of selected rows")
    label_column: str | None = Field(
        None, description="Optional column used to identify selected rows (name, id, channel...)"
    )


def _greedy_select(values: np.ndarray, costs: np.ndarray, budget: float, max_items: int | None) -> np.ndarray:
    chosen = np.zeros(len(values), dtype=bool)
    density = np.divide(values, costs, out=np.full_like(values, np.inf), where=costs > 0)
    order = np.argsort(-np.where(values > 0, density, -np.inf))
    total_cost = 0.0
    count = 0
    for index in order:
        if values[index] <= 0:
            continue
        if max_items is not None and count >= max_items:
            break
        cost = float(costs[index])
        if total_cost + cost <= budget + 1e-9:
            chosen[index] = True
            total_cost += cost
            count += 1
    return chosen


@tool(
    "optimize_selection",
    category="optimization",
    title_zh="预算内优选（0/1 规划）",
    title_en="Budgeted selection (0/1 program)",
    description=(
        "Choose a subset of rows that maximizes total value while keeping the sum of a cost column "
        "within a budget. Solves a 0/1 knapsack MILP, returns selected rows and a cost-vs-value chart."
    ),
    params=SelectionParams,
    cost="medium",
    column_fields=("value_column", "cost_column", "label_column"),
    produces=("table", "chart"),
)
def optimize_selection(ctx: ToolContext, p: SelectionParams) -> ToolResult:
    from scipy.optimize import Bounds, LinearConstraint, milp

    ensure_not_pii(ctx, p.value_column, p.cost_column, p.label_column)
    if p.value_column == p.cost_column:
        raise ValueError("价值列和成本列不能是同一列")
    df = ctx.pdf()
    require_column(df, p.value_column)
    require_column(df, p.cost_column)
    if p.label_column:
        require_column(df, p.label_column)

    values = pd.to_numeric(df[p.value_column], errors="coerce")
    costs = pd.to_numeric(df[p.cost_column], errors="coerce")
    mask = values.notna() & costs.notna() & (costs >= 0)
    if not mask.any():
        raise ValueError("没有可用的价值/成本数据（成本必须为非负数）")

    frame = df.loc[mask].copy()
    frame["_value"] = values[mask].astype(float)
    frame["_cost"] = costs[mask].astype(float)
    frame["_row"] = frame.index + 2
    frame["_selected"] = 0
    total_rows = int(len(frame))
    candidates = frame[frame["_value"] > 0].copy()
    method = "none"
    approximate = False

    if not candidates.empty:
        total_cost = float(candidates["_cost"].sum())
        item_limit_satisfied = p.max_items is None or len(candidates) <= p.max_items
        if total_cost <= p.budget and item_limit_satisfied:
            frame.loc[candidates.index, "_selected"] = 1
            method = "all"
        else:
            work = candidates
            limit = 6000
            if len(work) > limit:
                # Keep the strongest candidates by value density and absolute value.
                approximate = True
                density = work["_value"] / work["_cost"].replace(0, np.nan)
                keep = set(density.nlargest(limit // 2).index) | set(
                    work["_value"].nlargest(limit // 2).index
                )
                keep |= set(work.index[work["_cost"] <= 0])
                work = work.loc[sorted(keep)].copy()

            values_arr = work["_value"].to_numpy(dtype=float)
            costs_arr = work["_cost"].to_numpy(dtype=float)
            constraints = [LinearConstraint(costs_arr.reshape(1, -1), -np.inf, p.budget)]
            if p.max_items is not None:
                constraints.append(LinearConstraint(np.ones((1, len(work))), -np.inf, p.max_items))

            result = milp(
                c=-values_arr,
                integrality=np.ones(len(values_arr)),
                bounds=Bounds(0, 1),
                constraints=constraints,
                options={"time_limit": 20},
            )
            if result.success and result.x is not None:
                chosen = np.asarray(result.x) > 0.5
                method = "milp"
            else:
                chosen = _greedy_select(values_arr, costs_arr, p.budget, p.max_items)
                method = "greedy"
            frame.loc[work.index[chosen], "_selected"] = 1

    selected = frame[frame["_selected"] == 1].sort_values("_value", ascending=False)
    selected_count = int(len(selected))
    selected_value = float(selected["_value"].sum())
    selected_cost = float(selected["_cost"].sum())
    utilization = (selected_cost / p.budget * 100) if p.budget > 0 else 0.0

    table = pd.DataFrame(
        {
            ("行号" if ctx.locale != "en" else "Row"): selected["_row"].astype(int).to_numpy(),
            ("价值" if ctx.locale != "en" else "Value"): selected["_value"].round(4).to_numpy(),
            ("成本" if ctx.locale != "en" else "Cost"): selected["_cost"].round(4).to_numpy(),
        }
    )
    if p.label_column:
        table.insert(
            1,
            p.label_column,
            selected[p.label_column].astype(str).to_numpy(),
        )
    table = table.head(100)
    table_artifact = save_table(
        ctx,
        table,
        title_zh="优选结果",
        title_en="Selected rows",
    )

    plot_frame = frame
    chart_sampled = False
    chart_limit = 5000
    if len(frame) > chart_limit:
        selected_rows = frame[frame["_selected"] == 1]
        unselected_rows = frame[frame["_selected"] == 0]
        if len(selected_rows) >= chart_limit:
            plot_frame = selected_rows.sample(n=chart_limit, random_state=0)
        else:
            remaining = chart_limit - len(selected_rows)
            if len(unselected_rows) > remaining:
                unselected_rows = unselected_rows.sample(n=remaining, random_state=0)
            plot_frame = pd.concat([selected_rows, unselected_rows]).sort_index()
        chart_sampled = True

    labels = np.where(
        plot_frame["_selected"] == 1,
        "已选" if ctx.locale != "en" else "Selected",
        "未选" if ctx.locale != "en" else "Not selected",
    )
    figure = scatter(
        plot_frame["_cost"],
        plot_frame["_value"],
        title="预算内优选" if ctx.locale != "en" else "Budgeted selection",
        x_title=p.cost_column,
        y_title=p.value_column,
        labels=labels,
        trendline=False,
    )
    chart_artifact = save_chart(
        ctx,
        figure,
        title_zh="成本—价值分布",
        title_en="Cost vs value",
        caption_zh=(
            f"选出 {selected_count:,} 行，占用预算 {utilization:.0f}%"
            + (f"；散点图抽样显示 {len(plot_frame):,} 行" if chart_sampled else "")
        ),
        caption_en=(
            f"{selected_count:,} rows selected, {utilization:.0f}% of budget used"
            + (f"; scatter samples {len(plot_frame):,} rows" if chart_sampled else "")
        ),
        stats_payload={
            "selected": selected_count,
            "value": round(selected_value, 2),
            "cost": round(selected_cost, 2),
            "budget": p.budget,
            "chart_rows": len(plot_frame),
            "chart_sampled": chart_sampled,
        },
    )

    if ctx.locale == "en":
        summary = (
            f"Selected {selected_count:,}/{total_rows:,} rows: value={selected_value:,.2f}, "
            f"cost={selected_cost:,.2f}/{p.budget:,.2f} ({utilization:.0f}% of budget), method={method}"
        )
    else:
        summary = (
            f"已选出 {selected_count:,}/{total_rows:,} 行：总价值 {selected_value:,.2f}，"
            f"占用成本 {selected_cost:,.2f}/{p.budget:,.2f}（预算的 {utilization:.0f}%），方法 {method}"
        )
    if approximate:
        summary += (
            "；数据量较大，使用候选集近似求解"
            if ctx.locale != "en"
            else "; approximate on a candidate subset"
        )

    return ToolResult(
        summary=summary,
        wire={
            "selected_count": selected_count,
            "total_rows": total_rows,
            "total_value": round(selected_value, 2),
            "total_cost": round(selected_cost, 2),
            "budget": p.budget,
            "utilization_pct": round(utilization, 1),
            "method": method,
            "approximate": approximate,
            "top": table_dict(table, max_rows=12)["rows"],
            "note": (
                "0/1 规划：每行最多选一次，总成本不超过预算。"
                if ctx.locale != "en"
                else "0/1 program: each row is selected at most once and total cost stays within budget."
            ),
        },
        ui={"table": table_dict(table)},
        artifacts=[table_artifact, chart_artifact],
    )
