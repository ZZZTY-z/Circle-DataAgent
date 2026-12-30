from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from .registry import ToolContext


def json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, (np.datetime64,)):
        return str(value)
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def fmt(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(f):
        return "n/a"
    return f"{f:.{digits}g}"


def require_column(df: pd.DataFrame, name: str) -> None:
    if name not in df.columns:
        raise ValueError(f"列不存在: {name}。可选列: {', '.join(map(str, df.columns[:20]))}")


def numeric(df: pd.DataFrame, name: str, *, allow_partial: bool = False) -> pd.Series:
    require_column(df, name)
    series = pd.to_numeric(df[name], errors="coerce")
    valid = int(series.notna().sum())
    if valid == 0:
        raise ValueError(f"列 {name} 不是数值型")
    if not allow_partial and valid < max(3, int(0.5 * len(df))):
        raise ValueError(f"列 {name} 的有效数值过少（{valid}/{len(df)}）")
    return series


def group_splits(
    df: pd.DataFrame, value_column: str, group_column: str, *, max_groups: int = 24
) -> list[tuple[str, np.ndarray]]:
    require_column(df, value_column)
    require_column(df, group_column)
    frame = pd.DataFrame(
        {
            "v": pd.to_numeric(df[value_column], errors="coerce"),
            "g": df[group_column].astype("string"),
        }
    ).dropna()
    if frame.empty:
        raise ValueError("分组列为空或数值列无有效值")
    splits: list[tuple[str, np.ndarray]] = []
    for label, sub in frame.groupby("g", observed=True):
        arr = sub["v"].to_numpy(dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size > 0:
            splits.append((str(label), arr))
    splits.sort(key=lambda item: item[1].size, reverse=True)
    return splits[:max_groups]


def table_dict(df: pd.DataFrame, *, max_rows: int = 40) -> dict[str, Any]:
    head = df.head(max_rows)
    return {
        "columns": [str(c) for c in head.columns],
        "rows": [[json_safe(v) for v in row] for row in head.itertuples(index=False)],
        "total_rows": int(len(df)),
        "truncated": len(df) > max_rows,
    }


def save_table(
    ctx: ToolContext,
    df: pd.DataFrame,
    *,
    title_zh: str,
    title_en: str,
    max_rows: int = 200,
) -> str:
    artifact = ctx.artifacts.save(
        dataset_id=ctx.dataset_id,
        kind="table",
        title={"zh": title_zh, "en": title_en},
        table=table_dict(df, max_rows=max_rows),
    )
    return artifact.id


def numeric_columns(df: pd.DataFrame, exclude: Sequence[str] = ()) -> list[str]:
    out = []
    for col in df.columns:
        if str(col) in exclude:
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        if s.notna().mean() >= 0.5:
            out.append(str(col))
    return out


def categorical_columns(df: pd.DataFrame, *, max_levels: int = 30, exclude: Sequence[str] = ()) -> list[str]:
    out = []
    for col in df.columns:
        if str(col) in exclude:
            continue
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            continue
        n_unique = s.nunique(dropna=True)
        if 2 <= n_unique <= max_levels:
            out.append(str(col))
    return out


def date_series(df: pd.DataFrame, name: str) -> pd.Series:
    require_column(df, name)
    parsed = pd.to_datetime(df[name], errors="coerce", format="mixed")
    if parsed.notna().sum() < max(5, 0.5 * len(df)):
        raise ValueError(f"列 {name} 无法解析为日期")
    return parsed


def pii_names(ctx: ToolContext) -> set[str]:
    # PII classification is metadata-only.  Credential/payment columns whose
    # names match the permanent policy are equally forbidden from direct
    # statistics, models and charts even when the profiler did not set is_pii.
    from ..consent import is_hard_protected

    return {
        column.name
        for column in ctx.profile().columns
        if column.is_pii or is_hard_protected(column.name)
    }


def ensure_not_pii(ctx: ToolContext, *columns: str | None) -> None:
    blocked = [name for name in columns if name and name in pii_names(ctx)]
    if blocked:
        raise ValueError(
            "隐私字段不参与对外分析：" + ", ".join(blocked) + "。可以使用聚合统计，但字段值不会发送给模型。"
        )


def wire_label(ctx: ToolContext, value: Any) -> str:
    """R10 rework2 G1: explicit data label safe to embed in a summary.

    Use only for a value that is known to be a cell/group/class label (never
    for statistics).  Numeric labels are aliased at the label position instead
    of being rewritten by a global numeric regex, so r=1/p=0 stay intact.
    """
    text = "" if value is None else str(value)
    broker = getattr(ctx, "broker", None)
    if broker is None or getattr(broker, "level", "L0") in ("schema", "L0"):
        return text
    if not getattr(broker, "_labels_installed", False):
        try:
            broker.install_label_aliases(ctx.pdf())
        except Exception:  # noqa: BLE001 - no frame/aliases: leave text as-is
            return broker.wire_label(text) if hasattr(broker, "wire_label") else text
    return broker.wire_label(text) if hasattr(broker, "wire_label") else text
