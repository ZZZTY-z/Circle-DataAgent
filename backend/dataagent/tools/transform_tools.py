"""Controlled local data-processing tools (R13).

Every mutating operation creates a NEW derived dataset via
``DatasetStore.derive`` with a recorded rule; the source dataset is never
modified and free-form SQL stays disabled for the model.
"""
from __future__ import annotations

import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

from ..models import ToolResult
from .helpers import ensure_not_pii, require_column, table_dict
from .registry import ToolContext, tool

_FILTER_OPS = (
    "eq", "ne", "gt", "gte", "lt", "lte", "between", "in", "not_in",
    "contains", "startswith", "endswith", "is_null", "not_null",
)


def _rule(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)[:2000]


def _derive_base_name(parent_name: str, suffix: str) -> str:
    return f"{parent_name} · {suffix}"[:80]


def _rollback(ctx: ToolContext, meta_id: str) -> None:
    try:
        try:
            ctx.artifacts.delete_for_dataset(meta_id)
        except Exception:  # noqa: BLE001
            pass
        ctx.store.delete(meta_id)
        ctx.store.profile_path(meta_id).unlink(missing_ok=True)
    except Exception:  # noqa: BLE001
        pass


def _existing_child(ctx: ToolContext, kind: str, rule: str):
    for meta in ctx.store.list():
        if (
            meta.parent_id == ctx.dataset_id
            and meta.derived_kind == kind
            and meta.derivation_rule == rule
        ):
            try:
                if ctx.store.parquet_path(meta.id).exists():
                    return meta
            except Exception:  # noqa: BLE001
                continue
    return None


def _profile_quality(profile: Any) -> tuple[int, float]:
    try:
        quality = int(profile.quality_score)
        missing = round(
            sum(c.missing for c in profile.columns) / max(len(profile.columns), 1) * 100, 1
        )
        return quality, missing
    except Exception:  # noqa: BLE001
        return 0, 0.0


def _report(
    ctx: ToolContext,
    *,
    kind: str,
    before: pd.DataFrame,
    result: pd.DataFrame,
    before_profile: Any,
    after_profile: Any,
    change_kind: str,
    change_count: int,
    change_columns: list[str] | None = None,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    qb, mb = _profile_quality(before_profile)
    qa, ma = _profile_quality(after_profile)
    remaining = [
        {"code": i.code, "column": i.column, "value": i.value, "severity": i.severity}
        for i in getattr(after_profile, "issues", [])
        if getattr(i, "severity", "info") != "info"
    ]
    return {
        "operation": kind,
        "quality_before": qb,
        "quality_after": qa,
        "quality_gain": qa - qb,
        "rows_before": int(len(before)),
        "rows_after": int(len(result)),
        "columns_before": int(before.shape[1]),
        "columns_after": int(result.shape[1]),
        "duplicates_before": int(before.duplicated().sum()),
        "duplicates_after": int(result.duplicated().sum()),
        "missing_pct_before": mb,
        "missing_pct_after": ma,
        "changes": [{"kind": change_kind, "count": int(change_count), "columns": list(change_columns or [])}],
        "notes": list(notes or []),
        "remaining_issues": remaining,
        "copy_file_path": None,
    }


def _finish_derived(
    ctx: ToolContext,
    *,
    before: pd.DataFrame,
    result: pd.DataFrame,
    kind: str,
    suffix_zh: str,
    suffix_en: str,
    name: str | None,
    rule: str,
    summary: str,
    wire: dict[str, Any],
    preview_title_zh: str,
    preview_title_en: str,
    report_title_zh: str,
    report_title_en: str,
    change_kind: str,
    change_count: int,
    change_columns: list[str] | None = None,
    notes: list[str] | None = None,
) -> ToolResult:
    existing = _existing_child(ctx, kind, rule)
    if existing is not None:
        new_meta = existing.model_dump()
        new_meta["has_profile"] = ctx.store.profile_path(existing.id).exists()
        return ToolResult(
            summary=f"identical {kind} dataset already exists; reused existing dataset ({existing.rows} rows, {existing.cols} columns)",
            wire={
                **wire,
                "new_dataset_id": existing.id,
                "new_dataset_name": existing.name,
                "rows_before": int(len(before)),
                "rows_after": int(existing.rows),
                "columns_after": int(existing.cols),
                "reused_existing": True,
                "original_unchanged": True,
            },
            ui={"new_dataset": new_meta, "reused_existing": True},
        )
    clean_name = re.sub(r"[\\/:*?\"<>|\x00-\x1f]", "_", name.strip())[:60] if isinstance(name, str) and name.strip() else None
    before_profile = ctx.store.get_profile(ctx.dataset_id)
    suffix = suffix_zh if ctx.locale != "en" else suffix_en
    meta = None
    try:
        meta = ctx.store.derive(
            ctx.dataset_id,
            result,
            suffix,
            name=clean_name or _derive_base_name(ctx.store.get(ctx.dataset_id).name, suffix),
            derived_kind=kind,
            derivation_rule=rule,
        )
        after_profile = ctx.store.get_profile(meta.id, refresh=True)
        report = _report(
            ctx, kind=kind, before=before, result=result,
            before_profile=before_profile, after_profile=after_profile,
            change_kind=change_kind, change_count=change_count,
            change_columns=change_columns, notes=notes,
        )
        report_artifact = ctx.artifacts.save(
            dataset_id=meta.id,
            kind="table",
            title={"zh": report_title_zh, "en": report_title_en},
            table=table_dict(pd.DataFrame([
                {"环节": "数据处理", "处理": kind, "数量": change_count, "说明": ", ".join(change_columns or [])}
            ])),
        )
        preview_artifact = ctx.artifacts.save(
            dataset_id=meta.id,
            kind="table",
            title={"zh": preview_title_zh, "en": preview_title_en},
            table=table_dict(result.head(50)),
        )
        new_meta = meta.model_dump()
        new_meta["has_profile"] = True
        full_summary = (
            f"{summary}; created new dataset copy with {len(result)} rows and {result.shape[1]} columns; "
            f"quality {report['quality_before']} -> {report['quality_after']}; original unchanged"
        )
        return ToolResult(
            summary=full_summary,
            wire={
                **wire,
                "new_dataset_id": meta.id,
                "new_dataset_name": meta.name,
                "rows_before": int(len(before)),
                "rows_after": int(len(result)),
                "columns_before": int(before.shape[1]),
                "columns_after": int(result.shape[1]),
                "quality_before": report["quality_before"],
                "quality_after": report["quality_after"],
                "reused_existing": False,
                "original_unchanged": True,
            },
            ui={
                "new_dataset": new_meta,
                "clean_report": report,
                "transform_report": report,
            },
            artifacts=[report_artifact.id, preview_artifact.id],
        )
    except Exception:
        if meta is not None:
            _rollback(ctx, meta.id)
        raise


# --------------------------------------------------------------------------- filtering
class FilterCondition(BaseModel):
    column: str = Field(description="Column name to test")
    op: Literal[
        "eq", "ne", "gt", "gte", "lt", "lte", "between", "in", "not_in",
        "contains", "startswith", "endswith", "is_null", "not_null",
    ] = Field(description="Comparison operator")
    value: Any | None = Field(default=None, description="Threshold/value; list for in/not_in")
    value2: Any | None = Field(default=None, description="Upper bound for between (inclusive)")


class FilterRowsParams(BaseModel):
    conditions: list[FilterCondition] = Field(min_length=1, max_length=8, description="Row conditions")
    logic: Literal["and", "or"] = Field(default="and", description="Combine conditions with and/or")
    name: str | None = Field(default=None, description="Optional name for the saved subset")


def _real_value(ctx: ToolContext, value: Any) -> Any:
    if not isinstance(value, str):
        return value
    forward = getattr(ctx.alias_map, "_value_forward", {}) or {}
    for real, alias in forward.items():
        if str(alias) == value:
            return real
    return value


def _coerce_number(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} 必须是数字")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} 必须是数字，收到 {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} 必须是有限数字")
    return number


def _condition_mask(
    ctx: ToolContext, df: pd.DataFrame, dtype_by_col: dict[str, str], cond: FilterCondition,
) -> pd.Series:
    column = ctx.real(cond.column)
    require_column(df, column)
    ensure_not_pii(ctx, column)
    series = df[column]
    op = cond.op
    value = _real_value(ctx, cond.value)
    value2 = _real_value(ctx, cond.value2)
    numeric_col = dtype_by_col.get(column) == "numeric" or pd.api.types.is_numeric_dtype(series)
    if op == "is_null":
        return series.isna()
    if op == "not_null":
        return series.notna()
    if op in {"gt", "gte", "lt", "lte", "between"}:
        threshold = _coerce_number(value, f"{cond.column} 的阈值")
        numeric = pd.to_numeric(series, errors="coerce")
        if op == "gt":
            return numeric > threshold
        if op == "gte":
            return numeric >= threshold
        if op == "lt":
            return numeric < threshold
        if op == "lte":
            return numeric <= threshold
        upper = _coerce_number(value2, f"{cond.column} 的上界")
        if threshold > upper:
            raise ValueError(f"{cond.column} 的下界不能大于上界")
        return (numeric >= threshold) & (numeric <= upper)
    if op in {"in", "not_in"}:
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{op} 需要 value 列表")
        items = list(value)
        if not items:
            raise ValueError("in/not_in 的值列表不能为空")
        if numeric_col:
            numbers = [_coerce_number(v, f"{cond.column} 的值") for v in items]
            mask = pd.to_numeric(series, errors="coerce").isin(numbers)
        else:
            mask = series.astype("string").isin([str(v) for v in items])
        return ~mask & series.notna() if op == "not_in" else mask.fillna(False)
    if op in {"eq", "ne"}:
        if numeric_col:
            try:
                number = float(value)
            except (TypeError, ValueError):
                number = None
            if number is not None and math.isfinite(number):
                mask = pd.to_numeric(series, errors="coerce").eq(number)
            else:
                mask = series.astype("string").eq(str(value))
        else:
            mask = series.astype("string").eq(str(value))
        mask = mask.fillna(False)
        return ~mask & series.notna() if op == "ne" else mask
    # String operators
    if value is None:
        raise ValueError(f"{op} 需要文本值")
    text_series = series.astype("string")
    needle = str(value)
    if op == "contains":
        return text_series.str.contains(re.escape(needle), case=False, na=False, regex=True)
    if op == "startswith":
        return text_series.str.startswith(needle, na=False)
    if op == "endswith":
        return text_series.str.endswith(needle, na=False)
    raise ValueError(f"不支持的筛选运算符：{op}")


def _describe_condition(ctx: ToolContext, cond: FilterCondition) -> str:
    column = ctx.real(cond.column)
    op_symbols = {
        "eq": "=", "ne": "!=", "gt": ">", "gte": ">=", "lt": "<", "lte": "<=",
        "between": "between", "in": "in", "not_in": "not in",
        "contains": "contains", "startswith": "startswith", "endswith": "endswith",
        "is_null": "is null", "not_null": "not null",
    }
    symbol = op_symbols.get(cond.op, cond.op)
    if cond.op in {"is_null", "not_null"}:
        return f"{column} {symbol}"
    if cond.op == "between":
        return f"{column} between {cond.value} and {cond.value2}"
    return f"{column} {symbol} {cond.value}"


@tool(
    "filter_rows",
    category="data",
    title_zh="按条件筛选并保存子集",
    title_en="Filter rows and save subset",
    description=(
        "Create a NEW local dataset containing only rows that satisfy controlled conditions. "
        "Use when the user asks to filter/select rows or save a subset (e.g. review_count > 1000 AND rating > 4.5). "
        "The source dataset is never modified. Operators: eq, ne, gt, gte, lt, lte, between, in, not_in, "
        "contains, startswith, endswith, is_null, not_null. Empty results are rejected without creating a dataset."
    ),
    params=FilterRowsParams,
    cost="low",
    column_fields=(),
    produces=("dataset", "table"),
)
def filter_rows(ctx: ToolContext, p: FilterRowsParams) -> ToolResult:
    df = ctx.pdf()
    before = df.copy()
    profile = ctx.store.get_profile(ctx.dataset_id)
    dtype_by_col = {c.name: c.dtype for c in profile.columns}
    masks = [_condition_mask(ctx, df, dtype_by_col, cond) for cond in p.conditions]
    combined = masks[0]
    for mask in masks[1:]:
        combined = (combined & mask) if p.logic == "and" else (combined | mask)
    combined = combined.fillna(False).astype(bool)
    result = df.loc[combined].reset_index(drop=True)
    if result.empty:
        raise ValueError("筛选结果为空（0 行），未创建子集；请检查条件或放宽阈值")
    spec = {
        "logic": p.logic,
        "conditions": [
            {"column": ctx.real(c.column), "op": c.op, "value": c.value, "value2": c.value2}
            for c in p.conditions
        ],
    }
    rule = _rule({"kind": "filter", "spec": spec})
    names = [ctx.alias_map.to_wire_name(ctx.real(c.column)) for c in p.conditions]
    description = "；".join(_describe_condition(ctx, c) for c in p.conditions)
    return _finish_derived(
        ctx,
        before=before,
        result=result,
        kind="filter",
        suffix_zh="筛选子集",
        suffix_en="filtered subset",
        name=p.name,
        rule=rule,
        summary=f"filtered rows ({p.logic}: {description}); retained {len(result)} of {len(before)} rows",
        wire={
            "filter_logic": p.logic,
            "condition_count": len(p.conditions),
            "filter_columns": names,
            "kept_rows": int(len(result)),
            "total_rows": int(len(before)),
        },
        preview_title_zh="筛选子集预览",
        preview_title_en="Filtered subset preview",
        report_title_zh="筛选保存报告",
        report_title_en="Filter & save report",
        change_kind="filter",
        change_count=int(len(before) - len(result)),
        change_columns=names,
    )


# --------------------------------------------------------------------------- select / rename / sort
class SelectColumnsParams(BaseModel):
    columns: list[str] = Field(min_length=1, description="Columns to keep, in the desired order")


@tool(
    "select_columns",
    category="data",
    title_zh="选择保留列（生成副本）",
    title_en="Select columns (copy)",
    description="Create a NEW dataset copy with only the requested columns in order; source unchanged.",
    params=SelectColumnsParams,
    cost="low",
    column_fields=("columns",),
    produces=("dataset", "table"),
)
def select_columns(ctx: ToolContext, p: SelectColumnsParams) -> ToolResult:
    df = ctx.pdf()
    columns = list(dict.fromkeys(p.columns))
    for column in columns:
        require_column(df, column)
    result = df[columns].copy().reset_index(drop=True)
    rule = _rule({"kind": "select_columns", "columns": columns})
    wire_cols = [ctx.alias_map.to_wire_name(c) for c in columns]
    return _finish_derived(
        ctx, before=df, result=result, kind="select_columns",
        suffix_zh="列选择后", suffix_en="columns_selected", name=None, rule=rule,
        summary=f"kept {len(columns)} columns ({', '.join(wire_cols)})",
        wire={"selected_columns": wire_cols},
        preview_title_zh="选列后预览", preview_title_en="Preview after column selection",
        report_title_zh="选列报告", report_title_en="Column selection report",
        change_kind="select_columns", change_count=len(columns), change_columns=wire_cols,
    )


class RenameColumnsParams(BaseModel):
    mapping: dict[str, str] = Field(min_length=1, description="Mapping old column name -> new column name")


@tool(
    "rename_columns",
    category="data",
    title_zh="重命名列（生成副本）",
    title_en="Rename columns (copy)",
    description="Create a NEW dataset copy with specified columns renamed; source unchanged.",
    params=RenameColumnsParams,
    cost="low",
    column_fields=(),
    produces=("dataset", "table"),
)
def rename_columns(ctx: ToolContext, p: RenameColumnsParams) -> ToolResult:
    df = ctx.pdf()
    mapping: dict[str, str] = {}
    for old, new in p.mapping.items():
        real_old = ctx.real(old)
        require_column(df, real_old)
        clean_new = str(new).strip()
        if not clean_new or len(clean_new) > 80:
            raise ValueError(f"新列名无效：{new!r}")
        mapping[real_old] = clean_new
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("重命名后的列名不能重复")
    result_cols = [mapping.get(str(c), str(c)) for c in df.columns]
    if len(set(result_cols)) != len(result_cols):
        raise ValueError("重命名后与现有列名冲突")
    result = df.rename(columns=mapping).reset_index(drop=True)
    rule = _rule({"kind": "rename_columns", "mapping": mapping})
    return _finish_derived(
        ctx, before=df, result=result, kind="rename_columns",
        suffix_zh="列重命名后", suffix_en="renamed", name=None, rule=rule,
        summary=f"renamed {len(mapping)} columns",
        wire={"renamed_count": len(mapping)},
        preview_title_zh="重命名后预览", preview_title_en="Preview after rename",
        report_title_zh="列重命名报告", report_title_en="Rename report",
        change_kind="rename_columns", change_count=len(mapping), change_columns=list(mapping),
    )


class SortSpec(BaseModel):
    column: str = Field(description="Column to sort by")
    ascending: bool = Field(default=True, description="True ascending, False descending")


class SortRowsParams(BaseModel):
    by: list[SortSpec] = Field(min_length=1, max_length=5, description="Ordered sort keys")
    name: str | None = None


@tool(
    "sort_rows",
    category="data",
    title_zh="排序并保存副本",
    title_en="Sort rows (copy)",
    description="Create a NEW dataset copy sorted by one or more columns; source unchanged.",
    params=SortRowsParams,
    cost="low",
    column_fields=(),
    produces=("dataset", "table"),
)
def sort_rows(ctx: ToolContext, p: SortRowsParams) -> ToolResult:
    df = ctx.pdf()
    specs: list[tuple[str, bool]] = []
    for item in p.by:
        col = ctx.real(item.column)
        require_column(df, col)
        specs.append((col, bool(item.ascending)))
    result = df.sort_values(
        by=[c for c, _ in specs], ascending=[a for _, a in specs], kind="mergesort", na_position="last",
    ).reset_index(drop=True)
    rule = _rule({"kind": "sort_rows", "by": specs})
    wire_cols = [ctx.alias_map.to_wire_name(c) for c, _ in specs]
    return _finish_derived(
        ctx, before=df, result=result, kind="sort_rows",
        suffix_zh="排序后", suffix_en="sorted", name=p.name, rule=rule,
        summary=f"sorted by {len(specs)} key(s) ({', '.join(wire_cols)})",
        wire={"sort_columns": wire_cols},
        preview_title_zh="排序后预览", preview_title_en="Sorted preview",
        report_title_zh="排序报告", report_title_en="Sort report",
        change_kind="sort_rows", change_count=len(specs), change_columns=wire_cols,
    )


# --------------------------------------------------------------------------- compute / cast / bin
class ComputeColumnParams(BaseModel):
    new_column: str = Field(description="Name of the new numeric column")
    left: str = Field(description="Existing numeric column or numeric literal")
    operator: Literal["add", "subtract", "multiply", "divide"] = "multiply"
    right: str = Field(description="Existing numeric column or numeric literal")
    round_digits: int | None = Field(default=None, ge=0, le=8)


@tool(
    "compute_column",
    category="data",
    title_zh="计算新字段（生成副本）",
    title_en="Compute new column (copy)",
    description="Create a NEW dataset copy with one numeric column computed from a column/literal pair and +,-,*,/; source unchanged.",
    params=ComputeColumnParams,
    cost="low",
    column_fields=(),
    produces=("dataset", "table"),
)
def compute_column(ctx: ToolContext, p: ComputeColumnParams) -> ToolResult:
    df = ctx.pdf()
    new_name = str(p.new_column).strip()
    if not new_name or len(new_name) > 60:
        raise ValueError("新字段名无效")
    if new_name in df.columns:
        raise ValueError(f"字段 {new_name} 已存在")

    def operand(token: str, label: str) -> pd.Series:
        real = ctx.real(str(token).strip())
        if real in df.columns:
            ensure_not_pii(ctx, real)
            return pd.to_numeric(df[real], errors="coerce")
        number = _coerce_number(str(token).strip(), label)
        return pd.Series(float(number), index=df.index)

    left = operand(p.left, "left")
    right = operand(p.right, "right")
    if p.operator == "add":
        values = left + right
    elif p.operator == "subtract":
        values = left - right
    elif p.operator == "multiply":
        values = left * right
    else:
        values = left / right.replace(0, pd.NA)
    values = pd.to_numeric(values, errors="coerce")
    if p.round_digits is not None:
        values = values.round(int(p.round_digits))
    result = df.copy()
    result[new_name] = values
    spec = {
        "new_column": new_name, "left": ctx.real(p.left), "operator": p.operator,
        "right": ctx.real(p.right), "round_digits": p.round_digits,
    }
    rule = _rule({"kind": "compute_column", "spec": spec})
    return _finish_derived(
        ctx, before=df, result=result, kind="compute_column",
        suffix_zh="计算字段后", suffix_en="computed", name=None, rule=rule,
        summary=f"added computed column {new_name} ({p.operator})",
        wire={"new_column": ctx.alias_map.to_wire_name(new_name)},
        preview_title_zh="计算字段预览", preview_title_en="Computed preview",
        report_title_zh="计算字段报告", report_title_en="Computed column report",
        change_kind="compute_column", change_count=1, change_columns=[ctx.alias_map.to_wire_name(new_name)],
    )


class CastSpec(BaseModel):
    column: str
    to: Literal["numeric", "integer", "string", "datetime", "category"]
    on_error: Literal["coerce", "raise"] = "coerce"


class CastTypesParams(BaseModel):
    casts: list[CastSpec] = Field(min_length=1, max_length=12)


@tool(
    "cast_types",
    category="data",
    title_zh="转换列类型（生成副本）",
    title_en="Cast column types (copy)",
    description="Create a NEW dataset copy with selected columns converted to numeric/integer/string/datetime/category; source unchanged.",
    params=CastTypesParams,
    cost="low",
    column_fields=(),
    produces=("dataset", "table"),
)
def cast_types(ctx: ToolContext, p: CastTypesParams) -> ToolResult:
    df = ctx.pdf()
    result = df.copy()
    converted: list[str] = []
    for item in p.casts:
        col = ctx.real(item.column)
        require_column(result, col)
        ensure_not_pii(ctx, col)
        raw = result[col]
        if item.to in {"numeric", "integer"}:
            converted_col = pd.to_numeric(raw, errors="coerce" if item.on_error == "coerce" else "raise")
            if item.to == "integer":
                converted_col = converted_col.astype("Int64")
        elif item.to == "string":
            converted_col = raw.astype("string")
        elif item.to == "datetime":
            converted_col = pd.to_datetime(raw, errors="coerce" if item.on_error == "coerce" else "raise")
        else:
            converted_col = raw.astype("category")
        result[col] = converted_col
        converted.append(col)
    rule = _rule({"kind": "cast_types", "casts": [(ctx.real(c.column), c.to, c.on_error) for c in p.casts]})
    wire_cols = [ctx.alias_map.to_wire_name(c) for c in converted]
    return _finish_derived(
        ctx, before=df, result=result, kind="cast_types",
        suffix_zh="类型转换后", suffix_en="types_cast", name=None, rule=rule,
        summary=f"converted {len(converted)} column(s): {', '.join(wire_cols)}",
        wire={"converted_columns": wire_cols},
        preview_title_zh="类型转换预览", preview_title_en="Type-cast preview",
        report_title_zh="类型转换报告", report_title_en="Type cast report",
        change_kind="cast_types", change_count=len(converted), change_columns=wire_cols,
    )


class BinColumnParams(BaseModel):
    column: str = Field(description="Numeric column to bin")
    bins: int = Field(default=5, ge=2, le=50, description="Number of equal-width bins")
    labels: list[str] | None = Field(default=None, description="Optional labels per bin")
    new_column: str | None = Field(default=None, description="Result column name; default <column>_bin")


@tool(
    "bin_column",
    category="data",
    title_zh="数值分箱（生成副本）",
    title_en="Bin numeric column (copy)",
    description="Create a NEW dataset copy with a binned label column from a numeric column; source unchanged.",
    params=BinColumnParams,
    cost="low",
    column_fields=(),
    produces=("dataset", "table"),
)
def bin_column(ctx: ToolContext, p: BinColumnParams) -> ToolResult:
    df = ctx.pdf()
    col = ctx.real(p.column)
    require_column(df, col)
    ensure_not_pii(ctx, col)
    series = pd.to_numeric(df[col], errors="coerce")
    new_name = str(p.new_column).strip() if p.new_column else f"{col}_bin"
    if new_name in df.columns:
        raise ValueError(f"字段 {new_name} 已存在")
    if p.labels is not None and len(p.labels) != p.bins:
        raise ValueError("labels 数量必须等于 bins")
    binned = pd.cut(series, bins=p.bins, labels=p.labels, include_lowest=True)
    result = df.copy()
    result[new_name] = binned.astype("string")
    rule = _rule({"kind": "bin_column", "column": col, "bins": p.bins, "labels": p.labels, "new_column": new_name})
    return _finish_derived(
        ctx, before=df, result=result, kind="bin_column",
        suffix_zh="分箱后", suffix_en="binned", name=None, rule=rule,
        summary=f"binned {ctx.alias_map.to_wire_name(col)} into {p.bins} bins",
        wire={"column": ctx.alias_map.to_wire_name(col), "bins": p.bins, "new_column": ctx.alias_map.to_wire_name(new_name)},
        preview_title_zh="分箱预览", preview_title_en="Binned preview",
        report_title_zh="分箱报告", report_title_en="Binning report",
        change_kind="bin_column", change_count=p.bins, change_columns=[ctx.alias_map.to_wire_name(new_name)],
    )


# --------------------------------------------------------------------------- join / pivot / export
class JoinDatasetsParams(BaseModel):
    right_dataset_id: str = Field(description="Local dataset id to join with")
    left_on: list[str] = Field(min_length=1, max_length=4, description="Key columns in the current dataset")
    right_on: list[str] = Field(min_length=1, max_length=4, description="Key columns in the right dataset")
    how: Literal["left", "inner"] = "left"
    right_columns: list[str] | None = Field(default=None, description="Right columns to include besides keys")
    name: str | None = None


@tool(
    "join_datasets",
    category="data",
    title_zh="多表关联（生成副本）",
    title_en="Join datasets (copy)",
    description=(
        "Join the current local dataset with another local dataset by key columns and save a NEW copy. "
        "Before joining, key grain/uniqueness is checked on the right dataset; duplicated right keys are rejected "
        "to prevent duplicated amounts. Include only necessary right columns."
    ),
    params=JoinDatasetsParams,
    cost="low",
    column_fields=(),
    produces=("dataset", "table"),
)
def join_datasets(ctx: ToolContext, p: JoinDatasetsParams) -> ToolResult:
    left = ctx.pdf()
    right_id = str(p.right_dataset_id).strip()
    try:
        right_meta = ctx.store.get(right_id)
    except KeyError as exc:
        raise ValueError(f"右表数据集不存在：{right_id}") from exc
    right = ctx.store.load_pandas(right_id)
    left_keys = [ctx.real(c) for c in p.left_on]
    right_keys = [ctx.real(c) for c in p.right_on]
    if len(left_keys) != len(right_keys):
        raise ValueError("左右关联键数量必须一致")
    for c in left_keys:
        require_column(left, c)
    for c in right_keys:
        require_column(right, c)
    dup = int(right.duplicated(subset=right_keys).sum())
    if dup > 0:
        raise ValueError(
            f"右表在关联键上存在 {dup} 条重复键，继续关联可能造成金额重复累计；请先聚合到唯一键粒度"
        )
    extra_cols: list[str] = []
    if p.right_columns:
        for c in p.right_columns:
            real = ctx.real(c)
            require_column(right, real)
            if real not in right_keys and real not in extra_cols:
                extra_cols.append(real)
    else:
        extra_cols = [str(c) for c in right.columns if str(c) not in right_keys]
    merge_right = right[right_keys + extra_cols].copy()
    rename_map: dict[str, str] = {}
    used = set(map(str, left.columns))
    for lk, rk in zip(left_keys, right_keys, strict=True):
        if lk != rk:
            rename_map[rk] = lk if lk not in used else f"{lk}_right"
    if rename_map:
        merge_right = merge_right.rename(columns=rename_map)
    joined = left.merge(
        merge_right,
        how=p.how,
        left_on=left_keys,
        right_on=[rename_map.get(rk, rk) if rk in rename_map else rk for rk in right_keys],
        suffixes=("", "_right"),
        validate="many_to_one",
    )
    if joined.empty:
        raise ValueError("关联结果为空，未创建副本；请检查关联键或数据范围")
    rule = _rule({
        "kind": "join", "right_dataset_id": right_id, "left_on": left_keys,
        "right_on": right_keys, "how": p.how, "right_columns": extra_cols,
    })
    return _finish_derived(
        ctx, before=left, result=joined.reset_index(drop=True), kind="join",
        suffix_zh="关联后", suffix_en="joined", name=p.name, rule=rule,
        summary=f"joined local dataset with {right_meta.name} ({p.how}); right keys verified unique",
        wire={"right_dataset_id": right_id, "how": p.how, "joined_rows": int(len(joined)), "left_rows": int(len(left))},
        preview_title_zh="关联结果预览", preview_title_en="Joined preview",
        report_title_zh="多表关联报告", report_title_en="Join report",
        change_kind="join", change_count=len(extra_cols), change_columns=extra_cols,
    )


class PivotParams(BaseModel):
    index: list[str] = Field(min_length=1, max_length=3, description="Row grouping columns")
    columns: str = Field(description="Column whose distinct values become pivot columns")
    values: str = Field(description="Numeric column to aggregate")
    aggfunc: Literal["sum", "mean", "count", "max", "min"] = "sum"


@tool(
    "pivot_table",
    category="data",
    title_zh="透视汇总表（生成副本）",
    title_en="Pivot summary table (copy)",
    description="Create a NEW derived summary table via pivot (rows=index, columns, values, aggfunc); source unchanged.",
    params=PivotParams,
    cost="low",
    column_fields=(),
    produces=("dataset", "table"),
)
def pivot_table(ctx: ToolContext, p: PivotParams) -> ToolResult:
    df = ctx.pdf()
    index_cols = [ctx.real(c) for c in p.index]
    col_col = ctx.real(p.columns)
    val_col = ctx.real(p.values)
    for c in [*index_cols, col_col, val_col]:
        require_column(df, c)
    ensure_not_pii(ctx, col_col, val_col)
    frame = df.copy()
    frame[val_col] = pd.to_numeric(frame[val_col], errors="coerce")
    try:
        table = pd.pivot_table(
            frame, index=index_cols, columns=col_col, values=val_col,
            aggfunc=p.aggfunc, fill_value=0, observed=True,
        )
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"透视失败：{exc}") from exc
    table.columns = [f"{val_col}_{c}" if isinstance(c, tuple) else f"{val_col}_{c}" for c in table.columns]
    result = table.reset_index()
    rule = _rule({"kind": "pivot", "index": index_cols, "columns": col_col, "values": val_col, "aggfunc": p.aggfunc})
    return _finish_derived(
        ctx, before=df, result=result, kind="pivot",
        suffix_zh="透视表", suffix_en="pivot", name=None, rule=rule,
        summary=f"pivoted {ctx.alias_map.to_wire_name(val_col)} by {ctx.alias_map.to_wire_name(col_col)} ({p.aggfunc})",
        wire={"index": index_cols, "columns": col_col, "values": val_col, "aggfunc": p.aggfunc},
        preview_title_zh="透视表预览", preview_title_en="Pivot preview",
        report_title_zh="透视表报告", report_title_en="Pivot report",
        change_kind="pivot", change_count=len(result.columns), change_columns=list(result.columns)[:12],
    )


class ExportDatasetParams(BaseModel):
    format: Literal["csv", "xlsx"] = "csv"
    filename: str | None = Field(default=None, description="Optional file name (no path)")


@tool(
    "export_dataset",
    category="data",
    title_zh="导出当前数据集（本地文件）",
    title_en="Export current dataset locally",
    description="Export the current local dataset to CSV or XLSX under the app's local exports folder; no network.",
    params=ExportDatasetParams,
    cost="low",
    column_fields=(),
    produces=("file",),
)
def export_dataset(ctx: ToolContext, p: ExportDatasetParams) -> ToolResult:
    df = ctx.pdf()
    meta = ctx.store.get(ctx.dataset_id)
    base = re.sub(r"[\\/:*?\"<>|\x00-\x1f]", "_", (p.filename or meta.name or "dataset").strip())[:60] or "dataset"
    ext = "xlsx" if p.format == "xlsx" else "csv"
    if base.lower().endswith(f".{ext}"):
        base = base[: -(len(ext) + 1)]
    exports_dir = Path(ctx.store.root) / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    target = exports_dir / f"{base}.{ext}"
    counter = 2
    while target.exists():
        target = exports_dir / f"{base} ({counter}).{ext}"
        counter += 1
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    if ext == "csv":
        df.to_csv(target, index=False, encoding="utf-8-sig")
    else:
        df.to_excel(target, index=False)
    return ToolResult(
        summary=f"exported {len(df)} rows and {df.shape[1]} columns to local {ext.upper()} file ({target.stat().st_size} bytes)",
        wire={
            "format": ext,
            "rows": int(len(df)),
            "columns": int(df.shape[1]),
            "filename": target.name,
            "exported_at": stamp,
            "local_only": True,
        },
        ui={"export_path": str(target), "export_format": ext},
    )
