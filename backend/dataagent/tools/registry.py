from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Iterable

import pandas as pd
import polars as pl
from pydantic import BaseModel, ValidationError

from ..artifacts import ArtifactStore
from ..config import settings
from ..models import DatasetProfile, ToolResult
from ..privacy import AliasMap, PrivacyBroker
from ..store import DatasetStore


@dataclass
class ToolContext:
    dataset_id: str
    store: DatasetStore
    artifacts: ArtifactStore
    broker: PrivacyBroker
    locale: str = "zh"
    run_id: str = ""
    consent: Any = None
    recipient: str = ""
    external_api: bool = False
    emit: Any = None
    cache: dict[str, Any] = field(default_factory=dict)
    # R10-05: run-local set of discovered tool groups (never persisted/cached
    # across runs).  Mutated by discover_tools inside the same run.
    enabled_groups: set[str] = field(default_factory=set)
    _pdf: pd.DataFrame | None = None
    _pldf: pl.DataFrame | None = None

    def pdf(self) -> pd.DataFrame:
        if self._pdf is None:
            self._pdf = self.store.load_pandas(self.dataset_id)
        return self._pdf

    def pldf(self) -> pl.DataFrame:
        if self._pldf is None:
            self._pldf = self.store.load_polars(self.dataset_id)
        return self._pldf

    def profile(self) -> DatasetProfile:
        return self.store.get_profile(self.dataset_id)

    def real(self, name: str) -> str:
        return self.broker.alias_map.to_real_name(name)

    @property
    def alias_map(self) -> AliasMap:
        return self.broker.alias_map


@dataclass
class ToolDef:
    name: str
    category: str
    title: dict[str, str]
    description: str
    params: type[BaseModel]
    fn: Callable
    cost: str = "low"
    column_fields: tuple[str, ...] = ()
    produces: tuple[str, ...] = ()


TOOLS: dict[str, ToolDef] = {}


def tool(
    name: str,
    *,
    category: str,
    title_zh: str,
    title_en: str,
    description: str,
    params: type[BaseModel],
    cost: str = "low",
    column_fields: tuple[str, ...] = (),
    produces: tuple[str, ...] = (),
):
    def decorator(fn: Callable):
        TOOLS[name] = ToolDef(
            name=name,
            category=category,
            title={"zh": title_zh, "en": title_en},
            description=description,
            params=params,
            fn=fn,
            cost=cost,
            column_fields=column_fields,
            produces=produces,
        )
        return fn

    return decorator


def _flatten_schema(node: Any, defs: dict[str, Any]) -> Any:
    if isinstance(node, dict):
        if "$ref" in node:
            key = str(node["$ref"]).split("/")[-1]
            return _flatten_schema(defs.get(key, {}), defs)
        return {
            k: _flatten_schema(v, defs)
            for k, v in node.items()
            if k not in ("$defs", "title", "definitions")
        }
    if isinstance(node, list):
        return [_flatten_schema(item, defs) for item in node]
    return node


# Round-5 (P-3/P-4 static, schema-level toolFilter): under privacy_level
# "schema" only structure-only tools are offered to the model; every
# statistics / chart / model / SQL tool is removed from the tool list.
SCHEMA_LEVEL_TOOLS = frozenset(
    {"describe_dataset", "describe_column", "preview_rows", "offer_choices", "request_data_access"}
)

# R14 P0: local computation/processing is a separate permission from model
# data disclosure.  These tools may run locally and produce local artifacts
# while the disclosure tier stays L0; the model only receives a structural
# receipt (see graph local-only wire reduction), never data values/statistics.
L0_LOCAL_TOOLS = frozenset(
    {
        "clean_data", "drop_columns", "filter_rows", "select_columns",
        "rename_columns", "sort_rows", "compute_column", "cast_types",
        "bin_column", "join_datasets", "pivot_table", "export_dataset",
        "aggregate", "plot_histogram", "plot_box", "plot_scatter",
        "plot_line", "plot_missing", "plot_categorical", "plot_grouped_means",
        "plot_qq", "plot_residual",
    }
)


_L0_LOCAL_RECEIPT_KEYS = frozenset(
    {
        "new_dataset_id", "new_dataset_name", "reused_existing", "original_unchanged",
        "rows", "rows_before", "rows_after", "columns_before", "columns_after",
        "columns", "kept_rows", "total_rows", "condition_count", "filter_logic",
        "removed_columns", "selected_columns", "sort_columns", "renamed_count",
        "converted_columns", "new_column", "column", "bins", "joined_rows",
        "left_rows", "how", "format", "filename", "exported_at", "local_only",
        "status", "chart_id",
    }
)


def local_only_receipt(name: str, result: ToolResult) -> dict[str, Any]:
    """Structural receipt for local-only execution at L0/schema.

    Local artifacts/charts stay available in the UI; the model receives only
    counts, identifiers and status — never data values or statistics.
    """
    wire = result.wire if isinstance(result.wire, dict) else {}
    safe: dict[str, Any] = {k: wire.get(k) for k in _L0_LOCAL_RECEIPT_KEYS if k in wire}
    safe["tool"] = name
    safe["local_only"] = True
    safe["disclosure_level"] = "L0"
    if "new_dataset_id" in safe:
        rows = safe.get("rows_after", safe.get("rows"))
        safe["summary"] = (
            f"local dataset saved: {safe.get('new_dataset_name', '')} ({rows} rows); "
            "detailed contents remain local in the UI"
        )
    else:
        safe["summary"] = (
            f"local computation completed by {name}; detailed results remain local in the UI"
        )
    return safe


def level_tool_allowed(name: str, level: str) -> bool:
    """Whether a tool may be bound/executed at a standing disclosure level."""
    if name in MODEL_BLOCKED_TOOLS:
        return False
    if level in ("schema", "L0"):
        return name in SCHEMA_LEVEL_TOOLS or name in L0_LOCAL_TOOLS
    return True

# Free-form SQL is an expression language, so a model can reconstruct raw
# numeric values with GROUP BY/range/equality-count probes and can select
# hard-protected strings through MIN/MAX even when direct projections are
# blocked.  No stable keyword filter can enforce "no row-level values"; keep
# SQL out of the model's tool boundary entirely.  Internal callers may still
# import ``sql_query`` directly, but model dispatch must never reach it.
MODEL_BLOCKED_TOOLS = frozenset({"sql_query"})

# Round-10 on-demand tool loading: the first request only carries a small core
# (basic read/quality/clean/aggregate/describe/disclosure/choices) plus the
# meta tool discover_tools.  Chart/model/hypothesis/optimization/extra-data
# schemas are bound only after the model asks for that group in this run.
TOOL_GROUP_CATEGORIES = ("data", "chart", "hypothesis", "model", "optimization")
CORE_TOOLS = frozenset(
    {
        "describe_dataset",
        "describe_column",
        "quality_report",
        "clean_data",
        "aggregate",
        "preview_rows",
        "offer_choices",
        "request_data_access",
        "discover_tools",
    }
)
GROUP_TITLES = {
    "data": {"zh": "数据读取与清洗（含 drop_columns）", "en": "Data access & cleaning (incl. drop_columns)"},
    "chart": {"zh": "绘图与可视化（33 个 plot_*）", "en": "Charts & visualisation (33 plot_* tools)"},
    "hypothesis": {"zh": "统计检验、相关、分布、时间漂移、bootstrap", "en": "Tests, correlation, distribution, drift, bootstrap"},
    "model": {"zh": "回归/树/森林/MLP/聚类/时序/模型比较", "en": "Regression, trees, forest, MLP, clustering, timeseries, comparison"},
    "optimization": {"zh": "方案组合优化", "en": "Portfolio selection optimization"},
}


def _model_allowed(name: str, level: str) -> bool:
    return level_tool_allowed(name, level)


def group_tool_names(group: str) -> list[str]:
    """Registered, model-callable tools belonging to a discoverable group."""
    if group not in TOOL_GROUP_CATEGORIES:
        return []
    return [
        name
        for name, spec in TOOLS.items()
        if spec.category == group and name not in MODEL_BLOCKED_TOOLS
    ]


def _tool_names_for(level: str, enabled_groups: Iterable[str] | None) -> list[str]:
    if level in ("schema", "L0"):
        return [
            name
            for name in TOOLS
            if (name in SCHEMA_LEVEL_TOOLS or name in L0_LOCAL_TOOLS)
            and name not in MODEL_BLOCKED_TOOLS
        ]
    if enabled_groups is None:
        return [name for name in TOOLS if _model_allowed(name, level)]
    allowed = set(CORE_TOOLS)
    for group in enabled_groups or ():
        allowed.update(group_tool_names(group))
    return [
        name for name in TOOLS if name in allowed and _model_allowed(name, level)
    ]


def openai_tools(
    level: str = "aggregate", enabled_groups: Iterable[str] | None = None
) -> list[dict[str, Any]]:
    """Bind tool schemas for a model round.

    ``enabled_groups=None`` keeps the legacy full binding for old callers.
    The graph passes its run-local enabled set explicitly.  L0/schema always
    keeps the original five structure-only tools regardless of the set.
    """
    out: list[dict[str, Any]] = []
    for name in _tool_names_for(level, enabled_groups):
        spec = TOOLS[name]
        schema = spec.params.model_json_schema()
        defs = schema.get("$defs", {})
        schema = _flatten_schema(schema, defs)
        schema.pop("title", None)
        out.append(
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": schema,
                },
            }
        )
    return out


class DiscoverParams(BaseModel):
    categories: list[str] | None = None
    query: str | None = None


@tool(
    "discover_tools",
    category="meta",
    title_zh="按需加载工具组",
    title_en="Discover and load tool groups",
    description=(
        "Load fuller schemas for tool groups not in the first-round tool list. "
        "Call with categories=['chart'] (or 'hypothesis','model','optimization','data') "
        "or a short query; enabled groups appear as callable tools from the next model round. "
        "Choice of categories is validated in code."
    ),
    params=DiscoverParams,
    cost="low",
    produces=(),
)
async def discover_tools(ctx: ToolContext, p: DiscoverParams) -> ToolResult:
    """Small catalog + run-local enabling; never a cross-run cache."""
    level = ctx.broker.level
    if level in ("schema", "L0"):
        return ToolResult(ok=False, error="当前档位不提供工具发现", error_code="disclosure_level_denied")
    enabled = ctx.enabled_groups
    newly: list[str] = []
    invalid: list[str] = []
    for raw in p.categories or []:
        group = str(raw).strip().lower()
        if group in TOOL_GROUP_CATEGORIES:
            if group not in enabled:
                enabled.add(group)
                newly.append(group)
        else:
            invalid.append(str(raw))
    query = (p.query or "").strip().lower()
    matches: list[dict[str, Any]] = []
    if query:
        for name, spec in TOOLS.items():
            if spec.category not in TOOL_GROUP_CATEGORIES or name in MODEL_BLOCKED_TOOLS:
                continue
            hay = f"{name} {spec.title.get('zh', '')} {spec.title.get('en', '')} {spec.description}".lower()
            if query in hay:
                matches.append({"name": name, "category": spec.category, "title": spec.title.get(ctx.locale) or spec.title.get("zh") or name})
                if spec.category not in enabled:
                    enabled.add(spec.category)
                    newly.append(spec.category)
        matches = matches[:40]
    groups: list[dict[str, Any]] = []
    for group in TOOL_GROUP_CATEGORIES:
        names = group_tool_names(group)
        entry: dict[str, Any] = {
            "group": group,
            "title": GROUP_TITLES[group].get(ctx.locale) or GROUP_TITLES[group]["zh"],
            "count": len(names),
            "enabled": group in enabled,
        }
        if group in newly:
            entry["tools"] = names
        groups.append(entry)
    wire: dict[str, Any] = {
        "groups": groups,
        "enabled_groups": sorted(enabled),
        "newly_enabled": sorted(set(newly)),
        "loaded_this_round": bool(newly),
        "note": "已启用组的完整 schema 会从下一轮模型调用起出现在工具列表中；可连续发现其它组。",
    }
    if invalid:
        wire["unknown_categories"] = invalid
    if query:
        wire["query"] = query
        wire["matches"] = matches
    summary = (
        f"discover_tools: enabled={sorted(enabled) or 'none'}; newly={sorted(set(newly)) or 'none'}; "
        f"groups={','.join(f'{g}({len(group_tool_names(g))})' for g in TOOL_GROUP_CATEGORIES)}"
    )
    return ToolResult(summary=summary, wire=wire)


def catalog(locale: str = "zh") -> list[dict[str, Any]]:
    return [
        {
            "name": spec.name,
            "category": spec.category,
            "title": spec.title.get(locale) or spec.title.get("zh") or spec.name,
            "description": spec.description,
            "cost": spec.cost,
            "column_fields": list(spec.column_fields),
        }
        for spec in TOOLS.values()
        if spec.name not in MODEL_BLOCKED_TOOLS
    ]


async def execute(name: str, raw_args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    spec = TOOLS.get(name)
    if spec is None:
        return ToolResult(ok=False, error=f"unknown tool: {name}")
    if name in MODEL_BLOCKED_TOOLS:
        return ToolResult(
            ok=False,
            error=(
                f"隐私边界：模型不可调用 {name}；自由 SQL 可能重建行级值或读取受保护字段。"
                "请改用受控的 describe_dataset/describe_column/aggregate 等摘要工具。"
            ),
            error_code="disclosure_level_denied",
            )
    # Defence in depth for the L0/schema toolFilter: only structure tools and
    # the explicit local-compute allowlist execute; all other tools fail closed.
    if ctx.broker.level in ("schema", "L0") and not (
        name in SCHEMA_LEVEL_TOOLS or name in L0_LOCAL_TOOLS
    ):
        return ToolResult(
            ok=False,
            error=f"隐私级别 L0 下未提供该工具：{name}（仅允许结构级工具与本地计算/出图工具）",
            error_code="disclosure_level_denied",
        )

    if not isinstance(raw_args, dict):
        return ToolResult(ok=False, error="invalid arguments: expected an object")

    args = dict(raw_args or {})
    for field_name in spec.column_fields:
        value = args.get(field_name)
        if isinstance(value, str):
            args[field_name] = ctx.real(value)
        elif isinstance(value, list):
            args[field_name] = [ctx.real(str(v)) for v in value]

    try:
        parsed = spec.params.model_validate(args)
    except ValidationError as exc:
        detail = "; ".join(
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()[:4]
        )
        return ToolResult(ok=False, error=f"invalid arguments: {detail}")

    try:
        # Install categorical-label aliases once, at the execution boundary.
        # This is fail-closed for standing tiers even if an individual tool
        # forgets to anonymise a group name in its hand-built summary.
        if ctx.broker.level not in ("schema", "L0"):
            # R12-R4/P-06: re-check the bound dataset version on every call.
            # A derived/cleaned/patch dataset has a new id/version; rebuild
            # its structural and label aliases instead of latching the first
            # snapshot's table for the rest of the process/conversation.
            try:
                version = ctx.store.version(ctx.dataset_id)
            except Exception:  # noqa: BLE001 - direct unit-test contexts
                version = ""
            profile = None
            try:
                profile = ctx.profile()
            except Exception:  # noqa: BLE001
                pass
            try:
                ctx.broker.install_label_aliases(
                    ctx.pdf(), dataset_id=ctx.dataset_id, version=version, profile=profile
                )
            except TypeError:
                # Third-party/test broker objects implementing the old
                # single-argument protocol still receive the safe fresh frame.
                ctx.broker.install_label_aliases(ctx.pdf())
        if inspect.iscoroutinefunction(spec.fn):
            result = await spec.fn(ctx, parsed)
        else:
            result = await asyncio.to_thread(spec.fn, ctx, parsed)
        if (
            result.ok
            and ctx.broker.level in ("schema", "L0")
            and name in L0_LOCAL_TOOLS
        ):
            receipt = local_only_receipt(name, result)
            result = result.model_copy(update={"wire": receipt, "summary": str(receipt.get("summary") or "")})
        return result
    except Exception as exc:  # noqa: BLE001 - tool errors are data, not crashes
        message = str(exc).strip().splitlines()[0][:300] if str(exc).strip() else type(exc).__name__
        return ToolResult(ok=False, error=f"{type(exc).__name__}: {message}")


__all__ = ["TOOLS", "ToolContext", "ToolDef", "catalog", "execute", "openai_tools", "settings", "tool"]
