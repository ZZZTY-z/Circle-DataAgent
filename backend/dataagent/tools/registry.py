from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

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
    cache: dict[str, Any] = field(default_factory=dict)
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
    {"describe_dataset", "describe_column", "quality_report", "preview_rows", "offer_choices"}
)


def openai_tools(level: str = "aggregate") -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for spec in TOOLS.values():
        if level == "schema" and spec.name not in SCHEMA_LEVEL_TOOLS:
            continue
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
    ]


async def execute(name: str, raw_args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    spec = TOOLS.get(name)
    if spec is None:
        return ToolResult(ok=False, error=f"unknown tool: {name}")
    # Defence in depth for the schema-level toolFilter: even if a caller tries
    # an unlisted tool directly, schema mode only executes structure-level tools.
    if ctx.broker.level == "schema" and name not in SCHEMA_LEVEL_TOOLS:
        return ToolResult(
            ok=False,
            error=f"隐私级别 schema 下未提供该工具：{name}（仅允许结构级工具）",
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
        if inspect.iscoroutinefunction(spec.fn):
            result = await spec.fn(ctx, parsed)
        else:
            result = await asyncio.to_thread(spec.fn, ctx, parsed)
        return result
    except Exception as exc:  # noqa: BLE001 - tool errors are data, not crashes
        message = str(exc).strip().splitlines()[0][:300] if str(exc).strip() else type(exc).__name__
        return ToolResult(ok=False, error=f"{type(exc).__name__}: {message}")


__all__ = ["TOOLS", "ToolContext", "ToolDef", "catalog", "execute", "openai_tools", "settings", "tool"]
