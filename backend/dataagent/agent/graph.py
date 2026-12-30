from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from ..artifacts import ArtifactStore
from ..config import settings
from ..consent import ConsentError
from ..levels import normalize_base_level
from ..models import ChatTurn, ToolResult, tr
from ..privacy import AuditLog, PrivacyBroker, audit_payload_metrics
from ..profiling import build_digest
from ..store import DatasetStore
from ..suggestions import build_suggestions
from ..tools.registry import (
    L0_LOCAL_TOOLS,
    TOOLS,
    ToolContext,
    execute,
    local_only_receipt as _local_only_receipt,
    openai_tools,
)
from ..trace import TraceStore
from .llm import get_llm, is_external_endpoint, llm_recipient
from .prompts import build_system_prompt
from .r12 import provider_usage_eligible


class AgentState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    dataset_id: str
    run_id: str
    steps: int
    findings: list[str]
    artifacts: list[str]
    error: str | None


@dataclass
class RunContext:
    dataset_id: str
    store: DatasetStore
    artifacts: ArtifactStore
    broker: PrivacyBroker
    audit: AuditLog
    locale: str
    run_id: str = ""
    choices_offered: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    usage_complete: bool = True
    # Provider usage fields are tracked independently.  An initial 0 is not
    # evidence that a provider reported 0; only *_seen flags (set from a
    # provider-eligible response, including an explicit numeric zero) count.
    usage_provider_calls: int = 0
    usage_input_seen: bool = False
    usage_output_seen: bool = False
    usage_total_seen: bool = False
    usage_input_missing: bool = False
    usage_output_missing: bool = False
    usage_total_missing: bool = False
    usage_total_tokens: int = 0
    llm_calls: int = 0
    tool_calls: int = 0
    executed: list[dict[str, Any]] = field(default_factory=list)
    user_msg_chars: int = 0
    user_msg_sha256: str = ""
    digest_sha256: str = ""
    emit: Callable[[dict[str, Any]], None] = field(default=lambda _e: None)
    consent: Any = None
    recipient: str = ""
    external_api: bool = False
    disclosures: dict[str, dict[str, str]] = field(default_factory=dict)
    issued_previews: list[dict[str, Any]] = field(default_factory=list)
    tombstoned: set[str] = field(default_factory=set)
    consent_denied: bool = False
    consent_approved: int = 0
    # R10-05: groups discovered by the model in THIS run only; never persisted.
    enabled_tool_groups: set[str] = field(default_factory=set)
    # R12: optional per-run coordinator.  Direct legacy graph callers/tests
    # without a runtime keep the historical path; the HTTP chat entry point
    # always creates one.
    runtime: Any = None
    # R13-04: choices proposed during analysis are held until the final answer
    # passes the deterministic quality gate; failed/stale runs drop them.
    pending_choices: dict[str, Any] | None = None


RUNS: dict[str, RunContext] = {}
TRACE = TraceStore(settings.storage_dir / "traces")


def _sha(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _audit_columns(ctx: RunContext, args: dict[str, Any]) -> tuple[list[str], bool]:
    """Wire-aliased column names referenced by a tool call + PII hit flag."""
    keys = (
        "column", "columns", "group_by", "value_columns", "value_column", "features",
        "target", "x", "y", "color", "by", "category", "cols", "group", "value",
        "time_column", "date_column",
    )
    referenced: list[str] = []
    for key in keys:
        value = args.get(key)
        if isinstance(value, str):
            referenced.append(value)
        elif isinstance(value, (list, tuple)):
            referenced.extend(str(v) for v in value)
    try:
        profile = ctx.store.get_profile(ctx.dataset_id)
        pii = {c.name for c in profile.columns if c.is_pii}
    except Exception:  # noqa: BLE001
        pii = set()
    out: list[str] = []
    hit = False
    for name in referenced:
        real = ctx.broker.alias_map.to_real_name(str(name))
        if real in pii:
            hit = True
        wire = ctx.broker.alias_map.to_wire_name(real)
        if wire and wire not in out:
            out.append(wire)
    return out[:20], hit


def _executed_args(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Compact, model-visible summary of the arguments actually used."""
    out: dict[str, Any] = {}
    for key, value in (args or {}).items():
        if isinstance(value, (str, int, float, bool)) and value not in ("", None):
            out[key] = value[:120] if isinstance(value, str) else value
        elif isinstance(value, (list, tuple)) and len(value) <= 6:
            out[key] = [str(v)[:40] for v in value]
        if len(out) >= 4:
            break
    return out


def _error_code(result: ToolResult) -> str:
    if result.ok:
        return ""
    if result.error_code:
        return result.error_code
    text = result.error or ""
    if "budget exceeded" in text:
        return "budget_exceeded"
    if "PII" in text or "隐私" in text:
        return "privacy_blocked"
    if any(
        key in text
        for key in ("OFFSET", "分页", "禁止", "withheld", "仅允许", "只允许", "未提供", "高基数")
    ):
        return "policy_blocked"
    return "tool_error"


def _result_counts(payload: dict[str, Any]) -> tuple[int | None, int | None]:
    """Row counts for the audit/trace records (sql_query nests them under query_result)."""
    boxes: list[Any] = [payload]
    for key in ("query_result", "table", "result"):
        if isinstance(payload.get(key), dict):
            boxes.append(payload[key])
    rows_returned: int | None = None
    row_count: int | None = None
    for box in boxes:
        if not isinstance(box, dict):
            continue
        if rows_returned is None and isinstance(box.get("rows_returned"), int):
            rows_returned = box["rows_returned"]
        if row_count is None and isinstance(box.get("row_count"), int):
            row_count = box["row_count"]
    return rows_returned, row_count


def _executed_block(ctx: RunContext) -> str:
    lines = ["", "", "## 本轮已执行工具记录（系统生成）"]
    if ctx.executed:
        for i, rec in enumerate(ctx.executed[-16:], 1):
            arg_text = json.dumps(rec.get("args") or {}, ensure_ascii=False, default=str)
            status = "ok" if rec.get("ok") else f"error({rec.get('error_code') or 'tool_error'})"
            lines.append(f"{i}. {rec.get('name')}({arg_text}) -> {status}: {rec.get('summary', '')}")
    else:
        lines.append("（尚未执行任何工具：不得声称已做任何分析、清洗、建模或假设检验；需要时先调用工具。）")
    # Round-6: the budget is dynamic (settings-backed) instead of a fixed
    # "12 steps" sentence in the prompt.  A low-budget warning lets the agent
    # close the run with a conclusion instead of stopping mid-modelling.
    cap = settings.max_tool_calls
    used = ctx.tool_calls
    remain = max(0, cap - used)
    lines.append("")
    if ctx.locale != "en":
        lines.append(f"## 本轮预算（系统生成）\n工具调用上限 {cap} 次，已用 {used} 次，剩余 {remain} 次。")
        if remain <= 2:
            lines.append("预算仅剩 ≤2 次：停止开新分析（不要启动新模型或新长查询），用 offer_choices 收尾；未完成的关键检查在正文明确说明。")
    else:
        lines.append(f"## Budget this run (system-generated)\nTool-call cap {cap}, used {used}, left {remain}.")
        if remain <= 2:
            lines.append("<=2 calls left: stop starting new analyses (no new model or long query); close with offer_choices and state unfinished key checks explicitly.")
    return "\n".join(lines)


def _budget_payload(ctx: RunContext) -> dict[str, int]:
    """Per-call budget echo: lets the model stop guessing how many calls are left."""
    cap = settings.max_tool_calls
    used = ctx.tool_calls
    return {
        "tool_call_limit": cap,
        "tool_calls_used": used,
        "tool_calls_remaining": max(0, cap - used),
    }


def _emit(run_id: str, event: dict[str, Any]) -> None:
    ctx = RUNS.get(run_id)
    if ctx is not None:
        try:
            ctx.emit(event)
        except Exception:  # noqa: BLE001 - a broken stream must not kill the run
            pass


def _disclosure_block(ctx: RunContext, actual_recipient: str | None = None) -> str:
    """Dynamic policy context.  It explains the gate; it is not the gate."""
    level = ctx.broker.level
    active = []
    if ctx.consent is not None:
        for grant in ctx.consent.list_grants():
            if (
                grant.get("dataset_id") == ctx.dataset_id
                and (actual_recipient is None or grant.get("recipient") == actual_recipient)
                and grant.get("recipient") == ctx.recipient
            ):
                active.append(f"{grant.get('grant_id')}({grant.get('level')})")
    grants = ", ".join(active) if active else "无"
    return (
        "\n\n## 渐进式披露与用户授权（系统硬策略）\n"
        f"- 本轮常驻披露档位：{level}。L0=仅结构；L1=受控摘要（粗化）；L2=较精确统计摘要；"
        "L3=原始分类标签（非 PII）+掩码样本；L4=用户明确批准的精确字段原值。当前有效授权：" + grants + "。\n"
        "- 默认只能使用本地工具返回的受控摘要/聚合。仅当任务确实无法在摘要粒度完成时，才可调用 "
        "`request_data_access` 申请最小字段集、最小行范围、最短期档；调用只生成本地预览，是否批准由真实用户在模型之外决定。\n"
        "- 严禁 AI 自授权：不得把用户在本对话中的一句话当作批准，不得伪造 grant_id/批准状态，不得在未收到批准结果时声称已获授权。\n"
        "- 用户拒绝、超时或无本地授权通道时，不得重复申请相同权限，不得换工具/列组合/别名/编码把被拒字段算回来。"
        "请改用受控聚合、本地计算或匿名编码，并明确说明无法完成的结论及其局限。\n"
        "- L3/L4 预览一旦被批准，只有 `request_data_access` 的工具结果可携带该受控披露；不要把它向其他工具/接收方转发。"
        "授权撤销/过期/数据或接收方变化后，历史内容会被系统替换为撤回提示，必须停止引用并改用允许的替代分析。\n"
        "- 被遮蔽而仍存在的字段与硬策略永不披露字段是两回事：前者可按用户授权申请，后者即使申请也会被永久拒绝。\n"
    )


def _gate_model_messages(ctx: RunContext, raw: list[Any], actual_recipient: str | None = None) -> list[Any]:
    """Revalidate every elevated disclosure immediately before model egress.

    Revoked, expired, re-scoped, recipient-changed or content-drifted results
    are replaced with a safe tombstone.  The raw ToolMessage in state is never
    handed to the provider; this replacement is ephemeral and rechecked on
    every subsequent model turn.
    """
    out: list[Any] = []
    for msg in raw:
        if not isinstance(msg, ToolMessage):
            out.append(msg)
            continue
        info = ctx.disclosures.get(msg.tool_call_id)
        if info is None:
            out.append(msg)
            continue
        try:
            if ctx.consent is None:
                raise ConsentError("consent_unavailable", "没有授权管理器")
            version = ctx.store.version(ctx.dataset_id)
            ctx.consent.verify_export(
                token=info["token"],
                serialized=_text(msg.content),
                recipient=actual_recipient if actual_recipient is not None else ctx.recipient,
                dataset_id=ctx.dataset_id,
                version=version,
                run_id=ctx.run_id,
            )
            out.append(msg)
        except ConsentError as exc:
            tomb = ctx.consent.tombstone(exc.code) if ctx.consent is not None else (
                '{"disclosure_withdrawn": true, "reason_code": "' + exc.code + '"}'
            )
            out.append(msg.model_copy(update={"content": tomb}))
            if msg.tool_call_id not in ctx.tombstoned:
                ctx.tombstoned.add(msg.tool_call_id)
                _emit(ctx.run_id, {
                    "type": "consent_withdrawn",
                    "request_id": info.get("request_id"),
                    "grant_id": info.get("grant_id"),
                    "reason_code": exc.code,
                })
        except Exception:  # noqa: BLE001 - fail closed on any verification failure
            tomb = ctx.consent.tombstone("egress_verification_failed") if ctx.consent is not None else '{"disclosure_withdrawn": true}'
            out.append(msg.model_copy(update={"content": tomb}))
            if msg.tool_call_id not in ctx.tombstoned:
                ctx.tombstoned.add(msg.tool_call_id)
                _emit(ctx.run_id, {
                    "type": "consent_withdrawn",
                    "request_id": info.get("request_id"),
                    "grant_id": info.get("grant_id"),
                    "reason_code": "egress_verification_failed",
                })
    return out


def _usage_payload(ctx: RunContext) -> dict[str, Any]:
    base = ctx.broker.usage()
    provider_calls = int(getattr(ctx, "usage_provider_calls", 0) or 0)
    input_ok = bool(getattr(ctx, "usage_input_seen", False)) and not bool(getattr(ctx, "usage_input_missing", False))
    output_ok = bool(getattr(ctx, "usage_output_seen", False)) and not bool(getattr(ctx, "usage_output_missing", False))
    total_ok = bool(getattr(ctx, "usage_total_seen", False)) and not bool(getattr(ctx, "usage_total_missing", False))
    input_tokens = ctx.input_tokens if provider_calls and input_ok else None
    output_tokens = ctx.output_tokens if provider_calls and output_ok else None
    if provider_calls and total_ok:
        total_tokens: int | None = int(getattr(ctx, "usage_total_tokens", 0) or 0)
    elif input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    else:
        total_tokens = None
    missing_fields = []
    if input_tokens is None:
        missing_fields.append("input_tokens")
    if output_tokens is None:
        missing_fields.append("output_tokens")
    complete = bool(provider_calls and input_tokens is not None and output_tokens is not None
                    and not bool(getattr(ctx, "usage_total_missing", False)))
    # A complete report may legitimately contain zeros (an empty/zero-usage
    # response).  Completeness comes from field presence, never from total > 0.
    actual = complete
    if actual:
        source = "provider_reported_usage_metadata"
    elif provider_calls and (input_tokens is not None or output_tokens is not None or total_tokens is not None):
        source = "provider_reported_partial_not_actual"
    elif provider_calls:
        source = "provider_omitted"
    else:
        source = "local_char_proxy_not_provider"
    return {
        "estimated_tokens": base["estimated_tokens"],
        "calls": base["calls"],
        "chars": base["chars"],
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "actual": actual,
        "usage_source": source,
        "usage_complete": complete,
        "missing_fields": missing_fields,
        "llm_calls": ctx.llm_calls,
        "tool_calls": ctx.tool_calls,
    }


def _tool_message_content(payload: dict[str, Any], max_chars: int = 8000) -> str:
    """Keep tool messages valid JSON while bounding model-context size."""
    content = json.dumps(payload, ensure_ascii=False, default=str)
    if len(content) <= max_chars:
        return content

    metrics = {
        key: value
        for key, value in payload.items()
        if key != "summary" and isinstance(value, (str, int, float, bool, type(None)))
    }
    compact = {
        "summary": str(payload.get("summary") or "")[:1500],
        "truncated": True,
        "original_chars": len(content),
        "available_fields": list(payload.keys())[:40],
        "key_metrics": metrics,
    }
    content = json.dumps(compact, ensure_ascii=False, default=str)
    if len(content) <= max_chars:
        return content

    compact["key_metrics"] = {}
    compact["available_fields"] = list(payload.keys())[:20]
    compact["summary"] = compact["summary"][: max(128, max_chars - 1000)]
    return json.dumps(compact, ensure_ascii=False, default=str)


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))
        return "".join(parts)
    return "" if content is None else str(content)


async def agent_node(state: AgentState) -> dict[str, Any]:
    run_id = state["run_id"]
    ctx = RUNS[run_id]
    llm = get_llm()
    if llm is None:
        message = (
            "还没有配置模型 API。请在右上角「设置」里填写 OpenAI 兼容的 Base URL、模型名和 API Key，"
            "然后重新发送这条消息。"
            if ctx.locale != "en"
            else "No model API configured. Open Settings and fill in the OpenAI-compatible base URL, model and API key."
        )
        _emit(run_id, {"type": "error", "message": message})
        return {"messages": [AIMessage(content=message)], "error": "no_llm"}

    profile = ctx.store.get_profile(ctx.dataset_id)
    digest = build_digest(
        profile,
        ctx.broker.alias_map,
        # Legacy/alias level values must be canonicalized before digest
        # construction; otherwise raw top values can be emitted as if the
        # request were at a raw tier.
        level=normalize_base_level(ctx.broker.level),
        min_cell=ctx.broker.min_cell,
    )
    actual_recipient = llm_recipient()
    runtime = ctx.runtime
    base_system = build_system_prompt(digest, ctx.locale)
    if runtime is not None:
        compact_prompt = getattr(runtime, "base_system_prompt", None)
        if callable(compact_prompt):
            override = compact_prompt(digest, ctx.locale)
            if isinstance(override, str) and override:
                base_system = override
    system = (
        base_system
        + _disclosure_block(ctx, actual_recipient)
        + _executed_block(ctx)
    )
    if runtime is not None:
        system += runtime.system_context()
    digest_json = json.dumps(digest, ensure_ascii=False, default=str)
    ctx.digest_sha256 = _sha(digest_json)
    # Round-5 (BP0-6 / P-8): every model call is audited — including the
    # system prompt that carries the digest — by hash/length only, never text.
    ctx.audit.record(
        run_id=run_id,
        kind="digest",
        tool=None,
        payload=None,
        payload_text=system,
        tokens=ctx.broker.estimate_tokens(system),
        level=ctx.broker.level,
        extra={
            "digest_sha256": ctx.digest_sha256,
            "payload_type": "system_prompt",
            "system_prompt_chars": len(system),
            "executed_tool_names": [r.get("name") for r in ctx.executed[-16:]],
            "user_msg_chars": ctx.user_msg_chars,
            "user_msg_sha256": ctx.user_msg_sha256,
        },
    )
    # Single egress gate: ordinary tool results already passed the legacy
    # sanitizer in tools_node; elevated disclosures are re-verified here on
    # every provider call and replaced with a tombstone if no longer valid.
    safe_messages = _gate_model_messages(ctx, list(state.get("messages", [])), actual_recipient)
    messages = [SystemMessage(content=system), *safe_messages]

    over_budget = (
        state.get("steps", 0) >= settings.max_steps
        or ctx.tool_calls >= settings.max_tool_calls
    )
    tool_schemas: list[dict[str, Any]] = []
    if over_budget:
        messages.append(
            SystemMessage(
                content=(
                    "已达到本次分析的模型轮数或工具调用上限。不要再调用工具，直接用现有结果写出结论、局限和下一步建议。"
                    if ctx.locale != "en"
                    else "The model-round or tool-call budget was reached. Do not call tools; summarize findings, limitations and next steps."
                )
            )
        )
        model = llm
    else:
        base_tools = openai_tools(ctx.broker.level, ctx.enabled_tool_groups)
        tool_schemas = runtime.bind_tools(base_tools) if runtime is not None else base_tools
        model = llm.bind_tools(tool_schemas) if tool_schemas else llm

    attempt = None
    if runtime is not None:
        runtime._llm = llm
        attempt = runtime.begin_model_attempt(
            ctx, messages, tool_schemas, "analysis_or_general" if not runtime.simple else "simple"
        )

    chunks: list[Any] = []
    try:
        async for chunk in model.astream(messages):
            text = _text(chunk.content)
            # R10-01 (P-01): once a disclosure exists in this run the raw
            # stream could echo it.  Buffer instead; run_agent emits only the
            # egress-filtered final answer.
            if text and not ctx.disclosures and runtime is None:
                _emit(run_id, {"type": "token", "text": text})
            chunks.append(chunk)
    except Exception as exc:  # noqa: BLE001
        if runtime is not None and attempt is not None:
            runtime.end_model_attempt(ctx, attempt, llm, None, error=type(exc).__name__)
        _emit(run_id, {"type": "error", "message": f"模型调用失败：{type(exc).__name__}: {exc}"})
        return {"messages": [AIMessage(content=f"模型调用失败：{exc}")], "error": "llm_error"}

    if not chunks:
        if runtime is not None and attempt is not None:
            runtime.end_model_attempt(ctx, attempt, llm, None, error="empty_llm_response")
        return {"messages": [AIMessage(content="")], "error": "empty_llm_response"}

    full = chunks[0]
    for chunk in chunks[1:]:
        try:
            full = full + chunk
        except TypeError:
            break

    usage_meta = getattr(full, "usage_metadata", None)
    if not isinstance(usage_meta, dict):
        usage_meta = None
        for chunk in reversed(chunks):
            candidate = getattr(chunk, "usage_metadata", None)
            if isinstance(candidate, dict):
                usage_meta = candidate
                break
    if provider_usage_eligible(llm):
        # Keep partial usage partial: a provider response missing either side
        # (or reporting only total_tokens) must never make the run's aggregate
        # look like a complete actual bill.  The R12 ledger retains the raw
        # key presence/null distinction independently of these counters.
        ctx.usage_provider_calls += 1
        meta = usage_meta if isinstance(usage_meta, dict) else {}
        for key, attr, seen_attr, missing_attr in (
            ("input_tokens", "input_tokens", "usage_input_seen", "usage_input_missing"),
            ("output_tokens", "output_tokens", "usage_output_seen", "usage_output_missing"),
            ("total_tokens", "usage_total_tokens", "usage_total_seen", "usage_total_missing"),
        ):
            value = meta.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
                setattr(ctx, attr, getattr(ctx, attr) + int(value))
                setattr(ctx, seen_attr, True)
            else:
                setattr(ctx, missing_attr, True)
        ctx.usage_complete = bool(
            ctx.usage_input_seen and ctx.usage_output_seen
            and not ctx.usage_input_missing and not ctx.usage_output_missing
            and not ctx.usage_total_missing
        )
        if not meta:
            ctx.usage_input_missing = True
            ctx.usage_output_missing = True
            ctx.usage_total_missing = True
            ctx.usage_complete = False
    ctx.llm_calls += 1

    content = _text(getattr(full, "content", ""))
    tool_calls = getattr(full, "tool_calls", None) or []
    if runtime is not None and attempt is not None:
        runtime.end_model_attempt(ctx, attempt, llm, full, tool_calls=tool_calls)
    message = AIMessage(content=content, tool_calls=tool_calls)
    return {"messages": [message], "steps": state.get("steps", 0) + 1}


async def tools_node(state: AgentState) -> dict[str, Any]:
    run_id = state["run_id"]
    ctx = RUNS[run_id]
    last = state["messages"][-1]
    tool_ctx = ToolContext(
        dataset_id=ctx.dataset_id,
        store=ctx.store,
        artifacts=ctx.artifacts,
        broker=ctx.broker,
        locale=ctx.locale,
        run_id=run_id,
        consent=ctx.consent,
        recipient=llm_recipient(),
        external_api=is_external_endpoint(),
        emit=ctx.emit,
        enabled_groups=ctx.enabled_tool_groups,
    )

    messages: list[ToolMessage] = []
    artifact_ids: list[str] = []
    findings: list[str] = []
    runtime = ctx.runtime

    for call in getattr(last, "tool_calls", []) or []:
        name = call.get("name") or "unknown"
        args = call.get("args") or {}
        call_id = call.get("id") or name
        spec = TOOLS.get(name)
        title = (spec.title.get(ctx.locale) or spec.title.get("zh") or name) if spec else name
        # After any approved L3/L4 disclosure, the model may finish its answer
        # from the granted preview, but may not forward that content into any
        # other tool (which would re-expose it to tracing, SQL, or the network).
        blocked_forward = bool(ctx.disclosures)
        forwarded_args = {"_blocked": "elevated_disclosure_tool_blocked"} if blocked_forward else args
        if runtime is not None and not blocked_forward and runtime.is_meta_tool(name):
            # Legacy TRACE/executed projection shares the same broker scrub as
            # R12.  The raw in-memory args are still used to execute the meta
            # handler, which performs its own stricter field allowlist.
            forwarded_args = runtime.scrub_meta_args(name, args)
        # Contract-bound semantic exclusions are applied by trusted local code
        # immediately before execution.  The model cannot opt out with its
        # tool arguments; only the contracted metric receives this rule.
        if (
            runtime is not None
            and not blocked_forward
            and name == "compare_groups"
            and isinstance(forwarded_args, dict)
            and runtime.contract.get("kind") == "group_comparison"
            and runtime.contract.get("exclusions")
            and forwarded_args.get("value_column") == runtime.contract.get("metric")
        ):
            forwarded_args = {**forwarded_args, "exclude_values": list(runtime.contract.get("exclusions") or [])}
        # User decisions stored in project memory are enforced locally for
        # cleaning: "keep outliers" / "keep all rows" prevents a default
        # remove/clip or deduplication from silently dropping those records.
        if (
            runtime is not None
            and not blocked_forward
            and name == "clean_data"
            and isinstance(forwarded_args, dict)
            and getattr(runtime, "memory", None) is not None
        ):
            try:
                memory_dataset = runtime.dataset_id or ctx.dataset_id
                keep_outliers = runtime.memory.decision(memory_dataset, "keep_outliers")
                keep_all = runtime.memory.decision(memory_dataset, "keep_all_rows")
                if isinstance(keep_outliers, dict) and keep_outliers.get("value"):
                    if forwarded_args.get("outlier", "remove") in ("remove", "clip", None):
                        forwarded_args = {**forwarded_args, "outlier": "none"}
                if isinstance(keep_all, dict) and keep_all.get("value"):
                    forwarded_args = {**forwarded_args, "outlier": "none", "duplicates": False}
            except Exception:  # noqa: BLE001 - memory is advisory context, never a blocker
                pass
        _emit(
            run_id,
            {
                "type": "tool_start",
                "name": name,
                "title": title,
                "args": {} if blocked_forward else ctx.broker.sanitize(args),
            },
        )

        executed_here = False
        reuse_record: dict[str, str] | None = None
        reuse_hit = ""
        cache_key = ""
        if blocked_forward:
            # Count the refused attempt so a looping model cannot bypass the
            # invocation budget; the raw arguments are discarded, not logged.
            ctx.tool_calls += 1
            result = ToolResult(
                ok=False,
                error=(
                    "An elevated disclosure has already entered this run. Forwarding it to "
                    "any tool (including another disclosure request) is blocked; answer "
                    "directly from the approved preview. A follow-up request requires a new turn."
                ),
                error_code="elevated_disclosure_tool_blocked",
            )
        elif runtime is not None and (
            runtime.task_type == "clarification"
            or (runtime.simple and (runtime.is_meta_tool(name) or name not in runtime.effective_tool_names()))
        ):
            # Defense in depth: even if a model hallucinates tool calls for a
            # contract that binds no tools, nothing executes (including meta
            # tools such as profile proposals or skill loading).
            ctx.tool_calls += 1
            result = ToolResult(
                ok=False,
                error="This lightweight/clarification task contract binds no tools; no tool was executed.",
                error_code="tool_not_allowed_by_contract",
            )
        elif runtime is not None and name not in runtime.bound_tool_names:
            # The model may only invoke tools whose schemas were actually
            # attached to the request that produced this tool call.  This
            # rejects aliases, hallucinated names, compact-mode discovery
            # bypasses, and names discovered mid-request until the next bind.
            ctx.tool_calls += 1
            result = ToolResult(
                ok=False,
                error="Tool was not bound to the current model request; no execution occurred.",
                error_code="tool_not_bound_to_request",
            )
        elif (
            runtime is not None
            and not runtime.is_meta_tool(name)
            and name not in runtime.effective_tool_names()
        ):
            ctx.tool_calls += 1
            result = ToolResult(
                ok=False,
                error=(
                    "Tool is outside the authoritative level/authorization allowlist or the "
                    "current static skill contract; no execution or authority expansion occurred."
                ),
                error_code="tool_not_allowed_by_contract",
            )
        elif ctx.tool_calls >= settings.max_tool_calls:
            result = ToolResult(
                ok=False,
                error=f"tool invocation budget exceeded ({settings.max_tool_calls}); this call was not executed",
            )
        elif (
            runtime is not None
            and name == "compare_groups"
            and runtime.contract.get("kind") == "group_comparison"
            and isinstance(forwarded_args, dict)
            and (
                not (runtime.contract.get("metric") or runtime.contract.get("value_column"))
                or forwarded_args.get("value_column") != (
                    runtime.contract.get("metric") or runtime.contract.get("value_column")
                )
            )
        ):
            expected_metric = runtime.contract.get("metric") or runtime.contract.get("value_column")
            # The contract's primary metric is authoritative at execution time
            # as well as at the quality gate.  An unresolved contract metric
            # must clarify rather than execute an arbitrary column, and a
            # different metric must never be computed and rejected afterwards.
            ctx.tool_calls += 1
            result = ToolResult(
                ok=False,
                error=(
                    "compare_groups has no contracted primary metric."
                    if not expected_metric
                    else "compare_groups value_column does not match the contracted primary metric; no tool was executed."
                ),
                error_code=(
                    "contract_metric_unresolved" if not expected_metric else "contract_metric_mismatch"
                ),
            )
        elif runtime is not None and runtime.is_meta_tool(name):
            ctx.tool_calls += 1
            result = runtime.handle_meta_tool(name, args)
        elif runtime is not None:
            reuse_record, reuse_hit, cache_key = runtime.lookup_reuse(ctx, name, forwarded_args)
            if reuse_record is not None:
                # Reuse is limited to the same scoped sanitized read result:
                # no execution, no budget charge, no privilege side effect.
                if reuse_record.get("negative"):
                    result = ToolResult(
                        ok=False,
                        error=str(reuse_record.get("error") or "tool_error"),
                        error_code=str(reuse_record.get("error_code") or "deterministic_tool_error"),
                    )
                else:
                    result = ToolResult(ok=True)
            else:
                ctx.tool_calls += 1
                executed_here = True
                result = await execute(name, forwarded_args, tool_ctx)
        else:
            ctx.tool_calls += 1
            executed_here = True
            result = await execute(name, args, tool_ctx)
        if reuse_record is not None:
            try:
                reused_payload = json.loads(str(reuse_record.get("content") or ""))
            except (TypeError, ValueError):
                reused_payload = {}
            payload = dict(reused_payload) if isinstance(reused_payload, dict) else {}
            payload["_budget"] = _budget_payload(ctx)
            content = _tool_message_content(payload)
        elif result.ok and result.disclosure:
            # The exact preview the human approved is the only elevated
            # message sent.  Never append/rewrite it (hash binding would fail).
            content = str(result.disclosure["serialized"])
            try:
                payload = json.loads(content)
            except (TypeError, ValueError):
                payload = {}
        else:
            if ctx.broker.level in ("L0", "schema") and result.ok and name in L0_LOCAL_TOOLS:
                receipt = _local_only_receipt(name, result)
                payload = {**ctx.broker.wire_payload(ToolResult(ok=result.ok, summary="", wire=receipt)), "_budget": _budget_payload(ctx)}
            else:
                payload = {**ctx.broker.wire_payload(result), "_budget": _budget_payload(ctx)}
            content = _tool_message_content(payload)
        if runtime is not None:
            if executed_here:
                runtime.observe_tool(
                    ctx, name, forwarded_args, result, payload, content, call_id, cache_key=cache_key
                )
            elif reuse_record is not None:
                runtime.observe_reused(ctx, name, reuse_record, reuse_hit, cache_key, call_id)
        effective_level = (
            str(payload.get("disclosure_level"))
            if result.ok and result.disclosure and isinstance(payload, dict) and payload.get("disclosure_level")
            else ctx.broker.level
        )
        tokens = ctx.broker.estimate_tokens(content)
        result_hash = _sha(content)
        metrics = audit_payload_metrics(payload)
        columns_referenced, pii_hit = _audit_columns(ctx, forwarded_args)
        error_code = _error_code(result)
        if not result.ok and result.error_code in {
            "previously_denied", "user_denied", "timeout", "grant_revoked", "grant_expired",
            "no_local_ui_channel", "local_ui_unavailable", "permanent_hard_policy",
        }:
            ctx.consent_denied = True
        if result.ok and result.disclosure:
            ctx.consent_approved += 1
            ctx.disclosures[call_id] = {
                "token": str(result.disclosure["token"]),
                "request_id": str(result.disclosure.get("request_id") or ""),
                "grant_id": str(result.disclosure.get("grant_id") or ""),
            }
            ctx.issued_previews.append({
                "call_id": call_id,
                "serialized": content,
            })
        sql_hash = _sha(str(args.get("sql") or "")) if (name == "sql_query" and args.get("sql")) else ""
        rows_returned, row_count = _result_counts(payload)
        TRACE.append(
            ctx.dataset_id,
            tool=name,
            args=forwarded_args,
            ok=result.ok,
            summary=result.summary or (result.error or ""),
            run_id=run_id,
            result_sha256=result_hash,
            rows_returned=rows_returned,
            row_count=row_count,
            error_code=error_code,
        )
        extra: dict[str, Any] = {
            "digest_sha256": ctx.digest_sha256,
            "result_sha256": result_hash,
            "args_sha256": _sha(json.dumps(forwarded_args, ensure_ascii=False, sort_keys=True, default=str)),
            "sql_hash": sql_hash,
            "columns_referenced": columns_referenced,
            "pii_columns_hit": pii_hit,
            "value_cell_count": metrics["value_cell_count"],
            "data_value_touched": metrics["data_value_touched"],
            "rows_returned": rows_returned,
            "row_count": row_count,
            "error_code": error_code,
        }
        ctx.audit.record(
            run_id=run_id,
            kind="tool",
            tool=name,
            payload=payload,
            tokens=tokens,
            level=effective_level,
            extra={k: v for k, v in extra.items() if v is not None},
        )
        # Round-10 R10-02b (redteam R-01): the executed record, findings and
        # tool_end events are model/prompt facing.  Derive them from the
        # already broker-sanitized wire payload (value aliases + tier
        # coarsening), never from the raw tool summary.  For an approved
        # disclosure payload there is no summary field: use a neutral marker
        # instead of echoing any raw preview text.
        safe_summary = payload.get("summary") if isinstance(payload, dict) else None
        if not isinstance(safe_summary, str) or not safe_summary:
            if result.disclosure:
                safe_summary = "用户已批准的披露内容已返回"
            elif isinstance(payload, dict) and isinstance(payload.get("error"), str):
                safe_summary = payload["error"]
            elif result.ok:
                # Payload may be wholly suppressed (small sample); the free
                # text summary still goes through the same broker-strength
                # value-alias + tier coarsening before it is model-visible.
                safe_summary = ctx.broker._scrub_string(result.summary or "ok")
            else:
                safe_summary = ctx.broker._scrub_string(result.error or "failed")
        ctx.executed.append(
            {
                "name": name,
                "ok": result.ok,
                "args": _executed_args(name, forwarded_args),
                "summary": safe_summary[:140],
                "error_code": error_code or None,
            }
        )

        if result.ok and safe_summary:
            findings.append(f"{title}: {safe_summary}")
        _emit(
            run_id,
            {
                "type": "tool_end",
                "name": name,
                "title": title,
                "ok": result.ok,
                "summary": safe_summary,
                "tokens": tokens,
                "chart_id": (result.ui or {}).get("chart_id"),
            },
        )

        new_dataset = (result.ui or {}).get("new_dataset")
        if isinstance(new_dataset, dict):
            new_dataset_id = new_dataset.get("id")
            if isinstance(new_dataset_id, str) and new_dataset_id != ctx.dataset_id:
                ctx.dataset_id = new_dataset_id
                # Keep aliases stable for the whole model/tool batch: the model's
                # remaining calls were planned against the original dataset schema.
                tool_ctx.dataset_id = new_dataset_id
                tool_ctx._pdf = None
                tool_ctx._pldf = None
                tool_ctx.cache.clear()
                if runtime is not None:
                    runtime.on_dataset_changed(ctx)
            event: dict[str, Any] = {"type": "dataset_created", "dataset": new_dataset}
            clean_report = (result.ui or {}).get("clean_report")
            if isinstance(clean_report, dict):
                event["clean_report"] = clean_report
            _emit(run_id, event)

        choices = (result.ui or {}).get("choices")
        if isinstance(choices, dict) and result.ok:
            # Defer emission until the final answer exists and passes the
            # quality gate (run_agent).  A failed or stale run never shows them.
            ctx.pending_choices = choices

        for artifact_id in result.artifacts:
            artifact = ctx.artifacts.get(artifact_id)
            if artifact is not None:
                artifact_ids.append(artifact_id)
                _emit(run_id, {"type": "artifact", "artifact": artifact.model_dump()})

        messages.append(ToolMessage(content=content, tool_call_id=call_id, name=name))

    _emit(
        run_id,
        {
            "type": "usage",
            **_usage_payload(ctx),
        },
    )
    return {"messages": messages, "artifacts": artifact_ids, "findings": findings}


def route_after_agent(state: AgentState) -> str:
    last = state["messages"][-1]
    ctx = RUNS[state["run_id"]]
    if (
        getattr(last, "tool_calls", None)
        and state.get("steps", 0) < settings.max_steps
        and ctx.tool_calls < settings.max_tool_calls
    ):
        return "tools"
    return END


def build_graph():
    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tools_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route_after_agent, {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")
    return builder.compile()


GRAPH = build_graph()


def _build_run_messages(
    *,
    broker: PrivacyBroker,
    history: list[ChatTurn],
    message: str,
    dataset_id: str,
    consent: Any,
    store: Any = None,
) -> list[Any]:
    """Build model-visible history without replaying possibly-disclosed text.

    Approved elevated previews live only in the current run's graph state.
    Never replay assistant history once a grant has existed for this dataset:
    the client cannot prove which prior reply contained a disclosed value.
    A client-marked turn is rejected even when the manager has no grant history.
    """
    elevated_history = False
    try:
        if consent is not None:
            # T8-F2: a derived dataset inherits the disclosure history of every
            # ancestor.  Walk the store lineage with cycle protection; the
            # manager itself also knows the dataset index lineage when
            # available, so checking each node covers both paths.
            current: str | None = dataset_id
            seen: set[str] = set()
            while current and current not in seen:
                seen.add(current)
                if consent.has_disclosure_history(current):
                    elevated_history = True
                    break
                if store is None:
                    break
                parent = store.get(current).parent_id
                current = parent if parent else None
    except Exception:  # noqa: BLE001 - provenance unavailable => fail closed
        elevated_history = True
    messages: list[Any] = []
    for turn in history[-10:]:
        if turn.role == "assistant" and (turn.contains_disclosure or elevated_history):
            continue
        content = broker.scrub_user_text(turn.content)
        if not content.strip():
            continue
        messages.append(
            HumanMessage(content=content) if turn.role == "user" else AIMessage(content=content)
        )
    messages.append(HumanMessage(content=broker.scrub_user_text(message)))
    return messages


_RAW_VALUE_MASK = "[已披露原值已隐藏]"
# T8-F1: use ASCII identifier boundaries only.  Python's ``\w`` includes CJK,
# which previously hid numbers embedded in Chinese text ("原值为200275.5元").
# The pattern accepts thousands separators, trailing zeros, a decimal without
# an integer part and scientific notation; punctuation (including a following
# full stop) does not block a match.  R-T9-01: mathematical Unicode minus/plus
# signs (U+2212, fullwidth U+FF0D/U+FF0B and compatibility variants) are
# accepted and normalized to ASCII before any float/tolerance comparison.
# R-T9-03: generic hyphens/dashes U+2010-U+2015 are range connectors, not
# negative signs, so they must not be consumed as part of a numeric token.
_UNICODE_MINUS_SIGNS = "\u2212\uff0d\ufe63"
_UNICODE_PLUS_SIGNS = "\uff0b\ufe62"
_NUMERIC_SIGN_CLASS = "[" + re.escape("+-" + _UNICODE_MINUS_SIGNS + _UNICODE_PLUS_SIGNS) + "]"
_NUMERIC_SIGN_TRANSLATION = str.maketrans(
    {ord(char): "-" for char in _UNICODE_MINUS_SIGNS}
    | {ord(char): "+" for char in _UNICODE_PLUS_SIGNS}
)
_NUMERIC_TOKEN_RE = re.compile(
    _NUMERIC_SIGN_CLASS
    + r"?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[eE]"
    + _NUMERIC_SIGN_CLASS
    + r"?\d+)?"
)
_PLAIN_NUMERIC_RE = re.compile(
    "^"
    + _NUMERIC_SIGN_CLASS
    + r"?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE]"
    + _NUMERIC_SIGN_CLASS
    + r"?\d+)?$"
)


def _normalize_numeric_token(token: str) -> str:
    """Translate Unicode numeric signs and separators for numeric comparison."""
    return token.translate(_NUMERIC_SIGN_TRANSLATION).replace(",", "")


def _collect_disclosed_scalars(value: Any, strings: set[str], numbers: set[float]) -> None:
    """Collect raw scalar values from an approved L3/L4 preview payload."""
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        number = float(value)
        if number != number or number in (float("inf"), float("-inf")):
            return
        # T8-F1: every issued scalar is sensitive, including small integers
        # (7) and exact decimals (0.25).  Only values equal to an issued
        # scalar are redacted, so unrelated aggregate statistics survive.
        numbers.add(number)
        return
    if isinstance(value, str):
        text = value.strip()
        if len(text) >= 2:
            strings.add(text)
        if _PLAIN_NUMERIC_RE.fullmatch(text):
            # Numeric strings are identifiers too ("00123"): literal form is
            # redacted above.  Leading-zero integer identifiers are NOT
            # promoted to their integer value: masking a bare "123" count
            # because an issued code was "00123" would corrupt legitimate
            # aggregates.  Other numeric strings (decimals/codes) also get
            # their numeric form so "42001.0" / "4.2001e4" are covered.
            if not re.fullmatch(_NUMERIC_SIGN_CLASS + r"?0\d+", text):
                try:
                    number = float(_normalize_numeric_token(text))
                    if number == number and number not in (float("inf"), float("-inf")):
                        numbers.add(number)
                except ValueError:
                    pass
        return
    if isinstance(value, dict):
        for item in value.values():
            _collect_disclosed_scalars(item, strings, numbers)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_disclosed_scalars(item, strings, numbers)


def _disclosed_raw_values(previews: list[dict[str, Any]]) -> tuple[set[str], set[float]]:
    strings: set[str] = set()
    numbers: set[float] = set()
    for item in previews:
        try:
            payload = json.loads(item.get("serialized") or "")
        except (TypeError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        level = payload.get("disclosure_level")
        if level == "L4":
            rows = payload.get("rows")
            if isinstance(rows, list):
                for row in rows:
                    if isinstance(row, dict):
                        for key, value in row.items():
                            if key == "row_index":
                                continue
                            _collect_disclosed_scalars(value, strings, numbers)
        elif level == "L3":
            columns = payload.get("columns")
            if isinstance(columns, dict):
                for info in columns.values():
                    if not isinstance(info, dict):
                        continue
                    labels = info.get("labels")
                    if isinstance(labels, list):
                        for label in labels:
                            _collect_disclosed_scalars(label, strings, numbers)
    return strings, numbers


def _redact_disclosed_values(answer: str, previews: list[dict[str, Any]]) -> str:
    """R10-01/R-05: redact only raw values actually issued in this run."""
    strings, numbers = _disclosed_raw_values(previews)
    out = answer
    for raw in sorted(strings, key=len, reverse=True):
        if raw and raw in out:
            out = out.replace(raw, _RAW_VALUE_MASK)
    if numbers:
        def _replace(match: re.Match[str]) -> str:
            token = match.group(0)
            try:
                value = float(_normalize_numeric_token(token))
            except ValueError:
                return token
            for number in numbers:
                if abs(value - number) <= max(1e-9, abs(number) * 1e-9):
                    return _RAW_VALUE_MASK
            return token

        out = _NUMERIC_TOKEN_RE.sub(_replace, out)
    return out


def _gate_final_answer(ctx: RunContext, answer: str) -> str:
    """Final-answer egress gate for runs that disclosed raw values.

    The run is never allowed to emit raw disclosed values: if any issued
    grant no longer verifies (revoked/expired/version/recipient changed or
    preview mismatch), the whole answer is replaced by a tombstone.  Only
    when every disclosure still verifies do we redact the issued raw values
    that the model echoed verbatim/numerically.
    """
    if not ctx.disclosures and not ctx.issued_previews:
        return answer
    consent = ctx.consent
    actual_recipient = llm_recipient() or ctx.recipient
    for item in ctx.issued_previews:
        info = ctx.disclosures.get(item.get("call_id", ""))
        if not info:
            continue
        try:
            version = ctx.store.version(ctx.dataset_id)
            consent.verify_export(
                token=info["token"],
                serialized=item.get("serialized", ""),
                recipient=actual_recipient,
                dataset_id=ctx.dataset_id,
                version=version,
                run_id=ctx.run_id,
            )
        except ConsentError as exc:
            ctx.tombstoned.add(exc.code)
            ctx.emit({"type": "consent_withdrawn", "reason_code": exc.code})
            return consent.tombstone(exc.code)
        except Exception:  # noqa: BLE001 - fail closed
            ctx.tombstoned.add("egress_verification_failed")
            ctx.emit({"type": "consent_withdrawn", "reason_code": "egress_verification_failed"})
            return consent.tombstone("egress_verification_failed")
    return _redact_disclosed_values(answer, ctx.issued_previews)


async def run_agent(
    *,
    run_id: str,
    dataset_id: str,
    message: str,
    history: list[ChatTurn],
    store: DatasetStore,
    artifacts: ArtifactStore,
    broker: PrivacyBroker,
    audit: AuditLog,
    locale: str,
    emit: Callable[[dict[str, Any]], None],
    consent: Any = None,
    recipient: str = "",
    external_api: bool = False,
    runtime: Any = None,
    clarification: dict[str, Any] | None = None,
) -> None:
    ctx = RunContext(
        run_id=run_id,
        dataset_id=dataset_id,
        store=store,
        artifacts=artifacts,
        broker=broker,
        audit=audit,
        locale=locale,
        emit=emit,
        consent=consent,
        recipient=recipient,
        external_api=external_api,
        runtime=runtime,
    )
    RUNS[run_id] = ctx
    # Round-5 (P-8): user messages are never persisted in audit/trace; only
    # length and sha256 are recorded.
    ctx.user_msg_chars = len(message or "")
    ctx.user_msg_sha256 = _sha(message or "")

    messages = _build_run_messages(
        broker=broker,
        history=history,
        message=message,
        dataset_id=dataset_id,
        consent=consent,
        store=store,
    )

    answer = ""
    try:
        if runtime is not None:
            gate = runtime.preflight(ctx, message, clarification)
            if gate.get("needed"):
                request = gate.get("request") or {}
                emit({"type": "clarification", "clarification": request})
                answer = str(request.get("question") or "请确认分析口径。")
                emit(
                    {
                        "type": "done",
                        "message": answer,
                        "usage": _usage_payload(ctx),
                        "privacy_level": broker.level,
                        "consent_approved": 0,
                    }
                )
                return
            messages = runtime.build_context(ctx, message, messages)
        final: dict[str, Any] | None = None
        async for update in GRAPH.astream(
            {
                "messages": messages,
                "dataset_id": dataset_id,
                "run_id": run_id,
                "steps": 0,
                "findings": [],
                "artifacts": [],
            },
            config={"recursion_limit": max(20, settings.max_steps * 3 + 10)},
            stream_mode="updates",
        ):
            for node, value in update.items():
                if node == "agent" and isinstance(value, dict):
                    final = value

        if final:
            msgs = final.get("messages") or []
            if msgs:
                answer = _text(msgs[-1].content)
        if not answer.strip() and ctx.tool_calls >= settings.max_tool_calls:
            answer = (
                "本次分析已达到工具调用上限，但没有生成总结。请把问题拆成更小的一步再试。"
                if locale != "en"
                else "The tool budget was reached without a summary. Try a smaller question."
            )
        elif not answer.strip():
            answer = (
                "模型没有返回总结，请重试或换一种问法。"
                if locale != "en"
                else "The model returned no summary. Please retry or rephrase the request."
            )

        # R10-01 (P-01): final-answer egress gate.  Runs without disclosures
        # are unchanged; runs with disclosures never emit raw issued values
        # via token events, done, suggestions or the saved answer.
        if ctx.disclosures or ctx.issued_previews:
            answer = _gate_final_answer(ctx, answer)
            if runtime is None:
                emit({"type": "token", "text": answer})
        final_ok = True
        if runtime is not None:
            answer = await runtime.finalize_answer(ctx, answer, message, getattr(runtime, "_llm", None))
            emit({"type": "token", "text": answer})
            quality = runtime.quality if isinstance(getattr(runtime, "quality", None), dict) else {}
            final_ok = str(quality.get("final_status") or "") == "passed"

        def _safe_choice_text(value: Any) -> str:
            text_value = str(value or "")
            if ctx.disclosures or ctx.issued_previews:
                text_value = _gate_final_answer(ctx, text_value)
            return text_value

        # Show the model's offered choices only after the validated body, and
        # never for simple factual queries or failed/safe-stopped runs.
        simple_task = runtime is not None and getattr(runtime, "task_type", "") == "simple"
        if final_ok and not simple_task and ctx.pending_choices:
            pending = ctx.pending_choices
            options = []
            for item in (pending.get("options") or [])[:4]:
                if not isinstance(item, dict):
                    continue
                title = _safe_choice_text(item.get("title"))[:80]
                prompt_text = _safe_choice_text(item.get("prompt"))[:2000]
                description = _safe_choice_text(item.get("description"))[:240]
                if not title or not prompt_text:
                    continue
                options.append(
                    {
                        "letter": "ABCD"[len(options)],
                        "title": title,
                        "description": description,
                        "prompt": prompt_text,
                    }
                )
            memory = getattr(runtime, "memory", None) if runtime is not None else None
            if memory is not None and options:
                try:
                    options, _suppressed = memory.filter_choice_options(ctx.dataset_id, options)
                    for index, option in enumerate(options):
                        option["letter"] = "ABCD"[index]
                except Exception:  # noqa: BLE001 - memory is advisory
                    pass
            if len(options) >= 2:
                emit(
                    {
                        "type": "choices",
                        "choices": {
                            "question": _safe_choice_text(pending.get("question"))[:200]
                            or ("下一步想做什么？" if locale != "en" else "What should we do next?"),
                            "options": options[:4],
                        },
                    }
                )
                ctx.choices_offered = True
        ctx.pending_choices = None

        # Fallback suggestions only after a passed complex analysis.  They are
        # filtered by project memory so completed health checks / cleaning and
        # explicit keep-outlier decisions are not recommended again.
        if final_ok and not simple_task and not ctx.choices_offered and answer.strip():
            try:
                profile = ctx.store.get_profile(ctx.dataset_id)
                raw_proposals = [p.model_dump() for p in build_suggestions(profile, locale)]
                memory = getattr(runtime, "memory", None) if runtime is not None else None
                if memory is not None:
                    raw_proposals = memory.filter_suggestions(ctx.dataset_id, raw_proposals)
                options = []
                for index, proposal in enumerate(raw_proposals[:3]):
                    title = _safe_choice_text(tr(proposal.get("title"), locale))
                    steps_list = list(proposal.get("steps") or [])
                    steps = "\n".join(
                        f"{step_index + 1}. {step}"
                        for step_index, step in enumerate(steps_list)
                    )
                    if not title:
                        continue
                    if locale == "en":
                        prompt_text = (
                            f"Run this analysis plan: {title}\n\nSteps:\n{steps}\n\n"
                            "After each step, check the result and adapt."
                        )
                    else:
                        prompt_text = (
                            f"请执行分析方案：{title}\n\n步骤：\n{steps}\n\n"
                            "每完成一步后判断是否需要调整。"
                        )
                    options.append(
                        {
                            "letter": "ABCD"[index],
                            "title": title,
                            "description": _safe_choice_text(tr(proposal.get("rationale"), locale))[:200],
                            "prompt": prompt_text,
                        }
                    )
                if options:
                    emit(
                        {
                            "type": "choices",
                            "choices": {
                                "question": "下一步想做什么？"
                                if locale != "en"
                                else "What should we do next?",
                                "options": options,
                            },
                        }
                    )
            except Exception:  # noqa: BLE001 - choices are optional
                pass

        emit(
            {
                "type": "done",
                "message": answer,
                "usage": _usage_payload(ctx),
                "privacy_level": broker.level,
                "consent_approved": ctx.consent_approved,
            }
        )
    except Exception as exc:  # noqa: BLE001
        emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
    finally:
        if ctx.consent is not None:
            try:
                ctx.consent.record_run_outcome(
                    run_id=run_id,
                    had_refusal=ctx.consent_denied,
                    finished=bool(answer.strip()),
                    level=ctx.broker.level,
                    usage=_usage_payload(ctx),
                )
            except Exception:  # noqa: BLE001 - metrics must not mask the run outcome
                pass
        RUNS.pop(run_id, None)
        ctx.issued_previews.clear()
