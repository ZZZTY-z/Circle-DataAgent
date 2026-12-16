from __future__ import annotations

import json
import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from ..artifacts import ArtifactStore
from ..config import settings
from ..models import ChatTurn, ToolResult, tr
from ..privacy import AuditLog, PrivacyBroker, audit_payload_metrics
from ..profiling import build_digest
from ..store import DatasetStore
from ..suggestions import build_suggestions
from ..tools.registry import TOOLS, ToolContext, execute, openai_tools
from ..trace import TraceStore
from .llm import get_llm
from .prompts import build_system_prompt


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
    choices_offered: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    tool_calls: int = 0
    executed: list[dict[str, Any]] = field(default_factory=list)
    user_msg_chars: int = 0
    user_msg_sha256: str = ""
    digest_sha256: str = ""
    emit: Callable[[dict[str, Any]], None] = field(default=lambda _e: None)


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


def _usage_payload(ctx: RunContext) -> dict[str, Any]:
    base = ctx.broker.usage()
    total = ctx.input_tokens + ctx.output_tokens
    return {
        "estimated_tokens": base["estimated_tokens"],
        "calls": base["calls"],
        "chars": base["chars"],
        "input_tokens": ctx.input_tokens,
        "output_tokens": ctx.output_tokens,
        "total_tokens": total if total > 0 else base["estimated_tokens"],
        "actual": total > 0,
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
        level=ctx.broker.level,
        min_cell=ctx.broker.min_cell,
    )
    system = build_system_prompt(digest, ctx.locale) + _executed_block(ctx)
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
    messages = [SystemMessage(content=system), *state.get("messages", [])]

    over_budget = (
        state.get("steps", 0) >= settings.max_steps
        or ctx.tool_calls >= settings.max_tool_calls
    )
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
        model = llm.bind_tools(openai_tools(ctx.broker.level))

    chunks: list[Any] = []
    try:
        async for chunk in model.astream(messages):
            text = _text(chunk.content)
            if text:
                _emit(run_id, {"type": "token", "text": text})
            chunks.append(chunk)
    except Exception as exc:  # noqa: BLE001
        _emit(run_id, {"type": "error", "message": f"模型调用失败：{type(exc).__name__}: {exc}"})
        return {"messages": [AIMessage(content=f"模型调用失败：{exc}")], "error": "llm_error"}

    if not chunks:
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
    if usage_meta:
        ctx.input_tokens += int(usage_meta.get("input_tokens") or 0)
        ctx.output_tokens += int(usage_meta.get("output_tokens") or 0)
    ctx.llm_calls += 1

    content = _text(getattr(full, "content", ""))
    tool_calls = getattr(full, "tool_calls", None) or []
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
    )

    messages: list[ToolMessage] = []
    artifact_ids: list[str] = []
    findings: list[str] = []

    for call in getattr(last, "tool_calls", []) or []:
        name = call.get("name") or "unknown"
        args = call.get("args") or {}
        spec = TOOLS.get(name)
        title = (spec.title.get(ctx.locale) or spec.title.get("zh") or name) if spec else name
        _emit(
            run_id,
            {
                "type": "tool_start",
                "name": name,
                "title": title,
                "args": ctx.broker.sanitize(args),
            },
        )

        if ctx.tool_calls >= settings.max_tool_calls:
            result = ToolResult(
                ok=False,
                error=f"tool invocation budget exceeded ({settings.max_tool_calls}); this call was not executed",
            )
        else:
            ctx.tool_calls += 1
            result = await execute(name, args, tool_ctx)
        payload = {**ctx.broker.wire_payload(result), "_budget": _budget_payload(ctx)}
        content = _tool_message_content(payload)
        tokens = ctx.broker.estimate_tokens(content)
        result_hash = _sha(content)
        metrics = audit_payload_metrics(payload)
        columns_referenced, pii_hit = _audit_columns(ctx, args)
        error_code = _error_code(result)
        sql_hash = _sha(str(args.get("sql") or "")) if (name == "sql_query" and args.get("sql")) else ""
        rows_returned, row_count = _result_counts(payload)
        TRACE.append(
            ctx.dataset_id,
            tool=name,
            args=args,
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
            "args_sha256": _sha(json.dumps(args, ensure_ascii=False, sort_keys=True, default=str)),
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
            level=ctx.broker.level,
            extra={k: v for k, v in extra.items() if v is not None},
        )
        ctx.executed.append(
            {
                "name": name,
                "ok": result.ok,
                "args": _executed_args(name, args),
                "summary": (ctx.broker.alias_map.scrub_text(result.summary) if result.ok else (result.error or "failed"))[:140],
                "error_code": error_code or None,
            }
        )

        if result.ok:
            summary = ctx.broker.alias_map.scrub_text(result.summary)
            if summary:
                findings.append(f"{title}: {summary}")
        _emit(
            run_id,
            {
                "type": "tool_end",
                "name": name,
                "title": title,
                "ok": result.ok,
                "summary": ctx.broker.alias_map.scrub_text(result.summary) if result.ok else (result.error or "failed"),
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
            event: dict[str, Any] = {"type": "dataset_created", "dataset": new_dataset}
            clean_report = (result.ui or {}).get("clean_report")
            if isinstance(clean_report, dict):
                event["clean_report"] = clean_report
            _emit(run_id, event)

        choices = (result.ui or {}).get("choices")
        if isinstance(choices, dict):
            ctx.choices_offered = True
            _emit(run_id, {"type": "choices", "choices": choices})

        for artifact_id in result.artifacts:
            artifact = ctx.artifacts.get(artifact_id)
            if artifact is not None:
                artifact_ids.append(artifact_id)
                _emit(run_id, {"type": "artifact", "artifact": artifact.model_dump()})

        messages.append(ToolMessage(content=content, tool_call_id=call.get("id", name), name=name))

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
) -> None:
    ctx = RunContext(
        dataset_id=dataset_id,
        store=store,
        artifacts=artifacts,
        broker=broker,
        audit=audit,
        locale=locale,
        emit=emit,
    )
    RUNS[run_id] = ctx
    # Round-5 (P-8): user messages are never persisted in audit/trace; only
    # length and sha256 are recorded.
    ctx.user_msg_chars = len(message or "")
    ctx.user_msg_sha256 = _sha(message or "")

    messages: list[Any] = []
    for turn in history[-10:]:
        content = broker.scrub_user_text(turn.content)
        if not content.strip():
            continue
        messages.append(
            HumanMessage(content=content) if turn.role == "user" else AIMessage(content=content)
        )
    messages.append(HumanMessage(content=broker.scrub_user_text(message)))

    try:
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

        answer = ""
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

        if not ctx.choices_offered and answer.strip():
            try:
                profile = ctx.store.get_profile(ctx.dataset_id)
                proposals = build_suggestions(profile, locale)[:3]
                options = []
                for index, proposal in enumerate(proposals):
                    title = tr(proposal.title, locale)
                    steps = "\n".join(
                        f"{step_index + 1}. {step}"
                        for step_index, step in enumerate(proposal.steps)
                    )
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
                            "description": tr(proposal.rationale, locale)[:160],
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
            }
        )
    except Exception as exc:  # noqa: BLE001
        emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
    finally:
        RUNS.pop(run_id, None)
