from __future__ import annotations

import asyncio
import json

import pandas as pd
from langchain_core.messages import AIMessage

from dataagent.agent import graph
from dataagent.artifacts import ArtifactStore
from dataagent.config import settings
from dataagent.privacy import AuditLog, PrivacyBroker, build_alias_map
from dataagent.store import DatasetStore
from dataagent.trace import TraceStore


def _run_context(tmp_path, monkeypatch, *, max_tool_calls: int = 12):
    frame = pd.DataFrame({"feature": [1.0, 2.0, 3.0], "keep": ["a", "b", "c"]})
    store = DatasetStore(tmp_path / "datasets")
    meta = store.ingest_frame(frame, "graph test")
    profile = store.get_profile(meta.id, True)
    ctx = graph.RunContext(
        dataset_id=meta.id,
        store=store,
        artifacts=ArtifactStore(tmp_path / "artifacts"),
        broker=PrivacyBroker("aggregate", alias_map=build_alias_map(profile, "aggregate")),
        audit=AuditLog(tmp_path / "audit"),
        locale="zh",
    )
    run_id = "graph-test"
    monkeypatch.setitem(graph.RUNS, run_id, ctx)
    monkeypatch.setattr(graph, "TRACE", TraceStore(tmp_path / "traces"))
    monkeypatch.setattr(settings, "max_tool_calls", max_tool_calls)
    return run_id, ctx, frame


def test_same_agent_batch_uses_dataset_created_by_drop_columns(tmp_path, monkeypatch):
    run_id, ctx, original = _run_context(tmp_path, monkeypatch)
    source_id = ctx.dataset_id
    events: list[dict] = []
    ctx.emit = events.append
    calls = [
        {
            "name": "drop_columns",
            "args": {"columns": ["feature"]},
            "id": "drop-1",
            "type": "tool_call",
        },
        {
            "name": "describe_dataset",
            "args": {},
            "id": "describe-1",
            "type": "tool_call",
        },
    ]

    update = asyncio.run(
        graph.tools_node(
            {"run_id": run_id, "messages": [AIMessage(content="", tool_calls=calls)]}
        )
    )

    assert ctx.dataset_id != source_id
    assert list(ctx.store.load_pandas(ctx.dataset_id).columns) == ["keep"]
    assert len(ctx.store.load_pandas(ctx.dataset_id)) == len(original)
    assert ctx.store.load_pandas(source_id).equals(original)
    describe_event = next(
        event for event in events if event.get("type") == "tool_end" and event.get("name") == "describe_dataset"
    )
    assert "3 rows x 1 cols" in describe_event["summary"]
    assert len(update["messages"]) == 2
    assert ctx.tool_calls == 2


def test_aliases_remain_stable_for_tool_calls_queued_before_drop(tmp_path, monkeypatch):
    frame = pd.DataFrame(
        {
            "region": ["east", "west", "east"],
            "email": ["a@example.test", "b@example.test", "c@example.test"],
            "sales": [10.0, 20.0, 30.0],
        }
    )
    store = DatasetStore(tmp_path / "datasets")
    meta = store.ingest_frame(frame, "strict alias test")
    profile = store.get_profile(meta.id, True)
    ctx = graph.RunContext(
        dataset_id=meta.id,
        store=store,
        artifacts=ArtifactStore(tmp_path / "artifacts"),
        broker=PrivacyBroker("strict", alias_map=build_alias_map(profile, "strict")),
        audit=AuditLog(tmp_path / "audit"),
        locale="zh",
    )
    run_id = "strict-alias-test"
    events: list[dict] = []
    ctx.emit = events.append
    monkeypatch.setitem(graph.RUNS, run_id, ctx)
    monkeypatch.setattr(graph, "TRACE", TraceStore(tmp_path / "traces"))
    calls = [
        {
            "name": "drop_columns",
            "args": {"columns": ["f1"]},
            "id": "drop-region",
            "type": "tool_call",
        },
        {
            "name": "describe_column",
            "args": {"column": "f2"},
            "id": "describe-email",
            "type": "tool_call",
        },
    ]

    asyncio.run(
        graph.tools_node(
            {"run_id": run_id, "messages": [AIMessage(content="", tool_calls=calls)]}
        )
    )

    email_event = next(
        event for event in events if event.get("type") == "tool_end" and event.get("name") == "describe_column"
    )
    assert email_event["ok"] is True
    assert "PII column" in email_event["summary"]
    assert "sales: numeric" not in email_event["summary"]


def test_tool_call_budget_counts_individual_calls(tmp_path, monkeypatch):
    run_id, ctx, _ = _run_context(tmp_path, monkeypatch, max_tool_calls=1)
    events: list[dict] = []
    ctx.emit = events.append
    calls = [
        {
            "name": "describe_dataset",
            "args": {},
            "id": f"describe-{index}",
            "type": "tool_call",
        }
        for index in range(2)
    ]

    asyncio.run(
        graph.tools_node(
            {"run_id": run_id, "messages": [AIMessage(content="", tool_calls=calls)]}
        )
    )

    results = [event for event in events if event.get("type") == "tool_end"]
    assert len(results) == 2
    assert results[0]["ok"] is True
    assert results[1]["ok"] is False
    assert "budget exceeded" in results[1]["summary"]
    assert ctx.tool_calls == 1


def test_large_tool_result_is_bounded_valid_json():
    payload = {
        "summary": "large result",
        "rows": [{"value": "x" * 1000} for _ in range(20)],
    }

    content = graph._tool_message_content(payload)
    decoded = json.loads(content)

    assert len(content) <= 8000
    assert decoded["truncated"] is True
    assert decoded["summary"] == "large result"
    assert decoded["original_chars"] > len(content)
