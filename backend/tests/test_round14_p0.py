"""R14 P0 regressions: L0 local-compute boundary and memory-filtered AI choices."""
from __future__ import annotations

import asyncio
import json

import pandas as pd
from langchain_core.messages import AIMessage

from dataagent.agent import graph
from dataagent.artifacts import ArtifactStore
from dataagent.memory import ProjectMemoryStore
from dataagent.privacy import AuditLog, PrivacyBroker, build_alias_map
from dataagent.store import DatasetStore
from dataagent.tools import registry
from dataagent.tools.registry import ToolContext, execute, openai_tools
from dataagent.trace import TraceStore


def _l0_ctx(tmp_path) -> ToolContext:
    frame = pd.DataFrame(
        {
            "地区": ["华东", "华北", "华东", "华南", "华北", "华东"] * 3,
            "销售额": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0] * 3,
            "评分": [4.1, 4.5, 4.8, 4.2, 4.9, 4.4] * 3,
        }
    )
    store = DatasetStore(tmp_path / "datasets")
    meta = store.ingest_frame(frame, "L0 local data")
    profile = store.get_profile(meta.id, True)
    broker = PrivacyBroker("L0", alias_map=build_alias_map(profile, "L0"))
    return ToolContext(
        dataset_id=meta.id,
        store=store,
        artifacts=ArtifactStore(tmp_path / "artifacts"),
        broker=broker,
        locale="zh",
    )


def test_r14_l0_allows_local_compute_but_not_model_or_statistics_tools(tmp_path):
    ctx = _l0_ctx(tmp_path)
    names = {t["function"]["name"] for t in openai_tools("L0")}
    for required in ("filter_rows", "clean_data", "drop_columns", "aggregate", "plot_histogram", "export_dataset"):
        assert required in names
    for blocked in ("sql_query", "train_tree", "quality_report", "discover_tools", "correlation_matrix"):
        assert blocked not in names
    assert (set(registry.L0_LOCAL_TOOLS) & set(registry.MODEL_BLOCKED_TOOLS)) == set()

    # Local filtering saves a subset at L0; original unchanged.
    result = asyncio.run(execute("filter_rows", {
        "conditions": [{"column": "评分", "op": "gt", "value": 4.5}], "logic": "and", "name": "L0筛选",
    }, ctx))
    assert result.ok, result.error
    child_id = result.wire["new_dataset_id"]
    assert len(ctx.store.load_pandas(child_id)) == 6
    assert len(ctx.store.load_pandas(ctx.dataset_id)) == 18
    # Direct execution wire at L0 is already a structural receipt (no raw values/stats).
    assert result.wire["local_only"] is True and "top" not in result.wire
    # Plot and aggregate also execute locally at L0 (artifacts local; wire is not model-facing here).
    plot = asyncio.run(execute("plot_histogram", {"column": "销售额"}, ctx))
    assert plot.ok and plot.artifacts
    agg = asyncio.run(execute("aggregate", {"group_by": ["地区"], "value_columns": ["销售额"], "agg": "mean"}, ctx))
    assert agg.ok and agg.wire.get("local_only") is True and "top" not in agg.wire
    # Model/hypothesis tools still fail closed.
    denied = asyncio.run(execute("train_tree", {"target": "评分"}, ctx))
    assert not denied.ok and denied.error_code == "disclosure_level_denied"


def test_r14_l0_model_receipt_has_no_data_values_or_statistics(tmp_path):
    ctx = _l0_ctx(tmp_path)
    agg = asyncio.run(execute("aggregate", {"group_by": ["地区"], "value_columns": ["销售额"], "agg": "mean"}, ctx))
    assert agg.ok
    assert "top" not in agg.wire  # execute() already reduces L0 local wire to a structural receipt
    receipt = graph._local_only_receipt("aggregate", agg)
    blob = json.dumps(receipt, ensure_ascii=False)
    for leaked in ("top", "华东", "华北", "华南", "mean"):
        assert leaked not in blob
    # Allowed counts/structure may remain, but no raw group values.
    assert receipt["local_only"] is True and receipt["disclosure_level"] == "L0"
    filtered = asyncio.run(execute("filter_rows", {
        "conditions": [{"column": "评分", "op": "gt", "value": 4.5}],
    }, ctx))
    assert filtered.ok
    fr = graph._local_only_receipt("filter_rows", filtered)
    assert fr["new_dataset_id"] and fr["local_only"] is True
    assert "new_dataset_name" in fr


def test_r14_memory_filters_model_offered_choices(tmp_path):
    memory = ProjectMemoryStore(tmp_path / "memory")
    memory.record_task("d1", "v1", "health_check", "体检完成")
    memory.add_decision("d1", "v1", "keep_outliers", True, "保留异常/长尾记录，不自动删除")
    options = [
        {"letter": "A", "title": "做一次数据体检", "description": "检查缺失与异常", "prompt": "先调用 quality_report 做数据体检"},
        {"letter": "B", "title": "清洗数据并删除异常值", "description": "移除异常行让数据干净", "prompt": "调用 clean_data 删除异常值"},
        {"letter": "C", "title": "按地区比较销售额", "description": "找出地区差异", "prompt": "按地区比较销售额"},
    ]
    kept, suppressed = memory.filter_choice_options("d1", options)
    assert [k["title"] for k in kept] == ["按地区比较销售额"]
    assert len(suppressed) == 2


def test_r14_graph_filters_pending_choices_with_memory(tmp_path, monkeypatch):
    frame = pd.DataFrame({"region": ["east", "west"], "sales": [1.0, 2.0]})
    store = DatasetStore(tmp_path / "datasets")
    meta = store.ingest_frame(frame, "choice memory")
    profile = store.get_profile(meta.id, True)
    memory = ProjectMemoryStore(tmp_path / "memory")
    memory.record_task(meta.id, store.version(meta.id), "health_check", "体检完成")
    memory.add_decision(meta.id, store.version(meta.id), "keep_outliers", True, "保留异常记录")
    ctx = graph.RunContext(
        dataset_id=meta.id,
        store=store,
        artifacts=ArtifactStore(tmp_path / "artifacts"),
        broker=PrivacyBroker("aggregate", alias_map=build_alias_map(profile, "aggregate")),
        audit=AuditLog(tmp_path / "audit"),
        locale="zh",
    )
    events: list[dict] = []
    ctx.emit = events.append
    run_id = "choice-memory"
    monkeypatch.setitem(graph.RUNS, run_id, ctx)
    monkeypatch.setattr(graph, "TRACE", TraceStore(tmp_path / "traces"))
    call = {
        "name": "offer_choices",
        "args": {
            "question": "下一步？",
            "options": [
                {"title": "再次数据体检", "description": "确认数据质量", "prompt": "调用 quality_report 再做一次数据体检"},
                {"title": "清洗数据", "description": "删除异常值", "prompt": "调用 clean_data 删除异常值"},
                {"title": "按地区比较", "description": "比较地区差异", "prompt": "按地区比较销售额"},
            ],
        },
        "id": "offer-1",
        "type": "tool_call",
    }
    asyncio.run(graph.tools_node({"run_id": run_id, "messages": [AIMessage(content="", tool_calls=[call])]}))
    assert ctx.pending_choices is not None
    # Simulate runtime memory and run the same filter used at final emit time.
    kept, suppressed = memory.filter_choice_options(meta.id, ctx.pending_choices["options"])
    assert len(suppressed) == 2 and [o["title"] for o in kept] == ["按地区比较"]
