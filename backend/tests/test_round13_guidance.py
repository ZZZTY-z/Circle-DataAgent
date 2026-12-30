"""R13 guidance / choice deferral / report / build-identity regressions."""
from __future__ import annotations

import asyncio

import pandas as pd
from langchain_core.messages import AIMessage

from dataagent.agent import graph
from dataagent.agent.prompts import SYSTEM_EN, SYSTEM_ZH
from dataagent.artifacts import ArtifactStore
from dataagent.bi.report import build_report_html, management_summary
from dataagent.build_info import APP_VERSION, build_info
from dataagent.privacy import AuditLog, PrivacyBroker, build_alias_map
from dataagent.store import DatasetStore
from dataagent.trace import TraceStore


def test_offer_choices_is_deferred_until_validation(tmp_path, monkeypatch):
    frame = pd.DataFrame({"region": ["east", "west"], "sales": [1.0, 2.0]})
    store = DatasetStore(tmp_path / "datasets")
    meta = store.ingest_frame(frame, "guidance test")
    profile = store.get_profile(meta.id, True)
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
    run_id = "guidance-run"
    monkeypatch.setitem(graph.RUNS, run_id, ctx)
    monkeypatch.setattr(graph, "TRACE", TraceStore(tmp_path / "traces"))
    call = {
        "name": "offer_choices",
        "args": {
            "question": "下一步？",
            "options": [
                {"title": "按地区比较", "description": "找出地区差异，定位需要关注的市场", "prompt": "按地区比较销售额"},
                {"title": "看趋势", "description": "判断销售走势，发现增长或下滑阶段", "prompt": "画出销售额趋势"},
            ],
        },
        "id": "offer-1",
        "type": "tool_call",
    }
    asyncio.run(graph.tools_node({"run_id": run_id, "messages": [AIMessage(content="", tool_calls=[call])]}))
    # Tool ran and the choice payload was captured, but no choices event was
    # emitted before the final answer exists and passes validation.
    assert ctx.pending_choices is not None
    assert [o["letter"] for o in ctx.pending_choices["options"]] == ["A", "B"]
    assert ctx.pending_choices["options"][0]["description"] == "找出地区差异，定位需要关注的市场"
    assert not [e for e in events if e.get("type") == "choices"]
    assert ctx.choices_offered is False


def test_guidance_prompt_covers_simple_and_complex_questions():
    for prompt in (SYSTEM_ZH, SYSTEM_EN):
        assert "offer_choices" in prompt
        assert "quality" in prompt.lower() or "质量验证" in prompt or "质量" in prompt
    assert "简单事实查询" in SYSTEM_ZH and "推荐下一步及理由" in SYSTEM_ZH and "为什么值得做" in SYSTEM_ZH
    assert "Answer simple factual questions" in SYSTEM_EN and "quality validation" in SYSTEM_EN
    assert "why it is worth doing" in SYSTEM_EN


def test_build_identity_is_exposed_by_backend_module():
    import json
    from pathlib import Path

    info = build_info()
    pkg = json.loads(
        (Path(__file__).resolve().parents[2] / "desktop" / "package.json").read_text(encoding="utf-8")
    )
    # Backend module version (and the generated build_info.json) must stay in
    # lockstep with the desktop package version.
    assert info["version"] == APP_VERSION == str(pkg["version"])
    assert isinstance(info["build_id"], str) and info["build_id"]


def test_bi_report_includes_snapshot_bound_management_summary():
    snapshot = {
        "snapshot_id": "snap-test",
        "data_version": "dv-test",
        "title": "经营看板",
        "report_title": "经营分析报告",
        "semantics_version": "sem-1",
        "generated_at": "2026-06-30T00:00:00Z",
        "grain_label": "订单明细行",
        "currency": "CNY",
        "scope_valid_line_count": 10,
        "scope_cancelled_line_count": 0,
        "scope": {
            "month": "2026-06",
            "filter_description": {
                "month": "2026-06", "regions": "全部", "channels": "全部",
                "comparison_rule": "环比=上月同口径",
            },
            "data_coverage": {"start": "2026-01", "end": "2026-06", "months": 6},
        },
        "kpis": ["net_sales"],
        "metrics": {
            "net_sales": {
                "id": "net_sales", "name": "净销售额", "value": "200.00", "unit": "元",
                "status": "ok", "complete": True, "numeric": 200.0, "formula": "净销售额=销售额-退款",
            }
        },
        "comparisons": {"mom": {"month": "2026-05", "metrics": {"net_sales": {"status": "ok", "display": "+12.5%", "pct": 12.5, "base_month": "2026-05", "base_value": "177.78"}}}},
        "insights": ["净销售额为 200.00 元，环比增加 12.5%。"],
        "limitations": ["仅基于当前筛选范围，不构成因果结论。"],
        "chart_defs": [], "trends": {}, "contributions": {}, "changes": {},
        "definitions": [], "trace": [],
    }
    summary = management_summary(snapshot)
    assert summary["metrics"] and "净销售额" in summary["metrics"][0] and "环比" in summary["metrics"][0]
    html = build_report_html({"report": {"title": "经营分析报告", "sections": ["insights"]}}, snapshot)
    assert "管理层摘要" in html
    assert "净销售额 200.00 元，环比 +12.5%" in html
    assert "同一冻结快照" in html
    assert "200.00" in html
