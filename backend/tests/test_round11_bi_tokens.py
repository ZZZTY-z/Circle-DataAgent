"""T13: unified, honest token accounting for local BI and injected planners.

No real/paid provider or network is used anywhere in this module.
"""
from __future__ import annotations

import copy
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from dataagent.bi.errors import BIError
from dataagent.bi.registry import SEMANTICS_VERSION, SPEC_SCHEMA_VERSION
from dataagent.bi.routes import router
from dataagent.bi.service import BIService
from dataagent.bi.spec import has_bi_intent
from dataagent.bi.synthetic import COLUMNS, write_csv
from dataagent.bi.usage import (
    AUDIT_USAGE_KEYS,
    ProviderResult,
    USAGE_TOP_KEYS,
    aggregate_reported,
    local_usage,
    make_usage,
    normalize_reported_usage,
)
from dataagent.store import DatasetStore


# T13 contract matrix: ordinary reports/diagnostics must never be interpreted as
# dashboard intent; positive business-intent phrasings must still reach the
# on-demand skill.  Kept in the test (not product) so the oracle is independent
# of the regex implementation.
INTENT_POSITIVE = [
    "创建看板", "生成经营报表", "做经营dashboard", "创建一个BI看板",
    "画趋势图并做看板", "帮我生成销售报表", "经营分析看板", "新建一个本月经营分析看板",
    "给我做一张区域贡献看板", "生成华东渠道A经营分析报告", "我要看月度销售仪表盘",
    "创建可交互商业智能报表", "帮我做一个利润报表", "把销售数据做成看板",
    "生成财务管理报表", "编辑这个经营看板", "刷新季度业绩报告", "生成一个经营分析报告",
    "帮我做业绩看板", "创建一个KPI报表", "做客户运营看板", "生成BI分析报告",
    "create dashboard", "build an executive dashboard", "generate sales report",
    "create a sales report for June", "make business report", "create operating report",
    "build management report", "create kpi report", "generate monthly sales report",
    "build bi dashboard", "design financial report", "produce performance report",
    "update executive dashboard", "open BI dashboard", "refresh dashboard template",
    "export a dashboard",
]
INTENT_NEGATIVE = [
    "quality_report", "vif_report", "data_quality_report", "数据质量报告", "VIF报告",
    "解释数据质量报告", "画图", "导出notebook", "训练模型", "相关性", "汇总",
    "export notebook", "correlation", "解释这份report", "show quality_report summary",
    "vif_report 2026", "帮我解释VIF报告", "生成数据质量看板", "模型诊断报告", "残差分析报告",
    "解释统计质量报告", "report", "report quality", "模型评估报告", "相关性分析报告",
    "方差膨胀因子报告", "generate vif_report", "plot quality_report", "data quality dashboard",
    "generate a report", "draw sales chart", "请画一个相关性矩阵", "帮我做个数据质量报表",
    "explain data_quality_report", "summary report", "经营分析", "查看各区域销售情况",
]


def _row(order, date, customer, region, channel, amount, refund, status="已完成"):
    return {
        "订单号": order, "订单日期": date, "客户ID": customer, "区域": region,
        "渠道": channel, "商品": "合成测试商品", "数量": 1, "金额": amount,
        "退款额": refund, "订单状态": status,
    }


def _rows():
    return [
        _row("TK-ORD-A1", "2026-06-05", "TK-CUST-A", "华东", "渠道A", 60.0, 0.0),
        _row("TK-ORD-A1", "2026-06-05", "TK-CUST-A", "华东", "渠道A", 40.0, 0.0),
        _row("TK-ORD-A2", "2026-06-18", "TK-CUST-A", "华东", "渠道A", 120.0, 20.0, "部分退款"),
        _row("TK-ORD-CANCELLED", "2026-06-20", "TK-CUST-X", "华东", "渠道A", 500.0, 0.0, "已取消"),
        _row("TK-ORD-PREV", "2026-05-10", "TK-CUST-B", "华东", "渠道A", 160.0, 0.0),
        _row("TK-ORD-YOY", "2025-06-10", "TK-CUST-C", "华东", "渠道A", 100.0, 0.0),
    ]


def _seed(tmp_path):
    store = DatasetStore(tmp_path / "datasets")
    csv_path = write_csv(tmp_path / "tk_orders.csv", _rows(), COLUMNS)
    meta = store.ingest(csv_path, "T13 合成订单")
    svc = BIService(store, root=tmp_path / "bi", clock=lambda: "2026-07-01T00:00:00Z")
    return svc, meta


def _assert_top_usage(payload):
    for key in USAGE_TOP_KEYS:
        assert key in payload, f"missing top-level usage field {key}"
        assert key in payload["usage"], f"missing nested usage field {key}"
    assert payload["llm_calls"] == payload["usage"]["llm_calls"]
    assert payload["provider_attempts"] == payload["usage"]["provider_attempts"]
    assert payload["actual"] is payload["usage"]["actual"]
    assert payload["spec_version"] == SPEC_SCHEMA_VERSION
    assert payload["semantics_version"] == SEMANTICS_VERSION
    assert payload["char_proxy"]["estimated"] is True
    assert payload["char_proxy"]["is_provider_usage"] is False
    assert payload["tiktoken_proxy"]["estimated"] is True
    assert payload["tiktoken_proxy"]["is_provider_usage"] is False


def test_usage_helpers_never_turn_estimates_or_partial_receipts_into_actuals():
    local = local_usage("draft_create", data_version="v1")
    for key in USAGE_TOP_KEYS:
        assert key in local
    assert local["actual"] is False and local["llm_calls"] == 0
    assert local["input_tokens"] is None and local["output_tokens"] is None
    assert local["total_tokens"] is None and local["provider_usage"] is None
    assert local["char_proxy"]["total"] == 0 and local["tiktoken_proxy"]["total"] == 0
    assert local["cache"] == {"hit": None}
    assert local["recipient"] == "local:view"

    # Even if a caller mistakenly passes token numbers with actual=False, they
    # are discarded rather than presented as provider-reported usage.
    dishonest = make_usage(
        "nl_plan", llm_calls=1, provider_attempts=1, actual=False,
        input_tokens=999, output_tokens=111, provider_usage={"input_tokens": 999},
        char_proxy={"estimated": True, "is_provider_usage": False, "total": 12},
    )
    assert dishonest["actual"] is False
    assert dishonest["input_tokens"] is None and dishonest["output_tokens"] is None
    assert dishonest["provider_usage"] is None and dishonest["estimated"] is True

    actual = make_usage(
        "nl_plan", llm_calls=1, provider_attempts=1, actual=True,
        input_tokens=120, output_tokens=30, char_proxy=local["char_proxy"],
    )
    assert actual["actual"] is True and actual["total_tokens"] == 150
    assert actual["usage_complete"] is True and actual["estimated"] is False

    normalized = normalize_reported_usage({"prompt_tokens": 11, "completion_tokens": 3})
    assert normalized["input_tokens"] == 11 and normalized["output_tokens"] == 3
    assert normalized["total_tokens"] == 14
    assert normalize_reported_usage({"unrelated": 5}) is None
    assert normalize_reported_usage({"prompt_tokens": True}) is None

    aggregate = aggregate_reported([
        {"input_tokens": 10, "output_tokens": 4},
        {"prompt_tokens": 7},  # second receipt omitted output and total
    ])
    assert aggregate["actual"] is True
    assert aggregate["input_tokens"] == 17
    assert aggregate["output_tokens"] is None
    assert aggregate["total_tokens"] is None
    assert aggregate["usage_complete"] is False
    assert aggregate["usage_reported_calls"] == 2
    empty = aggregate_reported([None, None])
    assert empty["actual"] is False and empty["input_tokens"] is None
    assert empty["provider_usage"] is None and empty["usage_complete"] is False


def test_http_lifecycle_has_unified_usage_fields_and_zero_local_llm(tmp_path, monkeypatch):
    from dataagent import sidecar

    svc, meta = _seed(tmp_path)
    data_version = svc.store.version(meta.id)
    monkeypatch.setattr(sidecar, "BISVC", svc)
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    meta_json = client.get("/api/bi/meta").json()
    _assert_top_usage(meta_json)
    assert meta_json["op"] == "meta" and meta_json["llm_calls"] == 0
    assert meta_json["actual"] is False and meta_json["cache"] == {"hit": None}

    schema = client.get(f"/api/bi/schema/{meta.id}").json()
    _assert_top_usage(schema)
    assert schema["op"] == "schema" and schema["data_version"] == data_version
    assert schema["llm_calls"] == 0 and schema["actual"] is False

    draft = client.post("/api/bi/draft", json={"dataset_id": meta.id, "title": "T13 经营看板"}).json()
    _assert_top_usage(draft)
    assert draft["op"] == "draft_create" and draft["llm_calls"] == 0
    assert draft["data_version"] == data_version and draft["cache"]["hit"] is None
    spec = copy.deepcopy(draft["draft_spec"])
    spec["filters"] = {"month": "2026-06", "regions": ["华东"], "channels": ["渠道A"]}

    local_nl = client.post(
        f"/api/bi/datasets/{meta.id}/nl-plan", json={"message": "创建本月经营看板"}
    ).json()
    _assert_top_usage(local_nl)
    assert local_nl["op"] == "nl_plan" and local_nl["llm_calls"] == 0
    assert local_nl["model"] == "local_rules" and local_nl["recipient"] == "local:view"
    assert local_nl["actual"] is False

    created_resp = client.post("/api/bi/dashboards", json={"spec": spec})
    assert created_resp.status_code == 200, created_resp.text
    created = created_resp.json()
    _assert_top_usage(created)
    assert created["op"] == "create" and created["llm_calls"] == 0
    assert created["data_version"] == data_version
    assert created["cache"]["hit"] is False and isinstance(created["cache"]["cache_key"], str)
    did = created["dashboard"]["dashboard_id"]
    snap_id = created["snapshot"]["snapshot_id"]
    assert created["llm_calls"] == created["snapshot"]["cache"]["hit"] * 0 + 0

    candidate = copy.deepcopy(created["dashboard"])
    candidate["filters"] = {"month": "2026-05", "regions": ["华东"], "channels": ["渠道A"]}
    miss = client.post(f"/api/bi/dashboards/{did}/preview", json={"spec": candidate, "stage": "filter"}).json()
    _assert_top_usage(miss)
    assert miss["op"] == "filter" and miss["cache"]["hit"] is False
    assert miss["cache"]["cache_key"] == miss["snapshot"]["cache_key"]
    hit = client.post(f"/api/bi/dashboards/{did}/preview", json={"spec": candidate, "stage": "filter"}).json()
    _assert_top_usage(hit)
    assert hit["cache"]["hit"] is True and hit["llm_calls"] == 0
    assert hit["snapshot"]["metrics"]["net_sales"]["value"] == "160.00"

    saved_resp = client.put(f"/api/bi/dashboards/{did}", json={"spec": candidate, "stage": "save"})
    assert saved_resp.status_code == 200, saved_resp.text
    saved = saved_resp.json()
    _assert_top_usage(saved)
    assert saved["op"] == "save" and saved["cache"]["hit"] is True
    refreshed = client.post(f"/api/bi/dashboards/{did}/refresh", json={"spec": saved["dashboard"], "stage": "refresh"}).json()
    _assert_top_usage(refreshed)
    assert refreshed["op"] == "refresh" and refreshed["llm_calls"] == 0

    opened = client.get(f"/api/bi/dashboards/{did}").json()
    _assert_top_usage(opened)
    assert opened["llm_calls"] == 0 and opened["actual"] is False
    assert opened["cache"]["hit"] is True and opened["cache"]["kind"] == "persisted_snapshot"
    assert opened["data_version"] == data_version

    listed = client.get("/api/bi/dashboards").json()
    _assert_top_usage(listed)
    assert listed["op"] == "list" and listed["llm_calls"] == 0

    snap = client.get(f"/api/bi/snapshots/{snap_id}").json()
    _assert_top_usage(snap)
    assert snap["op"] == "open" and snap["cache"]["hit"] is True
    assert snap["cache"]["cache_key"] == snap["snapshot"]["cache_key"]

    report_preview = client.post("/api/bi/reports/preview", json={"snapshot_id": snap_id}).json()
    _assert_top_usage(report_preview)
    assert report_preview["op"] == "export_preview" and report_preview["llm_calls"] == 0
    assert report_preview["recipient"] == "local_file"
    assert report_preview["cache"]["hit"] is True
    assert report_preview["cache"]["kind"] == "frozen_snapshot"
    report_export = client.post(
        "/api/bi/reports/export",
        json={"snapshot_id": snap_id, "confirmed": True, "recipient": "local_file"},
    ).json()
    _assert_top_usage(report_export)
    assert report_export["op"] == "export_confirm" and report_export["llm_calls"] == 0
    assert report_export["recipient"] == "local_file" and report_export["actual"] is False
    assert "200.00" in report_export["html"]

    # Validation errors and explicit refusal also carry honest zero-call usage.
    bad = copy.deepcopy(saved["dashboard"])
    bad["metrics"] = ["gross_margin"]
    bad_resp = client.post(f"/api/bi/dashboards/{did}/preview", json={"spec": bad, "stage": "edit"})
    assert bad_resp.status_code == 422
    bad_detail = bad_resp.json()["detail"]
    _assert_top_usage(bad_detail)
    assert bad_detail["op"] == "error" and bad_detail["llm_calls"] == 0
    unconfirmed = client.post(
        "/api/bi/reports/export",
        json={"snapshot_id": snap_id, "confirmed": False, "recipient": "local_file"},
    )
    assert unconfirmed.status_code == 422
    _assert_top_usage(unconfirmed.json()["detail"])
    assert unconfirmed.json()["detail"]["op"] == "export_confirm_required"
    refused = client.post(
        "/api/bi/reports/export",
        json={"snapshot_id": snap_id, "confirmed": True, "recipient": "cloud"},
    )
    assert refused.status_code == 403
    refused_detail = refused.json()["detail"]
    _assert_top_usage(refused_detail)
    assert refused_detail["op"] == "export_rejected"
    assert refused_detail["recipient"] == "cloud" and refused_detail["llm_calls"] == 0

    deleted = client.delete(f"/api/bi/dashboards/{did}").json()
    _assert_top_usage(deleted)
    assert deleted["op"] == "delete" and deleted["llm_calls"] == 0

    audit_resp = client.get("/api/bi/audit", params={"limit": 500})
    assert audit_resp.status_code == 200
    audit = audit_resp.json()
    _assert_top_usage(audit)
    assert audit["op"] == "audit" and audit["llm_calls"] == 0
    assert audit["entries"], "expected local audit entries"
    for entry in audit["entries"]:
        for key in AUDIT_USAGE_KEYS:
            assert key in entry, f"audit entry {entry.get('event')} missing {key}"
        assert entry["actual"] is False
        assert entry["llm_calls"] == 0 and entry["provider_attempts"] == 0
        assert entry["input_tokens"] is None and entry["output_tokens"] is None
        assert entry["usage"]["actual"] is False

    metrics = audit["metrics"]
    assert metrics["total_llm_calls"] == 0 and metrics["total_provider_attempts"] == 0
    assert metrics["total_actual_llm_calls"] == 0 and metrics["total_unknown_usage_calls"] == 0
    assert metrics["token_accounting"]["actual_provider_usage_available"] is False
    assert metrics["local_suppression"] is False


def test_injected_provider_usage_is_honest_across_success_retry_repair_and_failure(tmp_path):
    svc, meta = _seed(tmp_path)
    message = "创建本月经营看板"
    good_patch = json.dumps({"name": "T13 模型建议看板", "metrics": ["net_sales", "orders"]}, ensure_ascii=False)

    seen: list[dict] = []

    def plain_good(request: dict) -> str:
        seen.append(copy.deepcopy(request))
        return good_patch

    svc.reset_stats()
    plain = svc.nl_plan(meta.id, message, provider=plain_good)
    _assert_top_usage(plain)
    assert plain["llm_calls"] == 1 and plain["provider_attempts"] == 1
    assert plain["actual"] is False and plain["input_tokens"] is None
    assert plain["output_tokens"] is None and plain["total_tokens"] is None
    assert plain["usage"]["usage_complete"] is False
    assert plain["actual"] is plain["usage"]["actual"] is False
    assert plain["model"] == "injected_provider"
    assert plain["recipient"] == "model_provider:injected"
    assert plain["char_proxy"]["input"] > 0 and plain["char_proxy"]["output"] > 0
    assert plain["char_proxy"]["total"] == plain["char_proxy"]["input"] + plain["char_proxy"]["output"]
    assert plain["tiktoken_proxy"]["is_provider_usage"] is False

    # The skill prompt and declarative output contract travel only for this
    # explicit BI-planning call, inside the controlled chat messages; no rows,
    # raw values, hidden fields or bound tools do.
    request = seen[0]
    assert request["model"] == "injected_provider"
    assert request["tools"] == [] and request["max_tokens"] <= 2048
    assert [m["role"] for m in request["messages"][:3]] == ["system", "system", "system"]
    assert request["messages"][-1] == {"role": "user", "content": message}
    system_text = "\n".join(m["content"] for m in request["messages"] if m["role"] == "system")
    assert "你是 Dashboard Report Skill" in system_text
    assert "bi-spec/1" in system_text
    assert "OUTPUT_CONTRACT" in system_text and "allowed_assignment_keys" in system_text
    payload = json.dumps(request, ensure_ascii=False)
    for sensitive in ("TK-ORD-A1", "TK-CUST-A", "2026-06-05", "60.0", "华东", "200.00"):
        assert sensitive not in payload
    contract = plain["usage"]["provider_contract"]
    assert contract["real_provider_client"] is False
    assert contract["bound_tool_names"] == [] and contract["tool_calls"] == 0
    assert contract["max_tokens"] <= 2048 and plain["bound_tool_names"] == [] and plain["tool_calls"] == 0
    first_attempt = contract["input_components_proxy"]["attempts"][0]["components"]
    assert [item["name"] for item in first_attempt] == ["base_system", "digest", "skill", "user_message"]
    assert all(item["estimated"] is True and item["is_provider_usage"] is False for item in first_attempt)
    assert all(item["chars"] > 0 for item in first_attempt)
    assert contract["output_spec_proxy"]["estimated"] is True
    assert contract["output_spec_proxy"]["char_proxy"]["output"] > 0
    assert contract["output_spec_proxy"]["tiktoken_proxy"]["is_provider_usage"] is False
    metrics = svc.metrics()
    assert metrics["llm_calls"]["nl_plan"] == 1
    assert metrics["provider_attempts"]["nl_plan"] == 1
    assert metrics["actual_llm_calls"]["nl_plan"] == 0
    assert metrics["unknown_usage_calls"]["nl_plan"] == 1
    assert metrics["token_accounting"]["actual_provider_usage_available"] is False
    completed = [e for e in svc.audit_entries(limit=200) if e["event"] == "nl_plan_completed"][-1]
    for key in AUDIT_USAGE_KEYS:
        assert key in completed
    assert completed["op"] == "nl_plan" and completed["actual"] is False
    assert completed["char_proxy"] == plain["char_proxy"]

    # Explicit ProviderResult usage is recorded as actual provider-reported.
    def actual_provider(_request: dict) -> ProviderResult:
        return ProviderResult(good_patch, {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150})

    svc.reset_stats()
    actual = svc.nl_plan(meta.id, message, provider=actual_provider)
    _assert_top_usage(actual)
    assert actual["actual"] is True and actual["llm_calls"] == 1 and actual["provider_attempts"] == 1
    assert actual["input_tokens"] == 120 and actual["output_tokens"] == 30 and actual["total_tokens"] == 150
    assert actual["usage"]["usage_complete"] is True and actual["usage"]["estimated"] is False
    assert actual["provider_usage"][0]["source"] == "provider_reported"
    assert actual["char_proxy"]["is_provider_usage"] is False
    metrics = svc.metrics()
    assert metrics["actual_llm_calls"]["nl_plan"] == 1 and metrics["unknown_usage_calls"]["nl_plan"] == 0
    assert metrics["token_accounting"]["actual_provider_usage_available"] is True
    audit_actual = [e for e in svc.audit_entries(limit=200) if e["event"] == "nl_plan_completed"][-1]
    assert audit_actual["actual"] is True and audit_actual["input_tokens"] == 120
    assert audit_actual["provider_attempts"] == 1 and audit_actual["llm_calls"] == 1

    # Partial provider receipts stay partial; missing fields are never guessed.
    def partial_provider(_request: dict) -> ProviderResult:
        return ProviderResult(good_patch, {"prompt_tokens": 17})

    partial = svc.nl_plan(meta.id, message, provider=partial_provider)
    _assert_top_usage(partial)
    assert partial["actual"] is True and partial["input_tokens"] == 17
    assert partial["output_tokens"] is None and partial["total_tokens"] is None
    assert partial["usage"]["usage_complete"] is False

    # One transport failure followed by a valid response: two dispatched
    # attempts, one completed response, and no invented actual token counts.
    attempts = {"n": 0}

    def flaky(request: dict) -> str:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("synthetic transport failure")
        assert any("未通过校验" in m["content"] for m in request["messages"] if m["role"] == "system")
        return good_patch

    svc.reset_stats()
    retried = svc.nl_plan(meta.id, message, provider=flaky)
    _assert_top_usage(retried)
    assert attempts["n"] == 2
    assert retried["provider_attempts"] == 2 and retried["llm_calls"] == 1
    assert retried["actual"] is False and retried["input_tokens"] is None
    assert retried["usage"]["usage_complete"] is False
    assert retried["char_proxy"]["output"] > 0 and retried["tiktoken_proxy"]["is_provider_usage"] is False
    metrics = svc.metrics()
    assert metrics["llm_calls"]["nl_plan"] == 1
    assert metrics["provider_attempts"]["nl_plan"] == 2
    assert metrics["actual_llm_calls"]["nl_plan"] == 0
    assert metrics["unknown_usage_calls"]["nl_plan"] == 1
    assert metrics["total_provider_attempts"] == 2
    audit_retry = [e for e in svc.audit_entries(limit=200) if e["event"] == "nl_plan_completed"][-1]
    assert audit_retry["provider_attempts"] == 2 and audit_retry["llm_calls"] == 1
    assert audit_retry["actual"] is False

    # Invalid output then a repaired declarative output: two completed calls.
    repair_calls = {"n": 0}

    def bad_then_good(request: dict) -> str:
        repair_calls["n"] += 1
        if repair_calls["n"] == 1:
            assert "repair" not in request
            return "```sql\nSELECT * FROM orders\n```"
        repair_messages = [m["content"] for m in request["messages"] if m["role"] == "system" and "未通过校验" in m["content"]]
        assert repair_messages and "planner_output_invalid" in repair_messages[0]
        # The structured repair hint is present on the second attempt and is
        # restricted to the public error code/message (no raw provider text).
        assert set(request["repair"]) == {"code", "message"}
        assert request["repair"]["code"] == "planner_output_invalid"
        assert "SELECT" not in json.dumps(request["repair"], ensure_ascii=False)
        return good_patch

    svc.reset_stats()
    repaired = svc.nl_plan(meta.id, message, provider=bad_then_good)
    _assert_top_usage(repaired)
    assert repaired["llm_calls"] == 2 and repaired["provider_attempts"] == 2
    assert repaired["actual"] is False
    assert svc.metrics()["llm_calls"]["nl_plan"] == 2
    assert svc.metrics()["unknown_usage_calls"]["nl_plan"] == 2

    # Repeated transport failure is rejected after at most two attempts; the
    # error carries the same accounting contract and is audited as failed.
    down = {"n": 0}

    def down_provider(_request: dict) -> str:
        down["n"] += 1
        raise ConnectionError("synthetic provider unavailable")

    svc.reset_stats()
    with pytest.raises(BIError) as exc:
        svc.nl_plan(meta.id, message, provider=down_provider)
    assert exc.value.code == "planner_provider_error"
    assert down["n"] == 2
    _assert_top_usage(exc.value.details)
    assert exc.value.details["llm_calls"] == 0 and exc.value.details["provider_attempts"] == 2
    assert exc.value.details["actual"] is False and exc.value.details["input_tokens"] is None
    assert exc.value.details["char_proxy"]["input"] > 0
    assert exc.value.details["char_proxy"]["output"] == 0
    metrics = svc.metrics()
    assert metrics["llm_calls"]["nl_plan"] == 0
    assert metrics["provider_attempts"]["nl_plan"] == 2
    assert metrics["actual_llm_calls"]["nl_plan"] == 0
    assert metrics["unknown_usage_calls"]["nl_plan"] == 0
    failed = [e for e in svc.audit_entries(limit=200) if e["event"] == "nl_plan_failed"][-1]
    for key in AUDIT_USAGE_KEYS:
        assert key in failed
    assert failed["llm_calls"] == 0 and failed["provider_attempts"] == 2
    assert failed["actual"] is False and failed["code"] == "planner_provider_error"


def test_skill_loader_runs_only_for_bi_intent_and_local_operations_remain_zero_cost(tmp_path, monkeypatch):
    """Ordinary analysis must not materialise the dashboard skill.

    The skill module is importable (the declarative planner shares two prompt
    constants with it), so this counts the actual ``load_skill()`` calls made
    while serving local requests rather than inspecting ``sys.modules``.
    """
    import dataagent.bi.skill as skill_module

    svc, meta = _seed(tmp_path)
    original_loader = skill_module.load_skill
    loader_calls: list[str] = []

    def counting_loader():
        loader_calls.append("load_skill")
        return original_loader()

    monkeypatch.setattr(skill_module, "load_skill", counting_loader)
    assert len(INTENT_POSITIVE) >= 20 and len(INTENT_NEGATIVE) >= 20
    # Independent ≥20/≥20 matrix: every negative phrase is also exercised
    # through the real service below and must not materialise the skill.
    assert all(has_bi_intent(message) for message in INTENT_POSITIVE)
    assert not any(has_bi_intent(message) for message in INTENT_NEGATIVE)
    for message in INTENT_NEGATIVE:
        ordinary = svc.nl_plan(meta.id, message)
        assert ordinary["intent"] is False and ordinary["skill_loaded"] is False
        assert ordinary["llm_calls"] == 0 and ordinary["provider_attempts"] == 0
        assert ordinary["actual"] is False and ordinary["total_tokens"] is None
    assert loader_calls == []

    positive = svc.nl_plan(meta.id, "创建本月经营看板")
    assert positive["intent"] is True and positive["skill_loaded"] is True
    assert positive["planner"] == "local_rules"
    assert len(loader_calls) == 1
    # A local deterministic planner costs zero model calls and never invents
    # actual provider tokens.
    assert positive["llm_calls"] == 0 and positive["provider_attempts"] == 0
    assert positive["actual"] is False and positive["usage_complete"] is False
    assert positive["input_tokens"] is None and positive["output_tokens"] is None
    assert positive["total_tokens"] is None
    assert positive["char_proxy"]["estimated"] is True and positive["char_proxy"]["is_provider_usage"] is False
    assert positive["tiktoken_proxy"]["estimated"] is True and positive["tiktoken_proxy"]["is_provider_usage"] is False
    assert svc.metrics()["llm_calls"]["nl_plan"] == 0
    assert svc.metrics()["actual_llm_calls"]["nl_plan"] == 0

    # Local filter/save/report operations never ask the skill loader or an LLM.
    candidate = copy.deepcopy(svc.draft(meta.id, "T13 回归看板")["draft_spec"])
    created = svc.create_dashboard(candidate)
    candidate = copy.deepcopy(created["dashboard"])
    candidate["filters"] = {**candidate["filters"], "month": "2026-05"}
    did = created["dashboard"]["dashboard_id"]
    snap_id = created["snapshot"]["snapshot_id"]
    svc.preview_dashboard(did, candidate, stage="filter")
    svc.update_dashboard(did, candidate, stage="save")
    preview = svc.report(snap_id, recipient="local_file", confirmed=False)
    exported = svc.report(snap_id, recipient="local_file", confirmed=True)
    assert preview["preview"] is True and exported["preview"] is False
    assert isinstance(preview["html"], str) and "<!doctype html>" in preview["html"].lower()
    assert preview["html"] == exported["html"]
    assert preview["llm_calls"] == 0 and exported["llm_calls"] == 0
    assert preview["actual"] is False and exported["actual"] is False
    assert len(loader_calls) == 1
    assert svc.metrics()["llm_calls"]["nl_plan"] == 0
    assert svc.metrics()["provider_attempts"]["nl_plan"] == 0
    assert svc.metrics()["llm_calls"]["export_preview"] == 0
    assert svc.metrics()["llm_calls"]["export_confirm"] == 0
