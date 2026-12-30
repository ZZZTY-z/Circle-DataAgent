"""Synthetic-only regression tests for progressive disclosure and consent.

All values below are invented test fixtures.  No production dataset, log, or
real personal data is read by this module.
"""
from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from dataagent.agent import graph
from dataagent.agent.graph import RunContext, _gate_model_messages
from dataagent.artifacts import ArtifactStore
from dataagent.config import Settings
from dataagent.consent import ConsentDenied, ConsentError, ConsentManager, PermanentDisclosureError, mask_value
from dataagent.levels import normalize_base_level
from dataagent.models import ChatTurn, ToolResult
from dataagent.privacy import AuditLog, PrivacyBroker, build_alias_map
from dataagent.store import DatasetStore
from dataagent.tools.registry import ToolContext, execute, openai_tools
from dataagent.trace import TraceStore


RECIPIENT = "https://api.example.invalid/v1|synthetic-model"


@pytest.fixture()
def world(tmp_path):
    store = DatasetStore(tmp_path / "datasets")
    csv = tmp_path / "synthetic.csv"
    pd.DataFrame({
        "合成邮箱": ["a@syn.invalid", "b@syn.invalid", "c@syn.invalid", "d@syn.invalid", "e@syn.invalid", "f@syn.invalid"],
        "合成分组": ["甲组", "乙组", "甲组", "丙组", "乙组", "甲组"],
        "合成分数": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        "合成密码": ["not-real-1", "not-real-2", "not-real-3", "not-real-4", "not-real-5", "not-real-6"],
    }).to_csv(csv, index=False)
    meta = store.ingest(csv, "合成披露测试集")
    profile = store.get_profile(meta.id, refresh=True)
    artifacts = ArtifactStore(tmp_path / "artifacts")
    audit = AuditLog(tmp_path / "audit")
    clock = {"now": datetime(2030, 1, 1, tzinfo=UTC)}
    consent = ConsentManager(tmp_path / "consent", audit=audit, clock=lambda: clock["now"], decision_timeout=5)
    broker = PrivacyBroker("L1", alias_map=build_alias_map(profile, "L1"))
    ctx = ToolContext(dataset_id=meta.id, store=store, artifacts=artifacts, broker=broker, locale="zh")
    return {"store": store, "artifacts": artifacts, "audit": audit, "consent": consent, "clock": clock, "broker": broker, "ctx": ctx, "dataset_id": meta.id}


async def _open_request(manager, w, **overrides):
    events = []
    kwargs = dict(
        store=w["store"], dataset_id=w["dataset_id"], fields=["合成分组"], level="L3",
        purpose="核对当前分析所需的最小标签", row_start=0, row_count=3,
        recipient=RECIPIENT, external_api=True, run_id="run-syn", emit=events.append,
    )
    kwargs.update(overrides)
    task = asyncio.create_task(manager.request_access(**kwargs))
    for _ in range(20):
        await asyncio.sleep(0)
        if manager.pending_requests():
            break
    return task, events


def _approved(manager, w, **overrides):
    async def flow():
        task, events = await _open_request(manager, w, **overrides)
        request = manager.pending_requests()[0]
        manager.decide(request["id"], decision="approve", preview_sha256=request["preview_sha256"], ttl_seconds=300)
        return await task, request, events
    return asyncio.run(flow())


def test_levels_and_l0_filter_fail_closed(world):
    assert normalize_base_level("schema") == "L0"
    assert normalize_base_level("aggregate") == "L2"
    assert normalize_base_level("L4") == "L0"
    assert normalize_base_level("bogus") == "L0"
    names = {t["function"]["name"] for t in openai_tools("L0")}
    assert "request_data_access" in names
    assert "quality_report" not in names and "sql_query" not in names
    l0_broker = PrivacyBroker("L0", alias_map=build_alias_map(world["store"].get_profile(world["dataset_id"]), "L0"))
    l0_ctx = ToolContext(dataset_id=world["dataset_id"], store=world["store"], artifacts=world["artifacts"], broker=l0_broker, locale="zh")
    run = asyncio.run(execute("quality_report", {}, l0_ctx))
    assert not run.ok and run.error_code == "disclosure_level_denied"
    no_consent = asyncio.run(execute("request_data_access", {"level": "L4", "fields": ["合成邮箱"], "purpose": "未授权申请"}, world["ctx"]))
    assert not no_consent.ok and no_consent.error_code == "consent_unavailable"


def test_l3_masks_pii_and_requires_exact_preview_binding(world):
    w = world
    result, request, events = _approved(
        w["consent"], w, fields=["合成邮箱", "合成分组", "合成分数"], row_count=2,
    )
    preview = result["serialized"]
    assert result["grant_id"].startswith("grant_")
    assert request["level"] == "L3"
    assert request["help"] and request["amount"] and request["benefit"] and request["impact_if_denied"] and request["scope_details"]
    assert "a@syn.invalid" not in preview and "syn.invalid" not in preview
    assert "a***@***" in preview
    # L3 may expose original non-PII category labels, but never raw numeric samples.
    assert "甲组" in preview
    payload = json.loads(preview)
    assert payload["columns"]["合成分娩" if False else "合成分组"]["labels"] == ["甲组", "乙组", "丙组"] or set(payload["columns"]["合成分组"]["labels"]) <= {"甲组", "乙组", "丙组"}
    assert payload["columns"]["合成分数"]["masked_samples"] == ["***", "***"]  # too short to reveal a raw number
    assert "not-real-1" not in preview
    assert events[0]["type"] == "consent_request" and events[0]["request"]["id"] == request["id"]
    # Reusing the same exact grant returns the exact approved preview and a fresh token.
    again = asyncio.run(w["consent"].request_access(
        store=w["store"], dataset_id=w["dataset_id"], fields=["合成邮箱", "合成分组", "合成分数"],
        level="L3", purpose="核对当前分析所需的最小标签", row_start=0, row_count=2,
        recipient=RECIPIENT, external_api=True, run_id="run-syn", emit=lambda _e: None,
    ))
    assert again["reused"] is True and again["serialized"] == preview and again["token"] != result["token"]
    # Preview content is never persisted in audit or state.
    state_text = w["consent"].path.read_text(encoding="utf-8")
    assert "a@syn.invalid" not in state_text and "not-real-1" not in state_text


def test_wrong_hash_denies_scope_and_revoke_expire_tamper(world):
    w = world
    manager = w["consent"]

    async def reject():
        task, events = await _open_request(
            manager, w, fields=["合成分组"], level="L4", purpose="精确分类标签核对", row_start=0, row_count=2,
        )
        request = manager.pending_requests()[0]
        with pytest.raises(ConsentError) as bad:
            manager.decide(request["id"], decision="approve", preview_sha256="0" * 64)
        assert bad.value.code == "preview_mismatch"
        manager.decide(request["id"], decision="deny")
        with pytest.raises(ConsentDenied) as denied:
            await task
        assert denied.value.code == "user_denied"
        assert events[-1]["type"] == "consent_resolved"
        # A denied scope cannot be requested again under a different level.
        again, _ = await _open_request(
            manager, w, fields=["合成分组"], level="L4", purpose="换一种说法再次申请同一范围", row_start=0, row_count=2,
        )
        with pytest.raises(ConsentDenied) as repeated:
            await again
        assert repeated.value.code == "previously_denied"
        assert manager.pending_requests() == []
    asyncio.run(reject())
    assert manager.metrics()["repeated_requests_blocked"] >= 1

    # Use a fresh manager: the same manager intentionally remembers the refusal above.
    manager = ConsentManager(manager.path.parent / "second", audit=w["audit"], clock=lambda: w["clock"]["now"], decision_timeout=5)
    w["consent"] = manager
    result, request, _ = _approved(manager, w, fields=["合成分组"], level="L4", purpose="精确分类标签核对", row_start=0, row_count=2)
    assert "甲组" in result["serialized"] and result["grant_id"]
    ctx = RunContext(
        dataset_id=w["dataset_id"], store=w["store"], artifacts=w["artifacts"], broker=w["broker"],
        audit=w["audit"], locale="zh", run_id="run-syn", consent=manager, recipient=RECIPIENT,
        disclosures={"call-1": {"token": result["token"], "request_id": request["id"], "grant_id": result["grant_id"]}},
    )
    msg = ToolMessage(content=result["serialized"], tool_call_id="call-1", name="request_data_access")
    assert "甲组" in str(_gate_model_messages(ctx, [msg], RECIPIENT)[0].content)
    assert "甲组" not in str(_gate_model_messages(ctx, [msg], "https://other.invalid/v1|model")[0].content)
    ctx.disclosures["call-1"]["token"] = "egr_forged"
    assert "甲组" not in str(_gate_model_messages(ctx, [msg], RECIPIENT)[0].content)
    ctx.disclosures["call-1"]["token"] = result["token"]
    manager.revoke(result["grant_id"])
    tomb = str(_gate_model_messages(ctx, [msg], RECIPIENT)[0].content)
    assert "甲组" not in tomb and "grant_revoked" in tomb
    assert manager.metrics()["post_consent_scope_overruns"] == 0

    # A fresh approval revokes via clock expiry; raw content must be tombstoned.
    result2, _r2, _ = _approved(manager, w, fields=["合成分组"], level="L4", purpose="有效期核对", row_start=0, row_count=2)
    ctx2 = RunContext(
        dataset_id=w["dataset_id"], store=w["store"], artifacts=w["artifacts"], broker=w["broker"],
        audit=w["audit"], locale="zh", run_id="run-syn", consent=manager, recipient=RECIPIENT,
        disclosures={"call-2": {"token": result2["token"], "request_id": _r2["id"], "grant_id": result2["grant_id"]}},
    )
    msg2 = ToolMessage(content=result2["serialized"], tool_call_id="call-2", name="request_data_access")
    assert "甲组" in str(_gate_model_messages(ctx2, [msg2], RECIPIENT)[0].content)
    w["clock"]["now"] = w["clock"]["now"] + timedelta(seconds=301)
    expired = str(_gate_model_messages(ctx2, [msg2], RECIPIENT)[0].content)
    assert "甲组" not in expired and "grant_expired" in expired


def test_l4_preview_readonly_until_approval_and_hard_policy(world):
    w = world
    manager = w["consent"]

    async def hard():
        with pytest.raises(PermanentDisclosureError) as exc:
            await manager.request_access(
                store=w["store"], dataset_id=w["dataset_id"], fields=["合成密码"], level="L4",
                purpose="不应泄露凭据", row_count=2, recipient=RECIPIENT, external_api=True, emit=lambda _e: None,
            )
        assert exc.value.code == "permanent_hard_policy"
        assert manager.pending_requests() == []
    asyncio.run(hard())

    result, request, events = _approved(
        manager, w, fields=["合成邮箱"], level="L4", purpose="仅核对指定样本的原始标签", row_start=0, row_count=2,
    )
    # Before approval the preview exists only in trusted local memory/event and pending store, never in audit/state.
    assert "a@syn.invalid" in result["serialized"]
    assert events[0]["type"] == "consent_request"
    assert "a@syn.invalid" not in manager.path.read_text(encoding="utf-8")
    for f in (w["audit"].root).glob("*.jsonl"):
        assert "a@syn.invalid" not in f.read_text(encoding="utf-8")
    # Approved exact preview passes verification until a recipient/content change.
    ok = manager.verify_export(
        token=result["token"], serialized=result["serialized"], recipient=RECIPIENT,
        dataset_id=w["dataset_id"], version=w["store"].version(w["dataset_id"]),
    )
    assert ok["grant_id"] == result["grant_id"]
    with pytest.raises(ConsentError) as tampered:
        manager.verify_export(
            token=result["token"], serialized=result["serialized"] + " ", recipient=RECIPIENT,
            dataset_id=w["dataset_id"], version=w["store"].version(w["dataset_id"]),
        )
    assert tampered.value.code == "payload_changed"
    assert manager.metrics()["unauthorized_disclosures"] == 0
    assert manager.metrics()["post_consent_scope_overruns"] == 0


def test_mask_never_echoes_full_email_domain_or_short_number():
    assert mask_value("alpha@private.invalid") == "a***@***"
    assert mask_value("123456") == "***"
    assert mask_value("13800001234") == "***34"
    assert "private.invalid" not in mask_value("alpha@private.invalid")


def test_backend_never_replays_assistant_disclosures_from_history(world):
    w = world
    # A flagged prior reply is excluded even before any grant exists.
    turns = [
        ChatTurn(role="user", content="上一个问题"),
        ChatTurn(role="assistant", content="含有已批准样本", contains_disclosure=True),
        ChatTurn(role="assistant", content="普通历史说明"),
    ]
    rows = graph._build_run_messages(
        broker=w["broker"], history=turns, message="继续", dataset_id=w["dataset_id"], consent=w["consent"]
    )
    joined = "\n".join(str(row.content) for row in rows)
    assert "含有已批准样本" not in joined
    assert "普通历史说明" in joined and "上一个问题" in joined
    assert isinstance(rows[-1], HumanMessage)

    # Once any elevated grant existed, even unflagged assistant history is not
    # trusted: after revocation the old raw value must not reach the model.
    result, _request, _events = _approved(
        w["consent"], w, fields=["合成分组"], level="L4", purpose="跨轮撤销回归", row_start=0, row_count=2
    )
    assert "甲组" in result["serialized"]
    w["consent"].revoke(result["grant_id"])
    untrusted = [
        ChatTurn(role="user", content="记住刚才结果"),
        ChatTurn(role="assistant", content="上一轮结果包含 " + result["serialized"]),
        ChatTurn(role="user", content="现在继续分析"),
    ]
    rows = graph._build_run_messages(
        broker=w["broker"], history=untrusted, message="请继续", dataset_id=w["dataset_id"], consent=w["consent"]
    )
    assert not any(isinstance(row, AIMessage) for row in rows)
    sent = "\n".join(str(row.content) for row in rows)
    assert "甲组" not in sent and result["serialized"] not in sent
    assert "上一轮结果包含" not in sent
    assert "现在继续分析" in sent and "请继续" in sent


def test_post_consent_tool_forwarding_is_blocked_before_execution(world, tmp_path, monkeypatch):
    w = world
    result, _request, _events = _approved(
        w["consent"], w, fields=["合成分组"], level="L4", purpose="转发防护回归", row_start=0, row_count=2,
        run_id="guard-run",
    )
    raw_value = "甲组"
    assert raw_value in result["serialized"]
    events: list[dict] = []
    ctx = RunContext(
        dataset_id=w["dataset_id"], store=w["store"], artifacts=w["artifacts"], broker=w["broker"],
        audit=w["audit"], locale="zh", run_id="guard-run", consent=w["consent"], recipient=RECIPIENT,
        emit=events.append,
        disclosures={"call-approved": {"token": result["token"], "request_id": _request["id"], "grant_id": result["grant_id"]}},
        consent_approved=1,
    )
    monkeypatch.setitem(graph.RUNS, "guard-run", ctx)
    monkeypatch.setattr(graph, "TRACE", TraceStore(tmp_path / "traces"))
    monkeypatch.setattr(graph.settings, "max_tool_calls", 12)

    async def must_not_execute(*_args, **_kwargs):
        raise AssertionError("blocked tool was executed")

    monkeypatch.setattr(graph, "execute", must_not_execute)
    call = {
        "name": "sql_query",
        "args": {"sql": "SELECT '" + raw_value + "' AS leaked"},
        "id": "call-forward",
        "type": "tool_call",
    }
    update = asyncio.run(
        graph.tools_node({"run_id": "guard-run", "messages": [AIMessage(content="", tool_calls=[call])]})
    )
    assert ctx.tool_calls == 1
    assert ctx.executed[-1]["ok"] is False
    assert ctx.executed[-1]["error_code"] == "elevated_disclosure_tool_blocked"
    assert raw_value not in str(update["messages"][0].content)
    trace = graph.TRACE.read(w["dataset_id"])[-1]
    assert trace["tool"] == "sql_query" and trace["ok"] is False
    assert trace["error_code"] == "elevated_disclosure_tool_blocked"
    assert trace["args"] == {"_blocked": "elevated_disclosure_tool_blocked"}
    assert raw_value not in json.dumps(trace, ensure_ascii=False)
    assert raw_value not in json.dumps(events, ensure_ascii=False)
    assert raw_value not in ctx.executed[-1]["args"].values()


def test_minimal_standing_level_is_the_code_default():
    assert Settings.model_fields["privacy_level"].default == "L0"


def test_canonical_levels_do_not_leak_l3_labels_via_describe_column(world):
    """L0 is structure only; L1/L2 may describe distributions but never emit
    original category labels (those are L3+ content)."""
    csv = world["consent"].path.parent / "canonical-levels.csv"
    pd.DataFrame({
        "合成分组": ["甲组"] * 6 + ["乙组"] * 6 + ["丙组"],
        "合成分数": list(range(10, 75, 5)),
    }).to_csv(csv, index=False)
    meta = world["store"].ingest(csv, "合成分组档位测试")
    profile = world["store"].get_profile(meta.id, refresh=True)
    raw_labels = ("甲组", "乙组", "丙组")

    for level in ("L0", "L1", "L2"):
        broker = PrivacyBroker(level, alias_map=build_alias_map(profile, level))
        ctx = ToolContext(
            dataset_id=meta.id,
            store=world["store"],
            artifacts=world["artifacts"],
            broker=broker,
            locale="zh",
        )
        run = asyncio.run(execute("describe_column", {"column": "合成分组"}, ctx))
        assert run.ok
        payload = run.wire
        rendered = json.dumps(payload, ensure_ascii=False)
        for label in raw_labels:
            assert label not in rendered
        if level == "L0":
            assert "stats" not in payload and "top_values" not in payload and "unique" not in payload
        elif level == "L1":
            assert payload["top_values"] == []
        else:
            assert [v["value"] for v in payload["top_values"]] == ["c1", "c2"]

    numeric = asyncio.run(execute("describe_column", {"column": "合成分数"}, world["ctx"]))
    assert numeric.ok and "normality_p" not in numeric.wire


def test_disclosure_token_is_bound_to_issuing_run(world):
    result, _request, _events = _approved(world["consent"], world)
    with pytest.raises(ConsentError) as caught:
        world["consent"].verify_export(
            token=result["token"],
            serialized=result["serialized"],
            recipient=RECIPIENT,
            dataset_id=world["dataset_id"],
            version=world["store"].version(world["dataset_id"]),
            run_id="different-run",
        )
    assert caught.value.code == "token_run_mismatch"


def test_consent_metrics_use_recorded_outcomes_not_placeholders(world):
    manager = world["consent"]
    manager.record_run_outcome(
        run_id="ok-run", had_refusal=False, finished=True, level="L1",
        usage={"total_tokens": 80}, accuracy=0.9,
    )
    manager.record_run_outcome(
        run_id="refused-run", had_refusal=True, finished=True, level="L1",
        usage={"total_tokens": 120}, accuracy=0.8,
    )
    metrics = manager.metrics()
    assert metrics["tokens_by_level"]["L1"] == 200
    assert metrics["accuracy_by_level"]["L1"] == [0.9, 0.8]
    assert metrics["completion_rate_after_refusal"] == 1.0
    assert metrics["approval_preview_match_rate"] is None

    result, _request, _events = _approved(manager, world)
    manager.verify_export(
        token=result["token"], serialized=result["serialized"], recipient=RECIPIENT,
        dataset_id=world["dataset_id"], version=world["store"].version(world["dataset_id"]),
        run_id="run-syn",
    )
    with pytest.raises(ConsentError):
        manager.verify_export(
            token=result["token"], serialized=result["serialized"] + " ", recipient=RECIPIENT,
            dataset_id=world["dataset_id"], version=world["store"].version(world["dataset_id"]),
            run_id="run-syn",
        )
    verified = manager.metrics()
    assert verified["payload_mismatch_blocked"] == 1
    assert verified["approval_preview_match_rate"] == 0.5
    assert verified["remaining_tokens_after_revoke"] == 0
    assert verified["remaining_tokens_after_expiry"] == 0


def test_consent_api_cors_is_not_wildcard(monkeypatch):
    from fastapi.testclient import TestClient
    from dataagent import sidecar

    monkeypatch.setattr(sidecar, "TOKEN", "")
    client = TestClient(sidecar.app)
    denied = client.get("/api/tools", headers={"Origin": "https://evil.invalid"})
    assert denied.status_code == 200
    assert "access-control-allow-origin" not in denied.headers
    preflight = client.options(
        "/api/consent/requests",
        headers={"Origin": "https://evil.invalid", "Access-Control-Request-Method": "GET"},
    )
    assert preflight.status_code == 400
    assert "access-control-allow-origin" not in preflight.headers
    allowed = client.get("/api/tools", headers={"Origin": "http://localhost:5173"})
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5173"
