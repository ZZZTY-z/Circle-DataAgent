"""R11 t11 privacy/authorization repair regression tests.

All data and expected values are local synthetic fixtures.  No real sample
values, network, paid provider or real external service is used.
"""
from __future__ import annotations

import copy
import itertools
import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from dataagent.bi.errors import BIError
from dataagent.bi.service import BIService
from dataagent.bi.spec import validate_spec
from dataagent.bi.synthetic import COLUMNS, write_csv
from dataagent.store import DatasetStore


SENSITIVE_COLUMNS = ["手机号", "姓名", "身份证号", "内部密钥", "备注"]
SENSITIVE_TOKENS = [
    "手机号", "姓名", "身份证号", "内部密钥", "备注",
    "SYN-MOB-0001", "SYN-MOB-0002", "SYN-MOB-0003", "顾客甲", "顾客乙",
    "SYN-ID-0001", "SYN-ID-0002", "SYN-ID-0003",
    "SYN-SECRET-TOPSECRET", "SYN-EMAIL-a@example.invalid", "SYN-EMAIL-b@example.invalid",
]
EXPECTED_S1 = {"net_sales": "200.00", "orders": 2, "avg_order_value": "100.00", "purchasing_customers": 1}


def _cards(snapshot: dict) -> dict:
    metrics = snapshot["metrics"]
    return {
        "net_sales": metrics["net_sales"]["value"],
        "orders": metrics["orders"]["numeric"],
        "avg_order_value": metrics["avg_order_value"]["value"],
        "purchasing_customers": metrics["purchasing_customers"]["numeric"],
    }


def _row(order, date, customer, region, channel, amount, refund, status="已完成", phone="SYN-MOB-0001", name="顾客甲", idno="SYN-ID-0001", secret="SYN-SECRET-TOPSECRET", note="SYN-EMAIL-a@example.invalid"):
    return {
        "订单号": order, "订单日期": date, "客户ID": customer, "区域": region,
        "渠道": channel, "商品": "合成测试商品", "数量": 1, "金额": amount,
        "退款额": refund, "订单状态": status,
        "手机号": phone, "姓名": name, "身份证号": idno, "内部密钥": secret, "备注": note,
    }


def s1_rows_with_pii():
    return [
        _row("S1-ORD-A1", "2026-06-05", "S1-CUST-A", "华东", "渠道A", 60.0, 0.0),
        _row("S1-ORD-A1", "2026-06-05", "S1-CUST-A", "华东", "渠道A", 40.0, 0.0),
        _row("S1-ORD-A2", "2026-06-18", "S1-CUST-A", "华东", "渠道A", 120.0, 20.0, "部分退款", phone="SYN-MOB-0002", name="顾客乙", idno="SYN-ID-0002", note="SYN-EMAIL-b@example.invalid"),
        _row("S1-ORD-CANCEL", "2026-06-20", "S1-CUST-X", "华东", "渠道A", 500.0, 0.0, "已取消"),
        _row("S1-ORD-OTHER", "2026-06-21", "S1-CUST-Y", "华北", "渠道B", 999.0, 0.0),
        _row("S1-ORD-PREV", "2026-05-10", "S1-CUST-B", "华东", "渠道A", 160.0, 0.0),
        _row("S1-ORD-YOY", "2025-06-10", "S1-CUST-C", "华东", "渠道A", 100.0, 0.0),
    ]


@pytest.fixture()
def env(tmp_path):
    store = DatasetStore(tmp_path / "datasets")
    csv_path = write_csv(tmp_path / "s1_orders_pii.csv", s1_rows_with_pii(), COLUMNS + SENSITIVE_COLUMNS)
    meta = store.ingest(csv_path, "S1+受限列 合成订单")
    ticks = itertools.count(1)
    clock = lambda: "2026-07-01T00:00:%02dZ" % next(ticks)
    root = tmp_path / "bi"
    svc = BIService(store, root=root, clock=clock)
    return store, svc, meta, root, clock


def _safe_spec(svc: BIService, dataset_id: str) -> dict:
    draft = svc.draft(dataset_id, "华东渠道A经营看板")
    spec = copy.deepcopy(draft["draft_spec"])
    spec["filters"] = {"month": "2026-06", "regions": ["华东"], "channels": ["渠道A"]}
    return spec


def _all_text_under(root: Path) -> str:
    return "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in root.rglob("*") if p.is_file())


def _expect(risk: pytest.ExceptionInfo, code: str) -> None:
    assert risk.value.code == code
    assert risk.value.status == 422
    blob = json.dumps({"message": risk.value.message, "details": risk.value.details}, ensure_ascii=False)
    assert "SYN-MOB" not in blob and "SYN-ID" not in blob and "SYN-SECRET" not in blob


# R-02: restricted columns never even get named by schema / draft / planner.
def test_restricted_columns_are_absent_from_schema_and_draft(env):
    _store, svc, meta, _root, _clock = env
    schema = svc.get_schema(meta.id)
    schema_text = json.dumps(schema, ensure_ascii=False)
    for token in SENSITIVE_TOKENS:
        assert token not in schema_text
    assert schema["restricted_columns"]["count"] == 5
    assert schema["ready"] is True
    assert all(role["mapped"] not in SENSITIVE_COLUMNS for role in schema["roles"].values() if isinstance(role, dict))
    candidates = json.dumps(schema["roles"], ensure_ascii=False)
    assert "华东" in candidates or "区域" in schema_text
    for token in SENSITIVE_TOKENS:
        assert token not in candidates

    draft = svc.draft(meta.id, "合成草稿")
    draft_text = json.dumps(draft, ensure_ascii=False)
    for token in SENSITIVE_TOKENS:
        assert token not in draft_text
    assert set(draft["draft_spec"]["field_map"].values()) <= set(COLUMNS) | {None}
    assert draft["confirmation"]["grain"]["id"] == "order_line"
    assert draft["confirmation"]["missing"]


# R-03: the only provider payload is allowlisted public metadata.
def test_planner_provider_receives_public_metadata_only(env):
    _store, svc, meta, _root, _clock = env
    seen: list[dict] = []

    def spy(request: dict) -> str:
        seen.append(copy.deepcopy(request))
        return json.dumps({"name": "合成看板", "metrics": ["net_sales", "orders"]})

    result = svc.nl_plan(meta.id, "创建本月经营看板", provider=spy)
    assert result["llm_calls"] == 1 and result["draft_spec"]["metrics"] == ["net_sales", "orders"]
    assert len(seen) == 1
    payload = json.dumps(seen[0], ensure_ascii=False)
    for token in SENSITIVE_TOKENS:
        assert token not in payload, token
    digest_message = next(m["content"] for m in seen[0]["messages"] if "受控 Digest" in m["content"])
    metadata = json.loads(digest_message.split("\n", 1)[1])["metadata"]
    assert metadata["restricted_column_count"] == 5
    assert all(col not in SENSITIVE_COLUMNS for col in metadata["columns"])
    # Ordinary analysis never calls the injected provider at all.
    seen.clear()
    ordinary = svc.nl_plan(meta.id, "查看各区域销售情况", provider=spy)
    assert ordinary["intent"] is False and ordinary["llm_calls"] == 0 and seen == []


# R-01: any restricted/masked/hard-protected target is rejected at every entry.
@pytest.mark.parametrize("restricted", ["手机号", "姓名", "身份证号", "内部密钥", "备注"])
def test_field_map_cannot_repoint_to_restricted_or_masked_column(env, restricted):
    store, svc, meta, root, _clock = env
    draft = svc.draft(meta.id, "合成草稿")
    malicious = copy.deepcopy(draft["draft_spec"])
    malicious["field_map"]["region"] = restricted
    malicious["name"] = "恶意重映射"
    before = set(root.rglob("*"))
    with pytest.raises(BIError) as risk:
        svc.create_dashboard(malicious)
    _expect(risk, "field_forbidden")
    assert not (set(root.rglob("*")) - before) or all(p.is_dir() for p in (set(root.rglob("*")) - before))
    stats = svc.metrics()
    assert stats["cache"]["misses"] == 0 and stats["snapshots_generated"] == 0
    assert svc.list_dashboards() == []
    # Direct validator (the save/load gate) rejects the same spec.
    _m, df, version = svc._load_df(meta.id)
    schema = {"dataset_id": meta.id, "dataset_name": meta.name, "data_version": version, "df": df,
              "columns": [c for c in COLUMNS if c in df.columns], "months": ["2025-06", "2026-05", "2026-06"]}
    with pytest.raises(BIError) as direct:
        validate_spec(malicious, schema=schema)
    _expect(direct, "field_forbidden")


def test_rejected_field_map_never_reaches_disk_or_persisted_artifacts(env):
    store, svc, meta, root, _clock = env
    draft = svc.draft(meta.id, "合成草稿")
    malicious = copy.deepcopy(draft["draft_spec"])
    malicious["field_map"].update({"region": "姓名", "channel": "手机号", "customer_id": "身份证号", "order_id": "内部密钥", "status": "备注"})
    with pytest.raises(BIError) as risk:
        svc.create_dashboard(malicious)
    _expect(risk, "field_forbidden")
    leaked = _all_text_under(root)
    for token in SENSITIVE_TOKENS:
        assert token not in leaked, token
    # A legitimate dashboard with the same service still computes S1 correctly.
    safe = _safe_spec(svc, meta.id)
    created = svc.create_dashboard(safe)
    snap = created["snapshot"]
    assert _cards(snap) == EXPECTED_S1
    disk = _all_text_under(root)
    for token in SENSITIVE_TOKENS:
        assert token not in disk, token
    exported = svc.report(snap["snapshot_id"], confirmed=True)
    for token in SENSITIVE_TOKENS:
        assert token not in exported["html"], token
    assert "200.00" in exported["html"] and "200" in exported["html"]


# R-01 legacy/tampered artifacts: wrong policy marker => unusable and purged.
def test_legacy_artifacts_are_purged_and_tampered_snapshots_fail_closed(env):
    store, svc, meta, root, clock = env
    created = svc.create_dashboard(_safe_spec(svc, meta.id))
    snap_id = created["snapshot"]["snapshot_id"]
    cache_files = sorted((root / "cache").glob("*.json"))
    snap_files = sorted((root / "principals").glob("*/snapshots/*.json"))
    assert cache_files and snap_files and any(p.name == f"{snap_id}.json" for p in snap_files)
    cache_file = next(p for p in cache_files if p.name != "index.json")
    snap_file = next(p for p in snap_files if p.name == f"{snap_id}.json")

    # Marker retained => legitimate frozen snapshot still readable.
    assert svc.get_snapshot(snap_id)["field_policy_version"] == "bi-public-business-fields/2"
    assert "SYN-MOB-0001" not in export_html(svc, snap_id)
    # Tamper with content while keeping a valid marker: value scan rejects.
    original = snap_file.read_text(encoding="utf-8")
    tampered = json.loads(original)
    tampered["snapshot"]["title"] = "SYN-MOB-0001"
    snap_file.write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")
    for call in (lambda: svc.get_snapshot(snap_id), lambda: svc.report(snap_id, confirmed=True)):
        with pytest.raises(BIError) as risk:
            call()
        _expect(risk, "field_forbidden")
    snap_file.write_text(original, encoding="utf-8")

    # Legacy/corrupted cache and snapshots lacking the marker are removed at startup.
    legacy_cache = root / "cache" / ("legacy_" + "0" * 64 + ".json")
    legacy_snap = snap_file.parent / ("snap_" + "0" * 24 + ".json")
    legacy_cache.write_text(json.dumps({"dataset_id": meta.id, "record": {"snapshot": {"scope": {"regions": ["SYN-MOB-0001"]}}}}, ensure_ascii=False), encoding="utf-8")
    legacy_snap.write_text(json.dumps({"principal": svc.principal, "snapshot": {"title": "SYN-MOB-0001"}}, ensure_ascii=False), encoding="utf-8")
    # A validly-marked cache entry whose marker is later altered is a miss after restart.
    old_cache = json.loads(cache_file.read_text(encoding="utf-8"))
    old_cache["field_policy_version"] = "legacy-no-policy"
    cache_file.write_text(json.dumps(old_cache, ensure_ascii=False), encoding="utf-8")
    restarted = BIService(store, root=root, clock=clock)
    assert not legacy_cache.exists() and not legacy_snap.exists()
    assert not cache_file.exists(), "mis-marked cache must not be reused"
    assert snap_file.exists(), "legitimate marked snapshot is not a legacy artifact"
    fresh = restarted.preview_dashboard(created["dashboard"]["dashboard_id"], _safe_spec(restarted, meta.id))
    assert fresh["snapshot"]["cache"]["hit"] is False
    assert fresh["snapshot"]["snapshot_id"] != snap_id
    assert _cards(fresh["snapshot"]) == EXPECTED_S1


def export_html(svc: BIService, snapshot_id: str) -> str:
    return svc.report(snapshot_id, confirmed=True)["html"]


def test_pre_policy_malicious_saved_dashboard_is_blocked_without_echo(env):
    _store, svc, meta, root, clock = env
    created = svc.create_dashboard(_safe_spec(svc, meta.id))
    did = created["dashboard"]["dashboard_id"]
    record = json.loads((svc._dash_dir() / f"{did}.json").read_text(encoding="utf-8"))
    legacy_id = "dash_legacybad001"
    legacy_spec = copy.deepcopy(record["spec"])
    legacy_spec["field_map"].update({"region": "手机号", "channel": "姓名"})
    legacy_spec["name"] = "旧版可疑看板"
    legacy_record = copy.deepcopy(record)
    legacy_record["dashboard_id"] = legacy_id
    legacy_record["spec"] = legacy_spec
    legacy_record["last_snapshot_id"] = None
    (svc._dash_dir() / f"{legacy_id}.json").write_text(json.dumps(legacy_record, ensure_ascii=False), encoding="utf-8")
    restarted = BIService(_store, root=root, clock=clock)
    opened = restarted.open_dashboard(legacy_id)
    assert opened["snapshot"] is None and opened["validation"]["ok"] is False
    assert opened["validation"]["code"] == "field_forbidden"
    assert opened["snapshot_state"] == {"valid": False, "reason": "field_forbidden"}
    text = json.dumps(opened, ensure_ascii=False)
    for token in SENSITIVE_TOKENS:
        assert token not in text, token
    # Preview/edit/save of the legacy record fail closed as well.
    legacy_spec["dashboard_id"] = legacy_id
    with pytest.raises(BIError) as risk:
        restarted.preview_dashboard(legacy_id, legacy_spec)
    assert risk.value.code == "field_forbidden"
    with pytest.raises(BIError) as risk2:
        restarted.update_dashboard(legacy_id, legacy_spec)
    assert risk2.value.code == "field_forbidden"
    assert len(restarted.audit_entries()) >= 1


# R-04: L3 denies every metadata/read/compute/audit/export surface, without provider call.
def test_l3_denies_all_bi_surfaces_and_does_not_call_provider(env):
    _store, svc, meta, _root, _clock = env
    spec = _safe_spec(svc, meta.id)
    created = svc.create_dashboard(spec)
    did = created["dashboard"]["dashboard_id"]
    sid = created["snapshot"]["snapshot_id"]
    spec["dashboard_id"] = did
    calls: list[dict] = []
    svc.set_privacy_provider(lambda: "L3")

    probes = [
        lambda: svc.get_schema(meta.id), lambda: svc.draft(meta.id),
        lambda: svc.nl_plan(meta.id, "创建经营看板", provider=lambda req: calls.append(req) or "{}"),
        lambda: svc.create_dashboard(copy.deepcopy(spec)), lambda: svc.list_dashboards(),
        lambda: svc.open_dashboard(did), lambda: svc.preview_dashboard(did, copy.deepcopy(spec)),
        lambda: svc.update_dashboard(did, copy.deepcopy(spec)), lambda: svc.delete_dashboard(did),
        lambda: svc.get_snapshot(sid), lambda: svc.report(sid), lambda: svc.report(sid, confirmed=True),
        lambda: svc.audit_entries(), lambda: svc.audit_entries(scope="admin"),
    ]
    for probe in probes:
        with pytest.raises(BIError) as risk:
            probe()
        assert risk.value.code == "local_access_denied" and risk.value.status == 403
    assert calls == []
    # A denied report is not mislabelled as exported.
    assert not any(e.get("event") == "export_local_confirmed" for e in _audit_lines(_root))
    # L2 can compute locally again after the denial; data itself was untouched.
    svc.set_privacy_provider(lambda: "L2")
    again = svc.preview_dashboard(did, copy.deepcopy(spec))
    assert _cards(again["snapshot"]) == EXPECTED_S1


def _audit_lines(root: Path) -> list[dict]:
    path = root / "audit.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# R-05: default audit is self-only; explicit internal admin scope may see all.
def test_audit_is_scoped_to_principal_by_default(env):
    store, svc, meta, _root, clock = env
    spec = _safe_spec(svc, meta.id)
    created = svc.create_dashboard(spec)
    sid = created["snapshot"]["snapshot_id"]
    bob = svc.for_principal("bob")
    bob_spec = _safe_spec(bob, meta.id)
    bob_created = bob.create_dashboard(bob_spec)
    bob_sid = bob_created["snapshot"]["snapshot_id"]
    bob.get_snapshot(bob_sid)
    own = svc.audit_entries(500)
    assert own and all(entry.get("principal") == svc.principal for entry in own)
    blob = json.dumps(own, ensure_ascii=False)
    assert bob.principal not in blob
    assert not any(entry.get("snapshot_id") == bob_sid for entry in own)
    assert all("prev_hash" not in entry for entry in own)
    bob_entries = bob.audit_entries(500)
    assert bob_entries and all(entry.get("principal") == bob.principal for entry in bob_entries)
    assert not any(entry.get("snapshot_id") == sid for entry in bob_entries)
    admin = svc.audit_entries(500, scope="admin")
    assert {entry.get("principal") for entry in admin} >= {svc.principal, "bob"}
    with pytest.raises(BIError) as risk:
        svc.audit_entries(scope="other")
    assert risk.value.code == "invalid_request"


# R-06: HTTP export confirmation is a real boolean, not any truthy value.
def test_http_export_requires_strict_boolean_confirmation(env, monkeypatch):
    from dataagent import sidecar
    from dataagent.bi.routes import router

    _store, svc, meta, root, _clock = env
    sid = svc.create_dashboard(_safe_spec(svc, meta.id))["snapshot"]["snapshot_id"]
    monkeypatch.setattr(sidecar, "BISVC", svc)
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    for bad in ("false", "true", "True", "1", 1, 0, ["true"], {"confirmed": True}, None):
        response = client.post("/api/bi/reports/export", json={"snapshot_id": sid, "confirmed": bad, "recipient": "local_file"})
        assert response.status_code == 422, (bad, response.text)
    missing = client.post("/api/bi/reports/export", json={"snapshot_id": sid, "recipient": "local_file"})
    assert missing.status_code == 422 and missing.json()["detail"]["code"] == "confirmation_required"
    # No invalid attempt may have been recorded as a confirmed local export.
    events = [e.get("event") for e in _audit_lines(root)]
    confirmed = [e for e in _audit_lines(root) if e.get("event") == "export_local_confirmed"]
    assert confirmed == [] and "confirmed" not in " ".join(str(x) for x in events)
    good = client.post("/api/bi/reports/export", json={"snapshot_id": sid, "confirmed": True, "recipient": "local_file"})
    assert good.status_code == 200 and good.json()["preview"] is False
    assert "200.00" in good.json()["html"] and "SYN-MOB-0001" not in good.json()["html"]
    confirmed = [e for e in _audit_lines(root) if e.get("event") == "export_local_confirmed"]
    assert len(confirmed) == 1
    # Direct service boundary is equally strict.
    for bad in ("false", "true", 1, 0, ["x"], {"x": 1}, None):
        with pytest.raises(BIError) as risk:
            svc.report(sid, confirmed=bad)
        assert risk.value.code == "invalid_request" and risk.value.status == 422
    cloud = client.post("/api/bi/reports/export", json={"snapshot_id": sid, "confirmed": True, "recipient": "cloud"})
    assert cloud.status_code == 403


# R-07: L0 -> L1 -> L0 must not resurrect pre-downgrade snapshots/caches.
def test_privacy_level_roundtrip_does_not_resurrect_old_snapshot(env):
    _store, svc, meta, _root, _clock = env
    spec = _safe_spec(svc, meta.id)
    created = svc.create_dashboard(spec)
    did = created["dashboard"]["dashboard_id"]
    old = created["snapshot"]
    spec["dashboard_id"] = did
    fp_l0 = old["authz_fingerprint"]
    level = {"value": "L0"}
    svc.set_privacy_provider(lambda: level["value"])
    # baseline hit at L0 is allowed and has the same identity
    warm = svc.preview_dashboard(did, copy.deepcopy(spec))
    assert warm["snapshot"]["cache"]["hit"] is True
    assert warm["snapshot"]["snapshot_id"] == old["snapshot_id"]

    level["value"] = "L1"
    at_l1 = svc.preview_dashboard(did, copy.deepcopy(spec))
    l1_snap = at_l1["snapshot"]
    assert l1_snap["cache"]["hit"] is False and l1_snap["snapshot_id"] != old["snapshot_id"]
    assert l1_snap["authz_fingerprint"] != fp_l0
    with pytest.raises(BIError) as risk:
        svc.get_snapshot(old["snapshot_id"])
    assert risk.value.code == "stale_authorization" and risk.value.status == 410

    level["value"] = "L0"
    fp_back = svc.authz_fingerprint(meta.id)
    assert fp_back != fp_l0 and fp_back != l1_snap["authz_fingerprint"]
    for stale_id in (old["snapshot_id"], l1_snap["snapshot_id"]):
        with pytest.raises(BIError) as risk:
            svc.get_snapshot(stale_id)
        assert risk.value.code == "stale_authorization" and risk.value.status == 410
        with pytest.raises(BIError) as risk2:
            svc.report(stale_id, confirmed=True)
        assert risk2.value.code == "stale_authorization"
    reopened = svc.open_dashboard(did)
    assert reopened["snapshot"] is None
    assert reopened["snapshot_state"] == {"valid": False, "reason": "stale_authorization"}
    fresh = svc.preview_dashboard(did, copy.deepcopy(spec))
    assert fresh["snapshot"]["cache"]["hit"] is False
    assert fresh["snapshot"]["snapshot_id"] not in {old["snapshot_id"], l1_snap["snapshot_id"]}
    assert fresh["snapshot"]["generated_at"] not in {old["generated_at"], l1_snap["generated_at"]}
    assert fresh["snapshot"]["authz_fingerprint"] == fp_back
    assert _cards(fresh["snapshot"]) == EXPECTED_S1
    exported = svc.report(fresh["snapshot"]["snapshot_id"], confirmed=True)
    assert fresh["snapshot"]["snapshot_id"] in exported["html"]
    assert "200.00" in exported["html"]
