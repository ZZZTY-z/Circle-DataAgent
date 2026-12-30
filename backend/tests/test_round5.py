from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pandas as pd
import pytest

from dataagent.artifacts import ArtifactStore
from dataagent.demo import make_demo_csv
from dataagent.privacy import AliasMap, AuditLog, PrivacyBroker, build_alias_map, verify_audit_file
from dataagent.profiling import _is_pii, build_digest, round_sig
from dataagent.store import DatasetStore
from dataagent.tools import registry
from dataagent.tools.registry import ToolContext, execute, openai_tools
from dataagent.trace import TraceStore


@pytest.fixture(scope="module")
def base_ctx(tmp_path_factory) -> ToolContext:
    root = tmp_path_factory.mktemp("r5")
    store = DatasetStore(root / "datasets")
    artifacts = ArtifactStore(root / "artifacts")
    csv_path = make_demo_csv(root / "demo.csv", rows=700, seed=11)
    meta = store.ingest(csv_path, "示例销售数据")
    profile = store.get_profile(meta.id, refresh=True)
    broker = PrivacyBroker("aggregate", alias_map=build_alias_map(profile, "aggregate"))
    return ToolContext(dataset_id=meta.id, store=store, artifacts=artifacts, broker=broker, locale="zh")


def ctx_at(base: ToolContext, level: str) -> ToolContext:
    profile = base.profile()
    return ToolContext(
        dataset_id=base.dataset_id,
        store=base.store,
        artifacts=base.artifacts,
        broker=PrivacyBroker(level, min_cell=5, alias_map=build_alias_map(profile, level)),
        locale="zh",
    )


def run(ctx: ToolContext, name: str, **args):
    result = asyncio.run(execute(name, args, ctx))
    assert result.ok, f"{name} failed: {result.error}"
    return result


def test_pii_classifier_covers_round5_gaps():
    df = pd.DataFrame(
        {
            "客户姓名": ["张三", "李四", "王五", "赵六"],
            "昵称": ["小张", "小李", "小王", "小赵"],
            "用户ID": ["u1", "u2", "u3", "u4"],
            "用户签名": ["a", "b", "c", "d"],
            "头像URL": [
                "https://cdn.example.com/avatar/1.jpg",
                "https://cdn.example.com/avatar/2.jpg",
                "https://cdn.example.com/avatar/3.jpg",
                "https://cdn.example.com/avatar/4.jpg",
            ],
            "店铺ID": ["s1", "s2", "s3", "s4"],
            "店铺名字": ["好店A", "好店B", "好店C", "好店D"],
            "手机号": ["13800000001", "13800000002", "13800000003", "13800000004"],
            "订单号": ["o1", "o2", "o3", "o4"],
        }
    )
    flags = {c: _is_pii(c, df[c]) for c in df.columns}
    for column in ("客户姓名", "昵称", "用户ID", "用户签名", "头像URL", "店铺ID", "手机号"):
        assert flags[column], f"{column} should be classified as PII"
    # business/object labels and order numbers are not personal PII
    assert not flags["店铺名字"]
    assert not flags["订单号"]


def test_schema_level_offers_only_structure_tools():
    names = {t["function"]["name"] for t in openai_tools("schema")}
    # R14: local processing/plotting tools are allowed at L0/schema because the
    # model only receives a structural receipt, never data values; all value
    # disclosure tools (statistics/models/free SQL) remain excluded.
    expected = set(registry.SCHEMA_LEVEL_TOOLS) | set(registry.L0_LOCAL_TOOLS)
    assert names == expected
    assert "sql_query" not in names and "train_tree" not in names and "quality_report" not in names
    assert len(openai_tools("aggregate")) >= 50


def test_schema_level_tools_carry_no_statistics(base_ctx: ToolContext):
    sctx = ctx_at(base_ctx, "schema")
    digest = run(sctx, "describe_dataset").wire
    for column in digest["columns"]:
        assert "stats" not in column
        assert "top" not in column
        assert "missing_pct" not in column
        assert "flags" not in column
    assert digest["dataset"] == {"rows": 700, "cols": 11}
    assert "correlations" not in digest
    assert "associations" not in digest
    assert all(issue["value"] is None for issue in digest["quality_issues"])
    text = json.dumps(digest, ensure_ascii=False)
    assert "客户姓名" not in text and "手机号" not in text
    assert "销售额" in text  # non-PII schema names remain usable

    detail = run(sctx, "describe_column", column="客户姓名").wire
    assert detail["redacted"] is True
    assert detail["column"] != "客户姓名"
    assert "n" not in detail and "stats" not in detail and "top_values" not in detail

    # schema/L0 toolFilter is enforced at execution time as well:
    # structure-level tools and local-compute tools run (local compute returns
    # a structural receipt only), while statistics/model/SQL tools are rejected.
    allowed = run(sctx, "describe_column", column="销售额")
    assert allowed.wire["column"] == "销售额"
    assert "stats" not in allowed.wire
    local_agg = asyncio.run(execute("aggregate", {"group_by": ["地区"], "value_columns": ["销售额"]}, sctx))
    assert local_agg.ok and local_agg.wire.get("local_only") is True
    assert "top" not in local_agg.wire and "stats" not in local_agg.wire
    for name, args in (
        ("sql_query", {"sql": "SELECT COUNT(*) FROM data"}),
        ("correlation_matrix", {}),
        ("train_tree", {"target": "是否流失"}),
    ):
        blocked = asyncio.run(execute(name, args, sctx))
        assert not blocked.ok and "隐私" in (blocked.error or ""), name


def test_strict_level_coarsens_and_hides_top(base_ctx: ToolContext):
    actx = ctx_at(base_ctx, "aggregate")
    tctx = ctx_at(base_ctx, "strict")
    agg = run(actx, "describe_dataset").wire
    strict = run(tctx, "describe_dataset").wire
    assert strict["dataset"]["name"] == "<dataset>"
    assert all("top" not in c for c in strict["columns"])
    assert all(c["name"].startswith("f") for c in strict["columns"])
    text = json.dumps(strict, ensure_ascii=False)
    assert "客户姓名" not in text and "销售额" not in text and "示例销售数据" not in text

    agg_cols = agg["columns"]
    strict_cols = strict["columns"]
    assert len(agg_cols) == len(strict_cols)
    idx = next(i for i, c in enumerate(agg_cols) if c["name"] == "销售额")
    assert strict_cols[idx]["stats"]["mean"] == round_sig(
        agg_cols[idx]["stats"]["mean"], 2
    )

    region = run(tctx, "describe_column", column="地区").wire
    assert region["top_values"] == []


def test_freeform_sql_is_outside_the_model_tool_boundary(base_ctx: ToolContext):
    """Free SQL can reconstruct row-level values with aggregates; hide and deny it."""
    for level in ("L0", "L1", "L2", "aggregate", "strict", "schema"):
        assert "sql_query" not in {t["function"]["name"] for t in openai_tools(level)}

    probes = (
        "SELECT 地区, COUNT(*) AS n FROM data GROUP BY 地区",
        "SELECT 数值, COUNT(*) AS n FROM data GROUP BY 数值",
        "SELECT MIN(密码) AS m FROM data",
        "SELECT * FROM data LIMIT 5",
    )
    for level in ("L0", "L1", "L2"):
        tctx = ctx_at(base_ctx, level)
        for sql in probes:
            denied = asyncio.run(execute("sql_query", {"sql": sql}, tctx))
            assert not denied.ok
            assert denied.error_code == "disclosure_level_denied"
            assert "模型不可调用 sql_query" in (denied.error or "")
            assert denied.wire == {}


def test_quality_report_metrics_and_pii_issue_values(base_ctx: ToolContext):
    wire = run(base_ctx, "quality_report").wire
    assert wire["metrics"]
    pii_aliases = {m["column"] for m in wire["metrics"] if m["pii"]}
    assert pii_aliases, "demo dataset has PII columns"
    assert "客户姓名" not in json.dumps(wire, ensure_ascii=False)
    for metric in wire["metrics"]:
        assert {"n_total", "n_valid", "n_missing", "missing_pct", "n_unique"} <= set(metric)
    for issue in wire["issues"]:
        if issue["column"] in pii_aliases:
            assert issue.get("value") is None


def test_clean_data_returns_rules_and_evidence(base_ctx: ToolContext):
    result = run(base_ctx, "clean_data", missing="auto", duplicates=True, outlier="none")
    wire = result.wire
    assert "rules" in wire and "rule_evidence" in wire
    assert wire["rules"]["missing_auto_drop_threshold_pct"] == 60
    assert wire["rule_evidence"]["missing_mode"] == "auto"
    assert wire["rule_evidence"]["outlier_mode"] == "none"
    assert wire["original_unchanged"] is True


def test_aggregate_suppresses_small_groups(base_ctx: ToolContext):
    wire = run(base_ctx, "aggregate", group_by=["地区"], value_columns=["销售额"], agg="mean").wire
    assert wire["min_cell"] == 5
    assert "suppressed_small_groups" in wire
    for row in wire["top"]:
        assert int(row[-1]) >= 5


def test_small_cell_suppression_rules():
    broker = PrivacyBroker("aggregate", min_cell=5)
    assert broker.sanitize({"n": 3, "mean": 1.0}) == {"suppressed": True, "reason": "small_sample"}
    assert broker.sanitize({"v": "x", "n": 2}) == {"suppressed": True, "reason": "small_sample"}
    assert broker.sanitize({"v": "x", "count": 2}) == {"suppressed": True, "reason": "small_sample"}
    kept = broker.sanitize({"v": "x", "count": 9})
    assert kept == {"v": "x", "count": 9}
    # hard floor: min_cell cannot be configured below 5
    assert PrivacyBroker("aggregate", min_cell=2).min_cell == 5


def test_audit_hash_chain_and_tamper(tmp_path: Path):
    log = AuditLog(tmp_path / "audit")
    log.record(
        run_id="r1",
        kind="digest",
        payload_text='{"system":"prompt body"}',
        tokens=10,
        level="aggregate",
        extra={"digest_sha256": "abc", "payload_type": "system_prompt"},
    )
    log.record(
        run_id="r1",
        kind="tool",
        tool="sql_query",
        payload={"query_result": {"row_count": 3}},
        tokens=5,
        level="aggregate",
        extra={"data_value_touched": False},
    )
    path = next((tmp_path / "audit").glob("audit-*.jsonl"))
    ok, count, err = verify_audit_file(path)
    assert ok and count == 2 and err == ""

    raw = path.read_text(encoding="utf-8")
    assert "prompt body" not in raw  # payload text is hashed, never stored
    entries = log.recent(10)
    assert all(e.get("payload_sha256") and e.get("record_hash") for e in entries)
    assert entries[0]["digest_sha256"] == "abc"

    # tampering with any field breaks the hash chain
    path.write_text(raw.replace('"tokens": 5', '"tokens": 999'), encoding="utf-8")
    ok2, _, err2 = verify_audit_file(path)
    assert not ok2 and "record_hash mismatch" in err2


def test_trace_entries_carry_hashes_and_counts(tmp_path: Path):
    trace = TraceStore(tmp_path / "traces")
    trace.append(
        "ds1",
        tool="sql_query",
        args={"sql": "SELECT COUNT(*) FROM data"},
        ok=True,
        summary="done",
        run_id="r1",
        result_sha256="deadbeef",
        rows_returned=2,
        row_count=7,
        error_code="",
    )
    entry = trace.read("ds1")[0]
    assert entry["result_sha256"] == "deadbeef"
    assert entry["rows_returned"] == 2 and entry["row_count"] == 7
    assert len(entry["args_sha256"]) == 64
    assert entry["dataset_id"] == "ds1"


def test_aggregate_rejects_pii_value_column_before_execution(base_ctx: ToolContext):
    ctx = ctx_at(base_ctx, "L1")
    result = asyncio.run(
        execute("aggregate", {"group_by": ["地区"], "value_columns": ["手机号"], "agg": "max"}, ctx)
    )
    assert not result.ok
    assert "隐私" in (result.error or "")
    assert result.wire == {}


def test_hard_protected_columns_are_redacted_from_describe_and_digest(tmp_path: Path):
    from dataagent.consent import is_hard_protected

    df = pd.DataFrame(
        {
            "部门": ["研发", "销售", "研发", "销售", "研发", "销售"],
            "密码": [910001, 910002, 910003, 910004, 910005, 910006],
            "API密钥": ["synthetic-a", "synthetic-b", "synthetic-c", "synthetic-d", "synthetic-e", "synthetic-f"],
        }
    )
    csv_path = tmp_path / "hard.csv"
    df.to_csv(csv_path, index=False)
    store = DatasetStore(tmp_path / "datasets")
    meta = store.ingest(csv_path, "安全测试")
    profile = store.get_profile(meta.id, refresh=True)
    digest = build_digest(profile, build_alias_map(profile, "L2"), "L2")
    redacted = [c for c in digest["columns"] if c.get("redacted")]
    assert len(redacted) >= 2
    assert all("stats" not in c for c in redacted)
    for name in ("密码", "API密钥"):
        assert is_hard_protected(name)
    broker = PrivacyBroker("L1", alias_map=build_alias_map(profile, "L1"))
    ctx = ToolContext(dataset_id=meta.id, store=store, artifacts=ArtifactStore(tmp_path / "artifacts"), broker=broker)
    result = asyncio.run(execute("describe_column", {"column": "密码"}, ctx))
    assert result.ok and result.wire["redacted"] is True
    wire = broker.wire_payload(result)
    assert wire["redacted"] is True and "stats" not in wire
    assert "910001" not in json.dumps(wire, ensure_ascii=False)


def test_l1_aggregate_group_labels_are_anonymised(base_ctx: ToolContext):
    ctx = ctx_at(base_ctx, "L1")
    result = run(ctx, "aggregate", group_by=["地区"], value_columns=["销售额"], agg="mean")
    assert all(str(row[0]).startswith("group_") for row in result.wire["top"])
    assert ctx.broker.alias_map.has_value_aliases


def test_l3_labels_are_scoped_to_approved_rows():
    from dataagent.consent import ConsentManager

    df = pd.DataFrame({"组别": ["A", "A", "A", "A", "B", "B"], "分数": [1, 2, 3, 4, 5, 6]})
    manager = ConsentManager(Path(__import__("tempfile").mkdtemp()))
    payload = manager._build_payload(df, "d", "v", "L3", ["组别"], 4, 2, lambda _n: False)
    assert payload["columns"]["组别"]["labels"] == ["B"]


def test_denial_cannot_be_retried_at_another_level():
    from dataagent.consent import ConsentManager

    manager = ConsentManager(Path(__import__("tempfile").mkdtemp()))
    manager._denials.append(
        {"dataset_id": "d", "version": "v", "level": "L4", "recipient": "r", "fields": ["组别"], "reason_code": "user_denied"}
    )
    assert manager._denied_by_existing(dataset_id="d", version="v", level="L3", fields=["组别"], recipient="r") is not None


def test_corrupt_consent_state_fails_closed_and_short_masks_do_not_leak(tmp_path: Path):
    from dataagent.consent import ConsentError, ConsentManager, mask_value, is_hard_protected

    assert is_hard_protected("API密钥") and is_hard_protected("银行账号") and is_hard_protected("验证码")
    assert mask_value("AB") == "***"
    assert mask_value(1234567) == "***"
    (tmp_path / "consent-state.json").write_text("{damaged", encoding="utf-8")
    manager = ConsentManager(tmp_path)
    assert manager.has_disclosure_history("any-dataset") is True
    with pytest.raises(ConsentError) as exc:
        asyncio.run(
            manager.request_access(
                store=None, dataset_id="d", fields=["x"], level="L4", purpose="synthetic test purpose",
                recipient="r", external_api=False,
            )
        )
    assert exc.value.code == "state_unreadable"


@pytest.mark.parametrize("kind", ["numeric", "long", "placeholder-shaped"])
def test_compare_groups_never_returns_raw_labels_at_standing_tiers(tmp_path: Path, kind: str):
    from dataagent.consent import ConsentManager

    if kind == "numeric":
        labels = [101, 102]
    elif kind == "long":
        labels = ["LONGSECRET_A_" + "x" * 180, "LONGSECRET_B_" + "y" * 180]
    else:
        labels = ["c1", "c2"]
    df = pd.DataFrame(
        {
            "组别": [labels[i % 2] for i in range(12)],
            "销售额": [10, 12, 11, 13, 14, 16, 30, 33, 31, 35, 37, 39],
        }
    )
    csv_path = tmp_path / "groups.csv"
    df.to_csv(csv_path, index=False)
    store = DatasetStore(tmp_path / "datasets")
    meta = store.ingest(csv_path, "合成测试")
    profile = store.get_profile(meta.id, refresh=True)
    for level in ("L1", "L2"):
        broker = PrivacyBroker(level, alias_map=build_alias_map(profile, level))
        ctx = ToolContext(dataset_id=meta.id, store=store, artifacts=ArtifactStore(tmp_path / "artifacts"), broker=broker)
        result = asyncio.run(execute("compare_groups", {"value_column": "销售额", "group_column": "组别"}, ctx))
        assert result.ok, result.error
        wire = broker.wire_payload(result)
        serialized = json.dumps(wire, ensure_ascii=False)
        assert all(str(label) not in serialized for label in labels)
        assert all(str(g["group"]).startswith("cat_") for g in wire["groups"])
    assert ConsentManager(tmp_path / "consent").has_disclosure_history("not-ingested") is False


@pytest.mark.parametrize(
    "state",
    [
        {},
        {"grants": "oops", "denials": {"x": 1}, "metrics": []},
        {"schema": "circle-consent-v1", "grants": None, "denials": None, "metrics": {}},
        {"schema": "circle-consent-v1", "grants": [{"grant_id": "x"}], "denials": [], "metrics": {}},
        {"schema": "circle-consent-v1", "grants": [], "denials": [{"dataset_id": 1}], "metrics": {}},
        {"schema": "circle-consent-v1", "grants": [], "denials": [], "metrics": []},
    ],
)
def test_malformed_consent_schema_fails_closed(tmp_path: Path, state):
    from dataagent.consent import ConsentError, ConsentManager

    (tmp_path / "consent-state.json").write_text(json.dumps(state), encoding="utf-8")
    manager = ConsentManager(tmp_path)
    assert manager._load_error is True
    assert manager.has_disclosure_history("any") is True
    with pytest.raises(ConsentError) as exc:
        asyncio.run(
            manager.request_access(
                store=None, dataset_id="d", fields=["x"], level="L4", purpose="synthetic test purpose",
                recipient="r", external_api=False,
            )
        )
    assert exc.value.code == "state_unreadable"


def test_valid_empty_consent_state_is_not_mistaken_for_corruption(tmp_path: Path):
    from dataagent.consent import ConsentManager

    state = {"schema": "circle-consent-v1", "updated_at": "2026-01-01T00:00:00+00:00", "grants": [], "denials": [], "metrics": {}}
    (tmp_path / "consent-state.json").write_text(json.dumps(state), encoding="utf-8")
    manager = ConsentManager(tmp_path)
    assert manager._load_error is False
    assert manager.has_disclosure_history("any") is False


def test_label_anonymisation_is_not_starved_by_high_cardinality_prefix(tmp_path: Path):
    """A large unique ID column before the group column must not exhaust aliases."""
    df = pd.DataFrame(
        {
            "编号": [f"T{i:05d}" for i in range(10050)],
            "组码": [101 if i % 2 == 0 else 102 for i in range(10050)],
            "指标": [float(10 + i % 7) for i in range(10050)],
        }
    )
    csv_path = tmp_path / "high-cardinality.csv"
    df.to_csv(csv_path, index=False)
    store = DatasetStore(tmp_path / "datasets")
    meta = store.ingest(csv_path, "合成高基数列测试")
    profile = store.get_profile(meta.id, refresh=True)
    for level in ("L1", "L2"):
        broker = PrivacyBroker(level, alias_map=build_alias_map(profile, level))
        ctx = ToolContext(dataset_id=meta.id, store=store, artifacts=ArtifactStore(tmp_path / "artifacts"), broker=broker)
        result = asyncio.run(execute("compare_groups", {"value_column": "指标", "group_column": "组码"}, ctx))
        assert result.ok, result.error
        wire = broker.wire_payload(result)
        labels = [str(g["group"]) for g in wire["groups"]]
        assert len(labels) == 2
        assert all(label.startswith("cat_") for label in labels)
        assert not any(label in ("101", "102") for label in labels)


def test_ascii_cell_labels_are_anonymised_inside_chinese_and_stat_style_text():
    aliases = AliasMap()
    aliases.add_value("A", "cat_1")
    aliases.add_value("101", "cat_2")
    assert aliases.scrub_value_text("类别A组，组码101的值") == "类别cat_1组，组码cat_2的值"
    assert aliases.scrub_value_text("组码=101，n=101") == "组码=cat_2，n=cat_2"


def test_alias_namespace_never_collides_with_raw_values_or_hangs():
    self_collision = AliasMap()
    self_collision.add_value("cat_1", "")
    self_collision.add_value("cat_2", "")
    assert self_collision.scrub_value_text("cat_1 cat_2") != "cat_1 cat_2"
    assert set(self_collision._value_forward.values()).isdisjoint({"cat_1", "cat_2"})

    reverse_collision = AliasMap()
    reverse_collision.add_value("cat_2", "cat_1")
    reverse_collision.add_value("A", "cat_2")
    assert reverse_collision.scrub_value_text("cat_2 A") == "cat_1 cat_3"
    assert set(reverse_collision._value_forward.values()).isdisjoint({"cat_2", "A"})

    late_collision = AliasMap()
    late_collision.add_value("A", "")
    assert late_collision.scrub_value_text("A") == "cat_1"
    late_collision.add_value("cat_1", "")
    assert late_collision.scrub_value_text("A cat_1") == "cat_2 cat_3"
    assert set(late_collision._value_forward.values()).isdisjoint({"A", "cat_1"})


def test_real_cat_labels_are_not_returned_verbatim(tmp_path: Path):
    df = pd.DataFrame(
        {
            "组别": ["cat_1", "cat_2"] * 6,
            "指标": [10, 12, 11, 13, 14, 16, 30, 33, 31, 35, 37, 39],
        }
    )
    csv_path = tmp_path / "cat-labels.csv"
    df.to_csv(csv_path, index=False)
    store = DatasetStore(tmp_path / "datasets")
    meta = store.ingest(csv_path, "合成别名碰撞测试")
    profile = store.get_profile(meta.id, refresh=True)
    for level in ("L1", "L2"):
        broker = PrivacyBroker(level, alias_map=build_alias_map(profile, level))
        ctx = ToolContext(dataset_id=meta.id, store=store, artifacts=ArtifactStore(tmp_path / "artifacts"), broker=broker)
        result = asyncio.run(execute("compare_groups", {"value_column": "指标", "group_column": "组别"}, ctx))
        assert result.ok, result.error
        wire = broker.wire_payload(result)
        labels = [str(g["group"]) for g in wire["groups"]]
        assert labels and all(label not in ("cat_1", "cat_2") for label in labels)
