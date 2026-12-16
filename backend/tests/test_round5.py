from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pandas as pd
import pytest

from dataagent.artifacts import ArtifactStore
from dataagent.demo import make_demo_csv
from dataagent.privacy import AuditLog, PrivacyBroker, build_alias_map, verify_audit_file
from dataagent.profiling import _is_pii, build_digest, round_sig
from dataagent.store import DatasetStore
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
    assert names == {
        "describe_dataset",
        "describe_column",
        "quality_report",
        "preview_rows",
        "offer_choices",
    }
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

    # schema-level toolFilter is enforced at execution time as well:
    # structure-level tools run, statistics/model tools are rejected.
    allowed = run(sctx, "describe_column", column="销售额")
    assert allowed.wire["column"] == "销售额"
    assert "stats" not in allowed.wire
    for name, args in (
        ("sql_query", {"sql": "SELECT COUNT(*) FROM data"}),
        ("aggregate", {"group_by": ["地区"], "value_columns": ["销售额"]}),
        ("correlation_matrix", {}),
    ):
        blocked = asyncio.run(execute(name, args, sctx))
        assert not blocked.ok and "未提供" in (blocked.error or ""), name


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


def test_aggregate_sql_guardrails(base_ctx: ToolContext):
    row_sql = asyncio.run(execute("sql_query", {"sql": "SELECT * FROM data LIMIT 5"}, base_ctx))
    assert not row_sql.ok and "仅允许聚合" in (row_sql.error or "")

    offset_sql = asyncio.run(
        execute(
            "sql_query",
            {"sql": "SELECT 地区, COUNT(*) FROM data GROUP BY 地区 LIMIT 3 OFFSET 1"},
            base_ctx,
        )
    )
    assert not offset_sql.ok and "OFFSET" in (offset_sql.error or "")

    pii_where = asyncio.run(
        execute("sql_query", {"sql": "SELECT COUNT(*) FROM data WHERE 手机号 IS NOT NULL"}, base_ctx)
    )
    assert not pii_where.ok and "PII" in (pii_where.error or "")

    pii_group = asyncio.run(
        execute(
            "sql_query",
            {"sql": "SELECT 客户姓名, COUNT(*) FROM data GROUP BY 客户姓名"},
            base_ctx,
        )
    )
    assert not pii_group.ok and "PII" in (pii_group.error or "")

    ok = run(
        base_ctx,
        "sql_query",
        sql="SELECT 地区, COUNT(*) AS n, AVG(销售额) AS avg_sales FROM data GROUP BY 地区 ORDER BY n DESC",
    )
    result = ok.wire["query_result"]
    assert result["row_count"] >= 1
    assert result["rows_returned"] <= 10
    text = json.dumps(ok.wire, ensure_ascii=False)
    assert "客户姓名" not in text and "手机号" not in text

    agg_pii = run(
        base_ctx,
        "sql_query",
        sql="SELECT COUNT(客户姓名) AS n_people, AVG(销售额) AS avg_sales FROM data",
    )
    text = json.dumps(agg_pii.wire, ensure_ascii=False)
    assert "客户姓名" not in text
    assert agg_pii.wire["query_result"]["rows"]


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
