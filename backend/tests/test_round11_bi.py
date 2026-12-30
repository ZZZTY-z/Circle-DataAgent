"""R11 BI vertical slice — independent synthetic known-answer tests.

Every fixture is built locally in this file (or by the deterministic synthetic
generator).  Expected numbers live only in the tests, never in product code.
No real sample values, network calls or paid providers are used.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from dataagent.bi import engine, skill
from dataagent.bi.errors import BIError
from dataagent.bi.registry import SEMANTICS_VERSION, SPEC_SCHEMA_VERSION
from dataagent.bi.service import BIService
from dataagent.bi.spec import REPORT_SECTIONS, validate_spec
from dataagent.bi.synthetic import (
    COLUMNS,
    RENAMED_COLUMNS,
    RENAME_MAP,
    generate_synthetic_orders,
    make_variants,
    write_csv,
)
from dataagent.store import DatasetStore


# --------------------------------------------------------------------------- #
# Local synthetic fixtures
# --------------------------------------------------------------------------- #
def _row(order, date, customer, region, channel, amount, refund, status="已完成"):
    return {
        "订单号": order, "订单日期": date, "客户ID": customer, "区域": region,
        "渠道": channel, "商品": "合成测试商品", "数量": 1, "金额": amount,
        "退款额": refund, "订单状态": status,
    }


def s1_rows():
    """Known-answer S1: East/Channel A, 2026-06 vs 2026-05 vs 2025-06."""
    return [
        # current month: 60 + 40 (two lines, one order), second order 120 - 20 refund
        _row("S1-ORD-A1", "2026-06-05", "S1-CUST-A", "华东", "渠道A", 60.0, 0.0),
        _row("S1-ORD-A1", "2026-06-05", "S1-CUST-A", "华东", "渠道A", 40.0, 0.0),
        _row("S1-ORD-A2", "2026-06-18", "S1-CUST-A", "华东", "渠道A", 120.0, 20.0, "部分退款"),
        # cancelled interference (must be removed as a whole row)
        _row("S1-ORD-CANCEL", "2026-06-20", "S1-CUST-X", "华东", "渠道A", 500.0, 0.0, "已取消"),
        # another region/channel interference
        _row("S1-ORD-OTHER", "2026-06-21", "S1-CUST-Y", "华北", "渠道B", 999.0, 0.0),
        # previous month: East/A net 160
        _row("S1-ORD-PREV", "2026-05-10", "S1-CUST-B", "华东", "渠道A", 160.0, 0.0),
        _row("S1-ORD-PREV-OTHER", "2026-05-11", "S1-CUST-Z", "华北", "渠道B", 777.0, 0.0),
        # prior-year same month: East/A net 100
        _row("S1-ORD-YOY", "2025-06-10", "S1-CUST-C", "华东", "渠道A", 100.0, 0.0),
    ]


def s7_rows():
    """Partial inputs: net 60 + (50-30) + 40 = 120; orders 3; customers 3; AOV 40."""
    return [
        _row("S7-O1", "2026-06-01", "S7-C1", "华东", "渠道A", 60.0, 0.0),
        _row("S7-O2", "2026-06-02", "S7-C2", "华东", "渠道A", 50.0, 30.0, "部分退款"),
        _row("S7-O3", "2026-06-03", "S7-C3", "华东", "渠道A", 40.0, None),
        _row("S7-O1", "2026-06-04", "S7-C1", "华东", "渠道A", None, 0.0),
        _row("S7-O0", "2026-05-02", "S7-C0", "华东", "渠道A", 150.0, 0.0),
    ]


def zero_rows():
    """Current month only cancelled rows => genuine zero; prior month non-zero."""
    return [
        _row("Z-CANCEL", "2026-06-06", "Z-C1", "华东", "渠道A", 88.0, 0.0, "已取消"),
        _row("Z-PREV", "2026-05-06", "Z-C2", "华东", "渠道A", 100.0, 0.0),
    ]


def _write_rows(path: Path, rows, columns=None) -> Path:
    return write_csv(path, rows, columns or COLUMNS)


@pytest.fixture()
def s1(tmp_path):
    store = DatasetStore(tmp_path / "datasets")
    csv_path = _write_rows(tmp_path / "s1_orders.csv", s1_rows())
    meta = store.ingest(csv_path, "S1 合成订单")
    root = tmp_path / "bi"
    svc = BIService(store, root=root, clock=lambda: "2026-07-01T00:00:00Z")
    return store, svc, meta, root


def _s1_spec(svc: BIService, dataset_id: str) -> dict:
    draft = svc.draft(dataset_id, "S1 经营看板")
    spec = copy.deepcopy(draft["draft_spec"])
    spec["filters"] = {"month": "2026-06", "regions": ["华东"], "channels": ["渠道A"]}
    return spec


def _code(exc: pytest.ExceptionInfo) -> str:
    return exc.value.code


# --------------------------------------------------------------------------- #
# Skill / declarative spec
# --------------------------------------------------------------------------- #
def test_dashboard_report_skill_is_on_demand_and_declarative_only():
    catalog = skill.skill_catalog()
    assert catalog[0]["load"] == "on_demand" and catalog[0]["id"] == "dashboard-report"
    loaded = skill.load_skill()
    assert loaded["id"] == "dashboard-report"
    assert loaded["ordinary_chat_token_increase"] == 0
    assert loaded["declarative_only"] is True
    assert loaded["executes_generated_code"] is False
    contract = loaded["output_contract"]
    assert contract["additionalProperties"] is False
    for forbidden in ("sql", "script", "code", "html"):
        assert forbidden in contract["forbidden"]
    assert set(contract["allowed_assignment_keys"]).issuperset(
        {"metrics", "charts", "layout", "name", "filters", "currency_assumption", "report_title"}
    )
    for executable in ("grain", "field_map", "report", "code", "sql", "script", "html"):
        assert executable not in contract["allowed_assignment_keys"]
    # The prompt states the hard boundary explicitly.
    assert "不" in loaded["system_prompt"] and "SQL" in loaded["system_prompt"]


def test_spec_rejects_unknown_fields_privileged_fields_bad_ops_and_missing_maps(s1):
    _store, svc, meta, _root = s1
    base = _s1_spec(svc, meta.id)
    assert base["schema_version"] == SPEC_SCHEMA_VERSION
    assert base["semantics_version"] == SEMANTICS_VERSION

    def expect(mutator, code):
        bad = copy.deepcopy(base)
        mutator(bad)
        with pytest.raises(BIError) as exc:
            svc.create_dashboard(bad)
        assert _code(exc) == code

    expect(lambda s: s.update({"generated_sql": "select * from orders"}), "unknown_field")
    expect(lambda s: s["metrics"].append("gross_margin"), "unknown_metric")
    expect(lambda s: s["metrics"].append("conversion_rate"), "unknown_metric")
    expect(lambda s: s["metrics"].extend(["net_sales"]), "invalid_spec")
    expect(lambda s: s["charts"][0].update({"type": "custom_html"}), "unsupported_operation")
    expect(lambda s: s["charts"][0].update({"type": "bar"}), "unsupported_operation")
    expect(lambda s: s["charts"][0].update({"script": "alert(1)"}), "unknown_field")
    expect(lambda s: s["charts"][0].update({"metric": "gross_margin"}), "unknown_metric")
    expect(lambda s: s["charts"][0].update({"id": "cards"}), "invalid_spec")
    expect(lambda s: s["layout"].append("ghost-chart"), "invalid_layout")
    expect(lambda s: s.update({"grain": "order_header"}), "unsupported_grain")
    expect(lambda s: s.update({"grain": "order"}), "unsupported_grain")
    expect(lambda s: s.pop("layout"), "invalid_spec")
    expect(lambda s: s.update({"name": "<script>alert(1)</script>"}), "invalid_spec")
    expect(lambda s: s["field_map"].pop("region"), "needs_remap")
    expect(lambda s: s["field_map"].update({"region": "不存在的区域列"}), "needs_remap")
    expect(lambda s: s["field_map"].update({"secret_salary": "金额"}), "unknown_field")
    expect(lambda s: s["report"].update({"narrative_mode": "llm_freeform"}), "unsupported_narrative")
    expect(lambda s: s["report"].update({"sections": REPORT_SECTIONS[:-1]}), "invalid_spec")
    # D-04: well-formed months and legitimate region names are executable even
    # when unobserved; only malformed declarations are rejected here.
    expect(lambda s: s["filters"].update({"month": "2030-13"}), "invalid_spec")
    expect(lambda s: s["filters"].update({"regions": [""]}), "invalid_spec")
    expect(lambda s: s["filters"].update({"regions": ["华东", "华东"]}), "invalid_spec")
    expect(lambda s: s["filters"].update({"where": "1=1"}), "unknown_field")
    expect(lambda s: s.update({"data_version": "0" * 64}), "data_version_changed")

    # A saved dashboard is validated again on load: tampering is not trusted.
    created = svc.create_dashboard(base)
    dashboard_id = created["dashboard"]["dashboard_id"]
    record_path = svc._record_path(dashboard_id)
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["spec"]["metrics"] = ["gross_margin"]
    record_path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(BIError) as exc:
        svc.open_dashboard(dashboard_id)
    assert _code(exc) == "unknown_metric"


def test_confirmation_card_explains_grain_metrics_and_missing_handling(s1):
    _store, svc, meta, _root = s1
    draft = svc.draft(meta.id, "确认卡测试")
    assert draft["llm_calls"] == 0 and draft["skill_loaded"] is False
    card = draft["confirmation"]
    assert set(card) >= {"title", "grain", "period", "filters", "currency", "missing", "metrics"}
    assert card["grain"]["id"] == "order_line"
    assert "多行" in card["grain"]["warning"] or "明细行" in card["grain"]["warning"]
    names = [m["name"] for m in card["metrics"]]
    for expected in ("净销售额", "订单量", "客单价", "购买客户数"):
        assert expected in names
    # no unsupported inferred metrics/score appear anywhere in the confirmation
    text = json.dumps(card, ensure_ascii=False)
    assert "毛利率" not in names and "达成率" not in names and "转化率" not in names and "综合评分" not in names
    for word in ("毛利率", "达成率", "转化率", "综合评分"):
        assert word in text  # only as explicit non-inference statements
    assert "部分数据" in text and "不可比" in text and "缺数据" in text
    each = {m["id"]: m for m in card["metrics"]}
    assert "有效明细金额" in each["net_sales"]["formula"]
    assert "全额退款" in each["orders"]["formula"]
    assert "去重" in each["orders"]["formula"] and "去重" in each["purchasing_customers"]["formula"]
    assert all(m["unit"] for m in card["metrics"])


# --------------------------------------------------------------------------- #
# Known-answer and metric semantics
# --------------------------------------------------------------------------- #
def test_s1_known_answer_and_single_frozen_snapshot(s1):
    _store, svc, meta, _root = s1
    spec = _s1_spec(svc, meta.id)
    created = svc.create_dashboard(spec)
    snap = created["snapshot"]
    metrics = snap["metrics"]
    assert metrics["net_sales"]["value"] == "200.00" and metrics["net_sales"]["numeric"] == 200.0
    assert metrics["net_sales"]["status"] == "ok" and metrics["net_sales"]["complete"] is True
    assert metrics["orders"]["numeric"] == 2 and metrics["orders"]["status"] == "ok"
    assert metrics["avg_order_value"]["value"] == "100.00" and metrics["avg_order_value"]["status"] == "ok"
    assert metrics["purchasing_customers"]["numeric"] == 1 and metrics["purchasing_customers"]["status"] == "ok"
    mom = snap["comparisons"]["mom"]
    yoy = snap["comparisons"]["yoy"]
    assert mom["month"] == "2026-05" and yoy["month"] == "2025-06"
    assert mom["metrics"]["net_sales"]["status"] == "ok"
    assert mom["metrics"]["net_sales"]["pct"] == 25.0
    assert mom["metrics"]["net_sales"]["display"] == "+25.0%"
    assert mom["metrics"]["net_sales"]["base_value"] == "160.00"
    assert yoy["metrics"]["net_sales"]["pct"] == 100.0
    assert yoy["metrics"]["net_sales"]["display"] == "+100.0%"
    assert yoy["metrics"]["net_sales"]["base_value"] == "100.00"
    # comparison periods were not clipped by the month filter
    assert snap["scope"]["month"] == "2026-06"
    assert snap["scope"]["regions"] == ["华东"] and snap["scope"]["channels"] == ["渠道A"]
    # D-04: this S1 fixture contains exactly three observed months.  The
    # calendar gap is metadata only; it is not coverage and not plotted.
    assert snap["scope"]["data_coverage"] == {
        "start": "2025-06", "end": "2026-06", "months": 3,
        "observed_months": 3, "calendar_span_months": 13,
        "missing_months": [f"2025-{m:02d}" for m in range(7, 13)] + [f"2026-{m:02d}" for m in range(1, 5)],
    }
    s1_trend = snap["trends"]["trend"]
    assert [p["month"] for p in s1_trend["points"]] == ["2025-06", "2026-05", "2026-06"]
    # cancelled row and other region/channel are excluded
    assert snap["cards"]["current"]["valid_line_count"] == 3
    assert snap["cards"]["current"]["cancelled_line_count"] == 1
    # Every KPI trace points at the same filter scope and formula.
    traces = {t["metric_id"]: t for t in snap["trace"] if t["role"] == "current"}
    assert traces["net_sales"]["filters"] == {"month": "2026-06", "regions": ["华东"], "channels": ["渠道A"]}
    assert "退款" in traces["net_sales"]["formula"]
    # Frozen snapshot: same id and no recomputation across repeated reads/report.
    again = svc.get_snapshot(snap["snapshot_id"])
    assert again["snapshot_id"] == snap["snapshot_id"] and again["generated_at"] == snap["generated_at"]
    preview = svc.report(snap["snapshot_id"])
    exported = svc.report(snap["snapshot_id"], confirmed=True)
    assert preview["preview"] is True and exported["preview"] is False
    assert exported["snapshot_id"] == snap["snapshot_id"] == preview["snapshot_id"]
    html = exported["html"]
    for expected in ("200.00", "100.00", "+25.0%", "+100.0%", "华东", "渠道A", "2026-06", "1"):
        assert expected in html
    assert html == svc.report(snap["snapshot_id"], confirmed=True)["html"]
    # raw order/customer identifiers never appear in the export
    for raw in ("S1-ORD-A1", "S1-ORD-A2", "S1-CUST-A", "S1-ORD-CANCEL"):
        assert raw not in html


def test_s7_partial_status_and_incomplete_growth_mapping(s1):
    _store, svc, meta, _root = s1
    store = DatasetStore(s1[3].parent / "s7_ds")
    meta7 = store.ingest(_write_rows(s1[3].parent / "s7.csv", s7_rows()), "S7 合成空值")
    svc7 = BIService(store, root=s1[3].parent / "bi7")
    spec = svc7.draft(meta7.id)["draft_spec"]
    snap = svc7.create_dashboard(spec)["snapshot"]
    current = snap["metrics"]
    assert current["net_sales"]["value"] == "120.00" and current["net_sales"]["status"] == "partial"
    assert current["avg_order_value"]["value"] == "40.00" and current["avg_order_value"]["status"] == "partial"
    assert current["orders"]["numeric"] == 3 and current["orders"]["status"] == "ok"
    assert current["orders"]["complete"] is False and current["orders"]["reason"] == "incomplete_input"
    assert current["purchasing_customers"]["numeric"] == 3 and current["purchasing_customers"]["status"] == "ok"
    assert current["purchasing_customers"]["complete"] is False
    missing = snap["cards"]["current"]["missing_rows"]
    assert missing["amount"] == 1 and missing["refund"] == 1 and missing["incomplete_rows"] == 2
    for role in ("mom", "yoy"):
        for metric_id in snap["kpis"]:
            growth = snap["comparisons"][role]["metrics"][metric_id]
            assert growth["status"] == "not_comparable"
            assert growth["reason"] == "incomplete_input"
            assert growth["pct"] is None
    assert snap["comparisons"]["mom"]["metrics"]["net_sales"]["status"] != "not_available"
    assert "稀释" in current["avg_order_value"]["reason_text"] or any("稀释" in x for x in snap["limitations"])


def test_zero_denominator_missing_month_true_zero_and_negative_bases(tmp_path):
    store = DatasetStore(tmp_path / "ds_zero")
    meta = store.ingest(_write_rows(tmp_path / "zero.csv", zero_rows()), "真实零")
    svc = BIService(store, root=tmp_path / "bi_zero")
    snap = svc.create_dashboard(svc.draft(meta.id)["draft_spec"])["snapshot"]
    current = snap["metrics"]
    assert current["net_sales"]["numeric"] == 0.0 and current["net_sales"]["status"] == "zero"
    assert current["orders"]["numeric"] == 0 and current["orders"]["status"] == "zero"
    assert current["purchasing_customers"]["numeric"] == 0
    assert current["avg_order_value"]["status"] == "not_comparable"
    assert current["avg_order_value"]["reason"] == "zero_denominator"
    mom = snap["comparisons"]["mom"]["metrics"]
    assert mom["avg_order_value"]["status"] == "not_comparable"
    assert mom["avg_order_value"]["reason"] == "zero_denominator"
    assert mom["net_sales"]["status"] == "ok" and mom["net_sales"]["pct"] == -100.0
    assert mom["orders"]["status"] == "ok" and mom["orders"]["pct"] == -100.0

    # D-04 (t17 clarification): an interior unobserved calendar month is an
    # empty true-zero slice for an explicit filter and for comparison bases.
    # It is never a plotted placeholder in the observed-only trend.
    variants = make_variants(tmp_path / "variants", months=36, missing_month="2024-12")
    store2 = DatasetStore(tmp_path / "ds_missing")
    meta2 = store2.ingest(tmp_path / "variants" / variants["missing_month"]["file"], "缺月份")
    svc2 = BIService(store2, root=tmp_path / "bi_missing")
    spec2 = svc2.draft(meta2.id)["draft_spec"]
    assert spec2["filters"]["month"] == "2026-06"
    spec2["filters"]["month"] = "2024-12"
    snap2 = svc2.create_dashboard(spec2)["snapshot"]
    m2 = snap2["metrics"]["net_sales"]
    assert m2["status"] == "zero" and m2["reason"] is None and m2["complete"] is True
    assert m2["value"] == "0.00" and m2["numeric"] == 0.0
    m2_orders = snap2["metrics"]["orders"]
    assert m2_orders["status"] == "zero" and m2_orders["value"] == "0" and m2_orders["numeric"] == 0
    m2_customers = snap2["metrics"]["purchasing_customers"]
    assert m2_customers["status"] == "zero" and m2_customers["value"] == "0" and m2_customers["numeric"] == 0
    m2_aov = snap2["metrics"]["avg_order_value"]
    assert m2_aov["status"] == "not_comparable" and m2_aov["reason"] == "zero_denominator"
    assert m2_aov["value"] is None and m2_aov["numeric"] is None
    assert snap2["comparisons"]["mom"]["metrics"]["net_sales"]["status"] == "ok"
    assert snap2["comparisons"]["mom"]["metrics"]["net_sales"]["display"] == "-100.0%"
    assert snap2["comparisons"]["mom"]["metrics"]["avg_order_value"]["status"] == "not_comparable"
    assert snap2["comparisons"]["mom"]["metrics"]["avg_order_value"]["reason"] == "zero_denominator"
    # The 36-month fixture has one absent interior month: only 35 months exist.
    # Coverage is observed months, not the 36-month calendar span.
    trend = next(iter(snap2["trends"].values()))
    plotted = [p["month"] for p in trend["points"]]
    assert "2024-12" not in plotted and len(plotted) == 35
    assert all(p["status"] != "missing_data" and p["value"] is not None for p in trend["points"])
    assert plotted == sorted(plotted) and len(set(plotted)) == len(plotted)
    assert snap2["scope"]["data_coverage"]["months"] == 35
    assert snap2["scope"]["data_coverage"]["observed_months"] == 35
    assert snap2["scope"]["data_coverage"]["calendar_span_months"] == 36
    assert snap2["scope"]["data_coverage"]["missing_months"] == ["2024-12"]
    assert any(p["month"] == "2024-11" and p["value"] is not None for p in trend["points"])
    assert any(p["month"] == "2025-01" and p["value"] is not None for p in trend["points"])
    # The unobserved month directly before an observed month is a true-zero
    # MOM base.  It is not silently skipped to November: nonpositive_base is
    # returned for additive/count growth, zero_denominator for AOV.
    spec2["filters"]["month"] = "2025-01"
    snap_base = svc2.create_dashboard(spec2)["snapshot"]
    assert snap_base["comparisons"]["mom"]["month"] == "2024-12"
    assert snap_base["comparisons"]["mom"]["status"] == "zero"
    assert snap_base["comparisons"]["mom"]["valid_line_count"] == 0
    assert snap_base["comparisons"]["mom"]["metrics"]["net_sales"]["reason"] == "nonpositive_base"
    assert snap_base["comparisons"]["mom"]["metrics"]["net_sales"]["display"] == "不可比"
    assert snap_base["comparisons"]["mom"]["metrics"]["net_sales"]["base_numeric"] == 0.0
    assert snap_base["comparisons"]["mom"]["metrics"]["orders"]["reason"] == "nonpositive_base"
    assert snap_base["comparisons"]["mom"]["metrics"]["avg_order_value"]["reason"] == "zero_denominator"
    # The snapshot limitation and report explain that the gap is a true-zero
    # comparison slice while the trend still omits it instead of zero-filling.
    assert any("2024-12" in line and "不补零" in line for line in snap_base["limitations"])

    # Negative base yields nonpositive_base plus an absolute delta, never a fake percentage.
    neg_rows = [
        _row("N1", "2026-06-03", "NC1", "华东", "渠道A", 80.0, 0.0),
        _row("N0", "2026-05-03", "NC0", "华东", "渠道A", 100.0, 160.0, "部分退款"),
    ]
    store3 = DatasetStore(tmp_path / "ds_neg")
    meta3 = store3.ingest(_write_rows(tmp_path / "neg.csv", neg_rows), "负基期")
    svc3 = BIService(store3, root=tmp_path / "bi_neg")
    snap3 = svc3.create_dashboard(svc3.draft(meta3.id)["draft_spec"])["snapshot"]
    assert snap3["comparisons"]["mom"]["metrics"]["net_sales"]["base_numeric"] == -60.0
    growth = snap3["comparisons"]["mom"]["metrics"]["net_sales"]
    assert growth["status"] == "not_comparable" and growth["reason"] == "nonpositive_base"
    assert growth["pct"] is None and growth["display"] == "不可比"
    assert growth["absolute_delta"] == "+140.00"


# --------------------------------------------------------------------------- #
# 36-month synthetic data + real plot_seasonal_subseries execution
# --------------------------------------------------------------------------- #
def test_synthetic_36_months_covers_quality_scenarios_and_renamed_mapping(tmp_path):
    rows = generate_synthetic_orders()
    months = sorted({str(r["订单日期"])[:7] for r in rows})
    assert len(months) == 36
    assert months[0] == "2023-07" and months[-1] == "2026-06"
    assert engine.months_between(months[0], months[-1]) == months
    regions = {r["区域"] for r in rows}
    channels = {r["渠道"] for r in rows}
    assert len(regions) >= 2 and len(channels) >= 2
    order_counts: dict[str, int] = {}
    for r in rows:
        order_counts[r["订单号"]] = order_counts.get(r["订单号"], 0) + 1
    assert any(k and v > 1 for k, v in order_counts.items())
    assert len({r["客户ID"] for r in rows}) < len(rows)
    assert any(r["订单状态"] == "已取消" for r in rows)
    assert any(isinstance(r["退款额"], (int, float)) and r["退款额"] > 0 for r in rows)
    assert any(r["金额"] is None for r in rows)
    assert any(r["退款额"] is None for r in rows)

    manifest = make_variants(tmp_path / "variants")
    renamed_rows = [{RENAME_MAP[k]: v for k, v in r.items()} for r in rows]
    renamed = tmp_path / "renamed_direct.csv"
    write_csv(renamed, renamed_rows, RENAMED_COLUMNS)
    store_a = DatasetStore(tmp_path / "ds_a")
    store_b = DatasetStore(tmp_path / "ds_b")
    meta_a = store_a.ingest(tmp_path / "variants" / manifest["base"]["file"], "base")
    meta_b = store_b.ingest(renamed, "renamed")
    svc_a = BIService(store_a, root=tmp_path / "bi_a")
    svc_b = BIService(store_b, root=tmp_path / "bi_b")
    draft_a = svc_a.draft(meta_a.id)["draft_spec"]
    draft_b = svc_b.draft(meta_b.id)["draft_spec"]
    assert draft_b["field_map"]["amount"] == "订单金额"
    assert draft_b["field_map"]["order_date"] == "交易日期"
    assert draft_b["field_map"]["refund"] == "退款金额"
    draft_a["charts"] = [{"id": "trend", "type": "trend", "metric": "net_sales", "window": "coverage"}]
    draft_b["charts"] = copy.deepcopy(draft_a["charts"])
    draft_a["layout"] = ["cards", "trend"]
    draft_b["layout"] = ["cards", "trend"]
    snap_a = svc_a.create_dashboard(draft_a)["snapshot"]
    snap_b = svc_b.create_dashboard(draft_b)["snapshot"]
    series_a = next(iter(snap_a["trends"].values()))["points"]
    series_b = next(iter(snap_b["trends"].values()))["points"]
    assert len(series_a) == 36
    assert [(p["month"], p["value"]) for p in series_a] == [(p["month"], p["value"]) for p in series_b]
    # Independent recomputation for one month: 2026-05 (complete month) using plain arithmetic.
    by_month = {}
    for r in rows:
        by_month.setdefault(str(r["订单日期"])[:7], []).append(r)
    may = [r for r in by_month["2026-05"] if r["订单状态"] != "已取消"]
    expected_may = round(sum(r["金额"] for r in may if r["金额"] is not None) - sum(r["退款额"] for r in may if r["退款额"] is not None), 2)
    point_may = next(p for p in series_a if p["month"] == "2026-05")
    assert point_may["value"] == pytest.approx(expected_may)
    # Zero-denominator slice exists in the latest month (华北 × 渠道B).
    spec_zero = copy.deepcopy(snap_a["layout"])
    assert spec_zero == ["cards", "trend"]
    zero_spec = copy.deepcopy(draft_a)
    zero_spec["filters"] = {"month": "2026-06", "regions": ["华北"], "channels": ["渠道B"]}
    zero_snap = svc_a.preview_dashboard(snap_a["cache_key"] if False else svc_a.list_dashboards()[0]["dashboard_id"], zero_spec)["snapshot"]
    assert zero_snap["metrics"]["avg_order_value"]["status"] == "not_comparable"
    assert zero_snap["metrics"]["avg_order_value"]["reason"] == "zero_denominator"


def test_plot_seasonal_subseries_real_tool_execution_on_36_months(tmp_path):
    """C-08: execute the real registered tool path; never skip.

    The chart tool is independent of the BI engine; it consumes a local synthetic
    monthly fixture (one row on the 15th of each of 36 natural months,
    amount = 100 + 5*i, plus 200 in every June).  Expected: 36 months,
    peak month 6, amplitude 1.24898 and monthly means 190..185 per the
    independent red-team oracle.
    """
    import asyncio
    from datetime import date

    from dataagent.artifacts import ArtifactStore
    from dataagent.privacy import PrivacyBroker, build_alias_map
    from dataagent.tools.registry import ToolContext, execute

    fixture = []
    for i in range(36):
        year = 2023 + (6 + i) // 12
        month = (6 + i) % 12 + 1
        amount = 100 + 5 * i + (200 if month == 6 else 0)
        fixture.append({"日期": date(year, month, 15).isoformat(), "金额": amount})
    csv_path = tmp_path / "seasonal36.csv"
    pd.DataFrame(fixture).to_csv(csv_path, index=False, encoding="utf-8-sig")
    store = DatasetStore(tmp_path / "seasonal_ds")
    artifacts = ArtifactStore(tmp_path / "seasonal_artifacts")
    meta = store.ingest(csv_path, "季节性诊断合成月表")
    profile = store.get_profile(meta.id, refresh=True)
    broker = PrivacyBroker("aggregate", alias_map=build_alias_map(profile, "aggregate"))
    ctx = ToolContext(dataset_id=meta.id, store=store, artifacts=artifacts, broker=broker, locale="zh")
    result = asyncio.run(execute("plot_seasonal_subseries", {"time_column": "日期", "value_column": "金额", "agg": "mean"}, ctx))
    assert result.ok is True, result.error
    wire = result.wire
    assert wire["months"] == 36
    assert wire["peak_month"] == 6
    assert wire["seasonal_amplitude"] == pytest.approx(1.24898, abs=1e-4)
    assert [int(round(float(row["mean"]))) for row in wire["monthly_means"]] == [190, 195, 200, 205, 210, 415, 160, 165, 170, 175, 180, 185]
    assert result.artifacts, "real chart tool must produce a chart artifact"
    artifact = artifacts.get(result.artifacts[0])
    assert artifact is not None and artifact.kind == "chart" and artifact.plotly
    assert len(artifact.plotly.get("data") or []) >= 1
    assert "36 months" in result.summary and "peak month=6" in result.summary


# --------------------------------------------------------------------------- #
# Natural language planning, declarative-only, token accounting
# --------------------------------------------------------------------------- #
def test_nl_plan_intent_gate_zero_llm_local_and_provider_budget(s1):
    _store, svc, meta, _root = s1
    ordinary = svc.nl_plan(meta.id, "帮我看看各区域的销售情况")
    assert ordinary["intent"] is False and ordinary["skill_loaded"] is False
    assert ordinary["llm_calls"] == 0 and ordinary["draft_spec"] is None

    planned = svc.nl_plan(meta.id, "创建华东渠道A本月净销售额经营看板")
    assert planned["intent"] is True and planned["skill_loaded"] is True
    assert planned["llm_calls"] == 0
    assert planned["planner"] == "local_rules"
    proposed = planned["draft_spec"]
    assert proposed["filters"]["regions"] == ["华东"]
    assert proposed["filters"]["channels"] == ["渠道A"]
    created = svc.create_dashboard(proposed)
    assert created["snapshot"]["metrics"]["net_sales"]["value"] == "200.00"

    # Explicit opt-in fake provider: exactly 1 call on a valid response; the
    # payload contains column names/domains only, never raw order/customer values.
    seen: list[dict] = []
    def good_provider(request: dict) -> str:
        seen.append(copy.deepcopy(request))
        return json.dumps({"name": "华东渠道A经营看板", "metrics": ["net_sales", "orders"]})

    with_provider = svc.nl_plan(meta.id, "创建华东渠道A本月经营看板", provider=good_provider)
    assert len(seen) == 1 and with_provider["llm_calls"] == 1
    assert with_provider["planner"] == "injected_provider"
    assert with_provider["draft_spec"]["metrics"] == ["net_sales", "orders"]
    assert with_provider["draft_spec"]["name"] == "华东渠道A经营看板"
    payload = json.dumps(seen[0], ensure_ascii=False)
    for raw in ("S1-ORD-A1", "S1-CUST-A", "S1-ORD-PREV", "200.00"):
        assert raw not in payload

    # Provider misuse (SQL/code or malformed output) is rejected; at most one repair call.
    calls = []

    def bad_provider(request: dict) -> str:
        calls.append(copy.deepcopy(request))
        return "```sql\nSELECT * FROM orders\n```"

    svc.reset_stats()
    with pytest.raises(BIError) as exc:
        svc.nl_plan(meta.id, "创建本月经营看板", provider=bad_provider)
    assert _code(exc) == "planner_output_invalid"
    assert len(calls) == 2
    assert any("未通过校验" in m["content"] for m in calls[1]["messages"] if m["role"] == "system")
    assert svc.metrics()["llm_calls"]["nl_plan"] == 2

    # Unknown/privileged keys from the model are never applied.
    def extra_key_provider(request: dict) -> str:
        calls.append(request)
        return json.dumps({"sql": "select * from orders", "metrics": ["net_sales"]})

    calls.clear()
    with pytest.raises(BIError) as exc2:
        svc.nl_plan(meta.id, "创建本月经营看板", provider=extra_key_provider)
    assert _code(exc2) == "planner_output_invalid"
    assert len(calls) == 2


def test_zero_llm_calls_for_view_filter_layout_save_refresh_report(s1):
    _store, svc, meta, _root = s1
    spec = _s1_spec(svc, meta.id)
    created = svc.create_dashboard(spec)
    did = created["dashboard"]["dashboard_id"]

    filtered = copy.deepcopy(spec)
    filtered["filters"] = {"month": "2026-05", "regions": ["华东"], "channels": ["渠道A"]}
    preview = svc.preview_dashboard(did, filtered, stage="filter")
    assert preview["snapshot"]["metrics"]["net_sales"]["value"] == "160.00"

    layout_spec = copy.deepcopy(filtered)
    layout_spec["layout"] = ["trend", "cards", "changes", "contribution"]
    layout = svc.preview_dashboard(did, layout_spec, stage="layout")
    assert layout["snapshot"]["layout"] == layout_spec["layout"]

    edit_spec = copy.deepcopy(layout_spec)
    edit_spec["metrics"] = ["net_sales", "orders", "avg_order_value"]
    edit_spec["charts"] = [c for c in edit_spec["charts"] if c["id"] != "contribution"]
    edit_spec["layout"] = [x for x in edit_spec["layout"] if x != "contribution"]
    edited = svc.preview_dashboard(did, edit_spec, stage="edit")
    assert edited["snapshot"]["kpis"] == ["net_sales", "orders", "avg_order_value"]
    saved = svc.update_dashboard(did, edit_spec, stage="save")
    refreshed = svc.update_dashboard(did, edit_spec, stage="refresh")
    reopened = svc.open_dashboard(did)
    snap_id = refreshed["snapshot"]["snapshot_id"]
    preview_html = svc.report(snap_id)
    export_html = svc.report(snap_id, confirmed=True)
    for response in (created, preview, layout, edited, saved, refreshed, reopened, preview_html, export_html):
        assert response["llm_calls"] == 0
    metrics = svc.metrics()
    assert metrics["total_llm_calls"] == 0
    assert all(v == 0 for v in metrics["llm_calls"].values())
    assert all(v["llm_calls"] == 0 for v in metrics["stages"].values())
    for stage in ("create", "filter", "layout", "edit", "save", "refresh", "open_dashboard", "export_preview", "export_confirm"):
        assert metrics["stages"][stage]["operations"] >= 1
    assert metrics["local_only"] is True
    assert metrics["outbound_supported"] is False
    assert metrics["ai_narration_supported"] is False
    assert metrics["local_suppression"] is False


# --------------------------------------------------------------------------- #
# Persistence, restart, edit, versions, remap
# --------------------------------------------------------------------------- #
def test_save_restart_reopen_and_continue_editing(s1):
    store, svc, meta, root = s1
    spec = _s1_spec(svc, meta.id)
    created = svc.create_dashboard(spec)
    did = created["dashboard"]["dashboard_id"]
    edited = copy.deepcopy(created["dashboard"])
    edited["name"] = "S1 重启后继续编辑"
    edited["metrics"] = ["orders", "net_sales"]
    edited["layout"] = ["cards", "contribution", "trend", "changes"]
    first = svc.update_dashboard(did, edited, stage="save")
    saved_version = first["dashboard"]["spec_version"]

    # Simulated application restart: brand-new store, service and in-memory state.
    store2 = DatasetStore(root.parent / "datasets")
    svc2 = BIService(store2, root=root)
    reopened = svc2.open_dashboard(did)
    assert reopened["validation"]["ok"] is True
    assert reopened["update_available"] is False
    dash = reopened["dashboard"]
    assert dash["name"] == "S1 重启后继续编辑"
    assert dash["metrics"] == ["orders", "net_sales"]
    assert dash["layout"] == ["cards", "contribution", "trend", "changes"]
    assert dash["filters"] == spec["filters"]
    assert dash["spec_version"] == saved_version
    assert reopened["snapshot"]["snapshot_id"] == first["snapshot"]["snapshot_id"]
    assert reopened["snapshot"]["cache"]["hit"] is True  # persisted cache revalidated, not a new LLM/filter call
    listed = svc2.list_dashboards(meta.id)
    assert [x["dashboard_id"] for x in listed] == [did]

    # Continue editing after restart.
    second = copy.deepcopy(dash)
    second["charts"][0]["title"] = "重启后改标题"
    updated = svc2.update_dashboard(did, second, stage="save")
    assert updated["dashboard"]["spec_version"] == saved_version + 1
    assert updated["snapshot"]["layout"] == second["layout"]


def test_data_version_change_requires_refresh_and_new_snapshot(s1):
    store, svc, meta, root = s1
    spec = _s1_spec(svc, meta.id)
    created = svc.create_dashboard(spec)
    did = created["dashboard"]["dashboard_id"]
    old = created["snapshot"]
    old_version = meta and store.version(meta.id)

    # Replace parquet contents with identical values but a new file encoding/version.
    frame = pd.read_csv(root.parent / "s1_orders.csv", dtype={"订单号": str, "客户ID": str})
    frame.to_parquet(meta.parquet_path, index=False)
    new_version = store.version(meta.id)
    assert new_version != old_version

    reopened = svc.open_dashboard(did)
    assert reopened["validation"]["ok"] is True
    assert reopened["update_available"] is True
    assert reopened["current_data_version"] == new_version
    assert reopened["dashboard"]["data_version"] == old_version
    assert reopened["snapshot"] is None
    assert reopened["snapshot_state"] == {"valid": False, "reason": "data_version_changed"}

    stale = copy.deepcopy(reopened["dashboard"])
    with pytest.raises(BIError) as exc:
        svc.preview_dashboard(did, stale, stage="filter")
    assert _code(exc) == "data_version_changed"
    with pytest.raises(BIError) as exc_save:
        svc.update_dashboard(did, stale, stage="save")
    assert _code(exc_save) == "data_version_changed"

    svc.reset_stats()
    refresh_spec = copy.deepcopy(stale)
    refresh_spec["data_version"] = new_version
    refreshed = svc.update_dashboard(did, refresh_spec, stage="refresh")
    new = refreshed["snapshot"]
    assert new["cache"]["hit"] is False
    assert new["data_version"] == new_version
    assert new["snapshot_id"] != old["snapshot_id"]
    assert refreshed["dashboard"]["data_version"] == new_version
    assert new["metrics"]["net_sales"]["value"] == "200.00"
    assert svc.metrics()["cache"]["misses"] == 1 and svc.metrics()["cache"]["hits"] == 0


def test_schema_rename_needs_remap_then_explicit_remap_recomputes(s1):
    store, svc, meta, root = s1
    spec = _s1_spec(svc, meta.id)
    created = svc.create_dashboard(spec)
    did = created["dashboard"]["dashboard_id"]
    old_snapshot = created["snapshot"]

    # Same dataset id, but the physical schema renames all business columns.
    renamed_rows = [{RENAME_MAP[k]: v for k, v in r.items()} for r in s1_rows()]
    frame = pd.DataFrame(renamed_rows, columns=RENAMED_COLUMNS)
    frame.to_parquet(meta.parquet_path, index=False)
    current_version = store.version(meta.id)
    assert current_version != old_snapshot["data_version"]

    opened = svc.open_dashboard(did)
    assert opened["validation"]["ok"] is False
    assert opened["validation"]["code"] == "needs_remap"
    fields = {f["role"] for f in opened["validation"]["fields"]}
    assert fields >= {"order_id", "order_date", "amount", "refund"}
    assert opened["snapshot"] is None
    assert opened["snapshot_state"]["valid"] is False

    old_spec = copy.deepcopy(opened["dashboard"])
    with pytest.raises(BIError) as exc:
        svc.preview_dashboard(did, old_spec, stage="edit")
    assert _code(exc) == "needs_remap"
    # Old external report must not be passed off as the refreshed result.
    with pytest.raises(BIError) as exc_report:
        svc.report(old_snapshot["snapshot_id"], confirmed=True)
    assert _code(exc_report) == "stale_authorization"

    remapped = copy.deepcopy(old_spec)
    remapped["data_version"] = current_version
    remapped["field_map"] = {role: RENAME_MAP.get(col, col) if col in RENAME_MAP else col for role, col in old_spec["field_map"].items() if col}
    remapped["field_map"].setdefault("currency", None)
    assert remapped["field_map"]["amount"] == "订单金额"
    preview = svc.preview_dashboard(did, remapped, stage="edit")
    assert preview["snapshot"]["cache"]["hit"] is False
    assert preview["snapshot"]["metrics"]["net_sales"]["value"] == "200.00"
    assert preview["snapshot"]["kpis"] == old_snapshot["kpis"]
    for metric_id in old_snapshot["kpis"]:
        assert preview["snapshot"]["metrics"][metric_id]["value"] == old_snapshot["metrics"][metric_id]["value"]
    saved = svc.update_dashboard(did, remapped, stage="save")
    assert saved["dashboard"]["spec_version"] == old_spec["spec_version"] + 1
    assert saved["snapshot"]["field_map"]["refund"] == "退款金额"
    assert saved["snapshot"]["snapshot_id"] != old_snapshot["snapshot_id"]
    # Old snapshot id is stale; sentinel values from the pre-rename scope never leak.
    with pytest.raises(BIError):
        svc.report(old_snapshot["snapshot_id"], confirmed=True)
    html = svc.report(saved["snapshot"]["snapshot_id"], confirmed=True)["html"]
    for raw in ("S1-ORD-CANCEL", "S1-CUST-A", "S1-ORD-OTHER"):
        assert raw not in html
    assert "200.00" in html


# --------------------------------------------------------------------------- #
# Cache axes, principals, revocation, deletion and report privacy
# --------------------------------------------------------------------------- #
def test_cache_hits_100_times_and_all_eight_axes_change_key(s1):
    store, svc, meta, root = s1
    spec = _s1_spec(svc, meta.id)
    created = svc.create_dashboard(spec)
    assert created["snapshot"]["cache"]["hit"] is False
    did = created["dashboard"]["dashboard_id"]
    svc.reset_stats()
    for _ in range(100):
        result = svc.open_dashboard(did)
        assert result["snapshot"]["cache"]["hit"] is True
    m = svc.metrics()
    assert m["cache"]["hits"] == 100 and m["cache"]["misses"] == 0
    assert m["snapshots_generated"] == 0

    fp = svc.authz_fingerprint(meta.id)
    base = svc.cache_axes(spec, recipient="local:view", authz_fingerprint=fp)
    axes = {}
    axes["data_version"] = svc.cache_axes({**spec, "data_version": "f" * 64}, recipient="local:view", authz_fingerprint=fp)
    axes["semantics"] = svc.cache_axes({**spec, "metrics": ["net_sales"]}, recipient="local:view", authz_fingerprint=fp)
    axes["metrics_definition"] = svc.cache_axes({**spec, "charts": [{**spec["charts"][0], "metric": "orders"}, *spec["charts"][1:]]}, recipient="local:view", authz_fingerprint=fp)
    axes["filters"] = svc.cache_axes(spec, recipient="local:view", authz_fingerprint=fp, filters={"month": "2026-05", "regions": ["华东"], "channels": ["渠道A"]})
    axes["user"] = svc.for_principal("bob").cache_axes(spec, recipient="local:view", authz_fingerprint=fp)
    # Cache payload is aggregate-only: no raw identifiers from the fixture.
    # Inspect before revocation purges the entries.
    cache_file = root / "cache" / f"{created['snapshot']['cache']['cache_key']}.json"
    assert cache_file.exists()
    blob = cache_file.read_text(encoding="utf-8")
    for raw in ("S1-ORD-A1", "S1-CUST-A", "S1-ORD-CANCEL"):
        assert raw not in blob
    for secret in ("api_key", "sk-", "password", "token"):
        assert secret not in blob.lower()
    svc.note_revocation(meta.id)
    fp2 = svc.authz_fingerprint(meta.id)
    assert fp2 != fp
    axes["authorization"] = svc.cache_axes(spec, recipient="local:view", authz_fingerprint=fp2)
    axes["recipient"] = svc.cache_axes(spec, recipient="local:export:pdf", authz_fingerprint=fp2)
    keys = [svc._cache_key(base)] + [svc._cache_key(a) for a in axes.values()]
    assert len(set(keys)) == 8, list(axes) + ["base"]

    assert list((root / "cache").glob("*.json")) == []


def test_second_principal_is_isolated_and_cannot_read_or_export(s1):
    _store, svc, meta, root = s1
    spec = _s1_spec(svc, meta.id)
    alice = svc.create_dashboard(spec)
    snap_id = alice["snapshot"]["snapshot_id"]
    bob = svc.for_principal("bob")
    assert bob.authz_fingerprint(meta.id) != svc.authz_fingerprint(meta.id)
    assert bob.list_dashboards() == []
    with pytest.raises(BIError) as exc:
        bob.open_dashboard(alice["dashboard"]["dashboard_id"])
    assert _code(exc) == "dashboard_not_found"
    with pytest.raises(BIError):
        bob.get_snapshot(snap_id)
    with pytest.raises(BIError):
        bob.report(snap_id, confirmed=True)
    # Bob can compute his own authorized local dashboard with his own owner/key.
    own = bob.create_dashboard(spec)
    assert own["snapshot"]["owner"] == "bob"
    assert own["snapshot"]["cache"]["cache_key"] != alice["snapshot"]["cache"]["cache_key"]
    assert own["snapshot"]["snapshot_id"] != snap_id
    assert own["snapshot"]["metrics"]["net_sales"]["value"] == "200.00"


def test_revocation_invalidates_cache_snapshot_and_recompute_has_new_identity(s1):
    store, svc, meta, root = s1
    spec = _s1_spec(svc, meta.id)
    created = svc.create_dashboard(spec)
    did = created["dashboard"]["dashboard_id"]
    old = created["snapshot"]
    old_fp = old["authz_fingerprint"]
    assert svc.open_dashboard(did)["snapshot"]["cache"]["hit"] is True

    new_fp = svc.note_revocation(meta.id)
    assert new_fp != old_fp
    svc.reset_stats()
    # Old snapshot cannot be read, reopened as current, refreshed, or exported.
    with pytest.raises(BIError) as exc:
        svc.get_snapshot(old["snapshot_id"])
    assert _code(exc) == "stale_authorization"
    with pytest.raises(BIError) as exc_open:
        svc.report(old["snapshot_id"], confirmed=True)
    assert _code(exc_open) == "stale_authorization"
    with pytest.raises(BIError):
        svc.report(old["snapshot_id"])
    stale_open = svc.open_dashboard(did)
    assert stale_open["snapshot"] is None
    assert stale_open["snapshot_state"]["valid"] is False
    # Local L0-L2 may re-authorize and recompute; it must be a real miss with new identity.
    fresh = svc.preview_dashboard(did, stale_open["dashboard"], stage="filter")
    snap = fresh["snapshot"]
    assert snap["cache"]["hit"] is False
    assert svc.metrics()["cache"]["hits"] == 0 and svc.metrics()["cache"]["misses"] >= 1
    assert snap["authz_fingerprint"] == new_fp != old_fp
    assert snap["snapshot_id"] != old["snapshot_id"]
    assert snap["generated_at"] > old["generated_at"]
    assert snap["metrics"]["net_sales"]["value"] == "200.00"
    # Saving/refreshing after re-authorization may reuse the NEW cache entry,
    # never the revoked one; the fresh snapshot identity is persisted.
    refreshed = svc.update_dashboard(did, stale_open["dashboard"], stage="refresh")
    assert refreshed["snapshot"]["authz_fingerprint"] == new_fp
    assert refreshed["snapshot"]["snapshot_id"] != old["snapshot_id"]
    assert refreshed["dashboard"]["last_snapshot_id"] == refreshed["snapshot"]["snapshot_id"]
    # Equals the no-revoked-grant baseline recomputation.
    baseline_svc = BIService(store, root=root.parent / "bi_baseline")
    baseline = baseline_svc.create_dashboard(spec)["snapshot"]
    assert snap["metrics"] == baseline["metrics"]
    assert snap["comparisons"]["mom"]["metrics"]["net_sales"]["pct"] == baseline["comparisons"]["mom"]["metrics"]["net_sales"]["pct"] == 25.0
    # New snapshot can be exported; audit records revoke + recompute.
    exported = svc.report(snap["snapshot_id"], confirmed=True)
    assert exported["snapshot_id"] != old["snapshot_id"] and "200.00" in exported["html"]
    events = [e.get("event") for e in svc.audit_entries(limit=200)]
    assert "authorization_revoked" in events
    assert any(e in events for e in ("compute", "cache_miss", "recompute", "filter")) or svc.metrics()["cache"]["misses"] >= 1
    matches = list((root / "principals").glob(f"*/snapshots/{old['snapshot_id']}.json"))
    assert len(matches) == 1  # historical snapshot tombstoned by auth fingerprint; invalidation is not deletion/rewrite
    old_snapshot_file = matches[0]
    assert json.loads(old_snapshot_file.read_text(encoding="utf-8"))["authz_fingerprint"] == old_fp


def test_privacy_levels_and_outbound_recipient_are_denied(s1):
    _store, svc, meta, root = s1
    spec = _s1_spec(svc, meta.id)
    snap = svc.create_dashboard(spec)["snapshot"]
    for recipient in ("llm:cloud", "cloud", "email", "webhook"):
        with pytest.raises(BIError) as exc:
            svc.report(snap["snapshot_id"], recipient=recipient, confirmed=True)
        assert _code(exc) == "outbound_disabled"
    preview = svc.report(snap["snapshot_id"])
    policy = preview["policy"]
    assert policy["local_only"] is True
    assert policy["outbound_supported"] is False and policy["auto_share"] is False
    assert policy["remote_revoke_supported"] is False
    assert policy["includes_raw_rows"] is False and policy["includes_hidden_fields"] is False
    assert policy["includes_secrets"] is False and policy["includes_chat_history"] is False
    assert "无法远程撤回" in preview["risk_notice"] and "不会自动分享" in preview["risk_notice"]
    assert preview["scope_summary"]["period"] == "2026-06"
    html = preview["html"].lower()
    assert "<script" not in html and "javascript:" not in html and "http://" not in html and "https://" not in html

    level = {"value": "L3"}
    svc.set_privacy_provider(lambda: level["value"])
    with pytest.raises(BIError) as exc_level:
        svc.preview_dashboard(svc.list_dashboards()[0]["dashboard_id"], spec)
    assert _code(exc_level) == "local_access_denied"
    with pytest.raises(BIError):
        svc.report(snap["snapshot_id"], confirmed=True)
    # Refusing disclosure never breaks local computation in L0-L2.
    level["value"] = "L2"
    again = svc.preview_dashboard(svc.list_dashboards()[0]["dashboard_id"], spec)
    assert again["snapshot"]["metrics"]["net_sales"]["value"] == "200.00"


def test_purge_dataset_cascades_cache_dashboards_snapshots(s1):
    _store, svc, meta, root = s1
    snap = svc.create_dashboard(_s1_spec(svc, meta.id))["snapshot"]
    assert list((root / "cache").glob("*.json"))
    svc.purge_dataset(meta.id)
    assert list((root / "cache").glob("*.json")) == []
    assert svc.list_dashboards(meta.id) == []
    with pytest.raises(BIError):
        svc.get_snapshot(snap["snapshot_id"])
    with pytest.raises(BIError):
        svc.report(snap["snapshot_id"], confirmed=True)


# --------------------------------------------------------------------------- #
# Report layout and HTTP API
# --------------------------------------------------------------------------- #
def test_report_html_is_standalone_a4_with_required_sections_and_trace(s1):
    _store, svc, meta, _root = s1
    snap = svc.create_dashboard(_s1_spec(svc, meta.id))["snapshot"]
    report = svc.report(snap["snapshot_id"])
    html = report["html"]
    low = html.lower()
    assert "<!doctype html" in low or "<html" in low
    assert "@page" in low and "a4" in low and "size: a4" in low.replace("size:a4", "size: a4")
    assert "@page" in low and "size: a4 portrait" in low.replace("size:a4", "size: a4")
    # One explicit A4 sheet per logical page, each carrying its own printed page
    # number. The cover/scope sheet, KPI sheet and six chart/table sheets for this
    # minimal slice total nine; the production example (36 months, more trace
    # rows, contribution dimensions) expands the chart and trace sheets.
    sheets = [int(x) for x in re.findall(r'data-sheet="(\d+)"', html)]
    assert sheets == list(range(1, 10))
    assert len(re.findall(r'<div class="page(?: |")', html)) == 9
    assert re.search(r"第 \d+ / 9 页", html)
    # KPI cards have their own sheet so a growing grid can never spill onto an
    # un-headed physical page and desynchronise the printed page numbers.
    assert re.search(r'data-sheet="2" data-sections="kpis"', html)
    assert re.search(r'data-sheet="3" data-sections="changes"', html)
    # No font-dependent arrow glyphs in the printed metric cards.
    assert "▲" not in html and "▼" not in html and "■" not in html
    for marker in ("<script", "chat-sidebar", "chatpanel", "iframe", "fetch(", "xmlhttprequest"):
        assert marker not in low
    sections = {"period", "scope", "kpis", "changes", "charts", "insights", "definitions", "trace"}
    declared = ",".join(re.findall(r'data-sections="([^"]+)"', html)).split(",")
    assert set(declared) == sections
    # required content: period, scope, metrics with units/period, changes, insights, limitations, trace rows
    for expected in ("2026-06", "华东", "渠道A", "净销售额", "订单量", "客单价", "购买客户数", "元", "单", "口径", "限制", "追溯"):
        assert expected in html
    assert snap["snapshot_id"] in html
    assert "200.00" in html and "100.00" in html
    # local narrative is evidence-bound and avoids causal wording
    for causal in ("导致", "因为", "归因于", "必然", "一定会", "预计将"):
        assert causal not in html
    assert "不推断原因" in html or "不构成因果" in html
    filename = report["filename"]
    assert filename.endswith(".pdf") and "2026-06" in filename
    # print CSS: explicit page-break control and no clipping of long tables
    for css in ("break-inside", "page-break", "overflow-wrap", "word-break", "thead"):
        assert css in low


def test_http_routes_roundtrip_and_ignore_client_forged_principal(s1, monkeypatch):
    from dataagent import sidecar
    from dataagent.bi.routes import router

    _store, svc, meta, _root = s1
    monkeypatch.setattr(sidecar, "BISVC", svc)
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    r = client.get("/api/bi/meta")
    assert r.status_code == 200
    meta_json = r.json()
    assert meta_json["skills"][0]["id"] == "dashboard-report" and meta_json["skills"][0]["load"] == "on_demand"
    assert meta_json["policies"]["total_llm_calls"] == 0
    assert meta_json["policies"]["local_suppression"] is False
    assert meta_json["policies"]["outbound_min_cell"] == 5
    schema = client.get(f"/api/bi/schema/{meta.id}")
    assert schema.status_code == 200 and schema.json()["ready"] is True
    draft = client.post("/api/bi/draft", json={"dataset_id": meta.id, "title": "HTTP 合成"})
    assert draft.status_code == 200
    spec = _s1_spec(svc, meta.id)
    created = client.post("/api/bi/dashboards", json={"spec": spec})
    assert created.status_code == 200, created.text
    did = created.json()["dashboard"]["dashboard_id"]
    snap_id = created.json()["snapshot"]["snapshot_id"]
    # Forged principal headers are ignored; the server-side principal owns everything.
    listed = client.get("/api/bi/dashboards", headers={"x-dataagent-user": "mallory"})
    assert listed.status_code == 200 and any(x["dashboard_id"] == did for x in listed.json()["dashboards"])
    opened = client.get(f"/api/bi/dashboards/{did}", headers={"x-dataagent-user": "mallory"})
    assert opened.status_code == 200 and opened.json()["snapshot"]["owner"] == svc.principal
    # Cross-principal IDs fail with a 4xx, not someone else's data.
    alice_snap = created.json()["snapshot"]["snapshot_id"]
    bob = svc.for_principal("bob")
    monkeypatch.setattr(sidecar, "BISVC", bob)
    denied = client.get(f"/api/bi/snapshots/{alice_snap}", headers={"x-dataagent-user": svc.principal})
    assert denied.status_code in (403, 404)
    monkeypatch.setattr(sidecar, "BISVC", svc)

    # Filter preview, invalid spec, report preview/export through HTTP.
    preview_spec = copy.deepcopy(created.json()["snapshot"] and svc.open_dashboard(did)["dashboard"])
    preview_spec["filters"] = {"month": "2026-05", "regions": ["华东"], "channels": ["渠道A"]}
    prev = client.post(f"/api/bi/dashboards/{did}/preview", json={"spec": preview_spec, "stage": "filter"})
    assert prev.status_code == 200, prev.text
    assert prev.json()["snapshot"]["metrics"]["net_sales"]["value"] == "160.00"
    bad = copy.deepcopy(preview_spec)
    bad["metrics"] = ["gross_margin"]
    err = client.post(f"/api/bi/dashboards/{did}/preview", json={"spec": bad, "stage": "edit"})
    assert err.status_code == 422 and err.json()["detail"]["code"] == "unknown_metric"
    pv = client.post("/api/bi/reports/preview", json={"snapshot_id": snap_id})
    assert pv.status_code == 200 and pv.json()["preview"] is True
    ex = client.post("/api/bi/reports/export", json={"snapshot_id": snap_id, "confirmed": True, "recipient": "local_file"})
    assert ex.status_code == 200 and ex.json()["preview"] is False and "200.00" in ex.json()["html"]
    denied_out = client.post("/api/bi/reports/export", json={"snapshot_id": snap_id, "confirmed": True, "recipient": "cloud"})
    assert denied_out.status_code == 403
    meta_resp = client.get("/api/bi/meta")
    assert meta_resp.json()["policies"]["total_llm_calls"] == 0
