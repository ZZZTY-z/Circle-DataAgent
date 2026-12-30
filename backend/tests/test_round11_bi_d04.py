"""R11 repair-round-2 regressions for continuous calendar coverage (D-04, as
clarified by t15/t16/t17) and report/trace presentation.

The covered calendar is the continuous natural-month span between the first
and last observed months.  Interior unobserved months are true-zero slices for
explicit selection and comparison bases; only months outside that span are
missing data.  Trends still draw observed months only.

All rows are synthetic fixtures built locally in this file.  Expected values
are independent test literals; none is imported from product logic.
"""
from __future__ import annotations

import copy
import html
import json
import re

import pytest

from dataagent.bi.service import BIService
from dataagent.bi.synthetic import COLUMNS, make_variants, write_csv
from dataagent.store import DatasetStore


def _row(order, date, customer, region, channel, amount, refund, status="已完成"):
    return {
        "订单号": order, "订单日期": date, "客户ID": customer, "区域": region,
        "渠道": channel, "商品": "合成测试商品", "数量": 1, "金额": amount,
        "退款额": refund, "订单状态": status,
    }


def _s1_rows():
    return [
        _row("S1-ORD-A1", "2026-06-05", "S1-CUST-A", "华东", "渠道A", 60.0, 0.0),
        _row("S1-ORD-A1", "2026-06-05", "S1-CUST-A", "华东", "渠道A", 40.0, 0.0),
        _row("S1-ORD-A2", "2026-06-18", "S1-CUST-A", "华东", "渠道A", 120.0, 20.0, "部分退款"),
        _row("S1-ORD-CANCEL", "2026-06-20", "S1-CUST-X", "华东", "渠道A", 500.0, 0.0, "已取消"),
        _row("S1-ORD-OTHER", "2026-06-21", "S1-CUST-Y", "华北", "渠道B", 999.0, 0.0),
        _row("S1-ORD-PREV", "2026-05-10", "S1-CUST-B", "华东", "渠道A", 160.0, 0.0),
        _row("S1-ORD-PREV-OTHER", "2026-05-11", "S1-CUST-Z", "华北", "渠道B", 777.0, 0.0),
        _row("S1-ORD-YOY", "2025-06-10", "S1-CUST-C", "华东", "渠道A", 100.0, 0.0),
    ]


def _service(tmp_path, rows, label):
    store = DatasetStore(tmp_path / "datasets")
    csv_path = tmp_path / f"{label}.csv"
    write_csv(csv_path, rows, COLUMNS)
    meta = store.ingest(csv_path, label)
    svc = BIService(store, root=tmp_path / "bi", clock=lambda: "2026-07-01T00:00:00Z")
    return svc, meta


def _spec(svc, dataset_id, name, **filters):
    draft = svc.draft(dataset_id, name)
    spec = copy.deepcopy(draft["draft_spec"])
    spec["name"] = name
    spec["filters"] = {"month": "2026-06", "regions": [], "channels": []}
    spec["filters"].update(filters)
    return draft, spec


def test_d04_observed_only_coverage_trend_confirmation_and_report(tmp_path):
    svc, meta = _service(tmp_path, _s1_rows(), "S1 观测覆盖")
    draft, spec = _spec(svc, meta.id, "S1 口径与报告", regions=["华东"], channels=["渠道A"])

    # The first-creation confirmation must disclose both observed months and
    # the continuous calendar.  This fixture has 3 observed months inside a
    # 13-month calendar span; the ten interior gaps are listed, not hidden.
    period = draft["confirmation"]["period"]
    missing_expected = [f"2025-{m:02d}" for m in range(7, 13)] + [f"2026-{m:02d}" for m in range(1, 5)]
    assert period["coverage_start"] == "2025-06" and period["coverage_end"] == "2026-06"
    assert period["observed_months"] == 3
    assert period["calendar_span_months"] == 13
    assert period["missing_months"] == missing_expected
    assert all(token in period["coverage_note"] for token in ("连续自然月", "按空切片真实零处理", "不补零", "不占位"))
    assert all(metric.get("missing") for metric in draft["confirmation"]["metrics"])

    created = svc.create_dashboard(spec)
    snap = created["snapshot"]
    assert snap["scope"]["data_coverage"] == {
        "start": "2025-06", "end": "2026-06", "months": 3, "observed_months": 3,
        "calendar_span_months": 13, "missing_months": missing_expected,
    }
    # Known-answer S1 is unchanged: 60+40+120-20=200; two orders; AOV 100; one
    # customer; previous month 160 => +25.0%; prior-year month 100 => +100.0%.
    current = snap["metrics"]
    assert (current["net_sales"]["value"], current["orders"]["value"], current["avg_order_value"]["value"],
            current["purchasing_customers"]["value"]) == ("200.00", "2", "100.00", "1")
    assert snap["comparisons"]["mom"]["metrics"]["net_sales"]["display"] == "+25.0%"
    assert snap["comparisons"]["yoy"]["metrics"]["net_sales"]["display"] == "+100.0%"

    # Only the three months actually present in the CSV may enter the trend.
    # There is no null/zero placeholder for any of the ten calendar gaps.
    trend = snap["trends"]["trend"]
    assert trend["window"] == "coverage" and trend["start"] == "2025-06" and trend["end"] == "2026-06"
    assert [p["month"] for p in trend["points"]] == ["2025-06", "2026-05", "2026-06"]
    assert [p["value"] for p in trend["points"]] == [100.0, 160.0, 200.0]
    assert all(p["status"] == "ok" and p["complete"] is True and p["value"] is not None for p in trend["points"])
    assert all(month not in json.dumps(trend, ensure_ascii=False) for month in missing_expected)
    assert any("2025-07" in line and "按空切片真实零处理" in line and "可作基期" in line and "趋势不补零" in line for line in snap["limitations"])

    trace_current = {t["metric_id"]: t for t in snap["trace"] if t["role"] == "current"}
    for metric_id in ("net_sales", "orders", "avg_order_value", "purchasing_customers"):
        assert trace_current[metric_id]["value"] == current[metric_id]["value"]
        assert trace_current[metric_id]["filters"] == {"month": "2026-06", "regions": ["华东"], "channels": ["渠道A"]}

    preview = svc.report(snap["snapshot_id"])
    exported = svc.report(snap["snapshot_id"], confirmed=True)
    assert preview["preview"] is True and exported["preview"] is False
    assert preview["snapshot_id"] == exported["snapshot_id"] == snap["snapshot_id"]
    page = exported["html"]
    for expected in ("200.00", "100.00", "+25.0%", "+100.0%", "实际观测 3 个月", "覆盖区间为数据首末观测月之间的连续自然月", "窗内未观测月份按空切片真实零处理并可作基期", "趋势只绘制实际存在记录的月份，缺失月份不补零、不占位"):
        assert expected in page
    assert "13 个自然月" not in page and "在趋势中保留位置" not in page
    assert snap["snapshot_id"] in html.unescape(page)


def test_d04_interior_gap_is_true_zero_slice_and_executable_base_while_trend_stays_observed(tmp_path):
    variants = make_variants(tmp_path / "variants", months=36, missing_month="2024-12")
    store = DatasetStore(tmp_path / "missing_ds")
    meta = store.ingest(tmp_path / "variants" / variants["missing_month"]["file"], "缺月份")
    svc = BIService(store, root=tmp_path / "missing_bi", clock=lambda: "2026-07-01T00:00:00Z")
    draft, spec = _spec(svc, meta.id, "缺月份完整覆盖")
    assert draft["confirmation"]["period"]["observed_months"] == 35
    assert draft["confirmation"]["period"]["calendar_span_months"] == 36
    assert draft["confirmation"]["period"]["missing_months"] == ["2024-12"]

    snap = svc.create_dashboard(spec)["snapshot"]
    coverage = snap["scope"]["data_coverage"]
    assert coverage == {
        "start": "2023-07", "end": "2026-06", "months": 35, "observed_months": 35,
        "calendar_span_months": 36, "missing_months": ["2024-12"],
    }
    points = snap["trends"]["trend"]["points"]
    months = [p["month"] for p in points]
    assert len(points) == len(months) == len(set(months)) == 35
    assert months == sorted(months) and "2024-12" not in months
    index = months.index("2024-11")
    assert months[index + 1] == "2025-01"  # consecutive observations skip the gap
    assert all(p["value"] is not None and p["status"] != "missing_data" for p in points)
    assert any("2024-12" in line and "按空切片真实零处理" in line and "可作基期" in line and "趋势不补零" in line for line in snap["limitations"])

    # A legitimate interior gap is executable.  It is inside the covered
    # calendar and has no rows: additive/count metrics are genuine zero,
    # AOV is not comparable because its denominator is zero.  It is never
    # rejected as malformed and never labelled missing_data.
    gap_spec = copy.deepcopy(spec)
    gap_spec["name"] = "查看缺失月份"
    gap_spec["filters"]["month"] = "2024-12"
    gap_snap = svc.create_dashboard(gap_spec)["snapshot"]
    gap_metrics = gap_snap["metrics"]
    for metric_id, expected_value in (("net_sales", "0.00"), ("orders", "0"), ("refund_amount", "0.00"), ("gross_sales", "0.00"), ("purchasing_customers", "0")):
        metric = gap_metrics[metric_id]
        assert metric["status"] == "zero" and metric["complete"] is True
        assert metric["reason"] is None and metric["value"] == expected_value and metric["numeric"] == 0
    aov = gap_metrics["avg_order_value"]
    assert aov["status"] == "not_comparable" and aov["reason"] == "zero_denominator"
    assert aov["complete"] is True and aov["value"] is None and aov["numeric"] is None
    assert gap_snap["cards"]["current"]["status"] == "zero"
    assert gap_snap["scope_valid_line_count"] == 0 and gap_snap["scope_cancelled_line_count"] == 0
    # Previous month is observed and positive: additive/count declines are a
    # real -100.0%, while AOV is zero-denominator on the current side.
    gap_mom = gap_snap["comparisons"]["mom"]["metrics"]
    for metric_id in ("net_sales", "orders", "refund_amount", "gross_sales", "purchasing_customers"):
        growth = gap_mom[metric_id]
        assert growth["status"] == "ok" and growth["pct"] == -100.0
        assert growth["display"] == "-100.0%" and growth["complete"] is True
    assert gap_mom["avg_order_value"]["status"] == "not_comparable" and gap_mom["avg_order_value"]["reason"] == "zero_denominator"
    # Prior-year December 2023 is observed and positive in this 36-month
    # fixture, so additive/count metrics decline a genuine -100.0% from the
    # true-zero current month; AOV is zero-denominator on the current side.
    gap_yoy = gap_snap["comparisons"]["yoy"]["metrics"]
    for metric_id in ("net_sales", "orders", "refund_amount", "gross_sales", "purchasing_customers"):
        growth = gap_yoy[metric_id]
        assert growth["status"] == "ok" and growth["pct"] == -100.0
        assert growth["display"] == "-100.0%" and growth["base_value"] is not None
    assert gap_yoy["avg_order_value"]["status"] == "not_comparable" and gap_yoy["avg_order_value"]["reason"] == "zero_denominator"
    gap_html = svc.report(gap_snap["snapshot_id"], confirmed=True)["html"]
    assert "2024-12" in gap_html and "按空切片真实零处理" in gap_html and "真实零" in gap_html and "零分母" in gap_html
    # The trend still omits the gap; it is never drawn as an observed point.
    assert "2024-12" not in [p["month"] for p in gap_snap["trends"]["trend"]["points"]]
    assert any(row["role"] == "current" and row["metric_id"] == "net_sales" and row["value"] == "0.00" and row["status"] == "zero" for row in gap_snap["trace"])

    # January's previous calendar month is the interior gap December.  Do not
    # borrow November and do not fabricate a value: December is the true-zero
    # base.  Nonpositive base suppresses growth with nonpositive_base; AOV has
    # no valid base orders, hence zero_denominator.  Absolute deltas remain
    # factual for computable additive/count metrics.
    jan_spec = copy.deepcopy(spec)
    jan_spec["name"] = "缺失基期"
    jan_spec["filters"]["month"] = "2025-01"
    jan_created = svc.create_dashboard(jan_spec)
    jan = jan_created["snapshot"]
    mom = jan["comparisons"]["mom"]
    assert mom["month"] == "2024-12" and mom["status"] == "zero" and mom["valid_line_count"] == 0
    for metric_id in ("net_sales", "orders", "refund_amount", "gross_sales", "purchasing_customers"):
        growth = mom["metrics"][metric_id]
        assert growth["status"] == "not_comparable" and growth["reason"] == "nonpositive_base"
        assert growth["pct"] is None and growth["display"] == "不可比"
        assert growth["base_value"] is not None and growth["base_numeric"] == 0
        assert growth["absolute_delta"] is not None
        assert growth["reason_text"] == "对比期基数为零或为负，增长率无业务意义"
    assert mom["metrics"]["net_sales"]["absolute_delta"] == "+375.00"
    assert mom["metrics"]["orders"]["absolute_delta"] == "+7"
    assert mom["metrics"]["avg_order_value"]["status"] == "not_comparable"
    assert mom["metrics"]["avg_order_value"]["reason"] == "zero_denominator"
    assert mom["metrics"]["avg_order_value"]["base_value"] is None
    assert mom["metrics"]["avg_order_value"]["pct"] is None
    assert jan["metrics"]["net_sales"]["status"] == "ok"
    assert "2024-12" not in [p["month"] for p in jan["trends"]["trend"]["points"]]

    # Saved dashboard reopens from disk, still bound to the same frozen
    # snapshot and same comparison-base semantics after later snapshots exist.
    reopened = svc.open_dashboard(jan_created["dashboard"]["dashboard_id"])
    reopened_text = json.dumps(reopened, ensure_ascii=False)
    assert jan["snapshot_id"] in reopened_text and "nonpositive_base" in reopened_text
    again = svc.get_snapshot(jan["snapshot_id"])
    assert again["comparisons"]["mom"]["metrics"]["net_sales"]["reason"] == "nonpositive_base"
    assert again["snapshot_id"] == jan["snapshot_id"] and again["generated_at"] == jan["generated_at"]
    assert svc.report(jan["snapshot_id"])["snapshot_id"] == jan["snapshot_id"]
    assert gap_snap["snapshot_id"] != jan["snapshot_id"] != snap["snapshot_id"]


def test_t17_interior_gap_zero_base_is_nonpositive_not_no_base_and_aov_keeps_zero_denominator(tmp_path):
    """S5/S6/S9 regression: unobserved months *inside* the 16-month span.

    Observed rows exist only in 2025-06, 2026-05, 2026-06 and 2026-09.  An
    explicit 2026-07 or 2026-08 slice is an empty true-zero month; its previous
    month and prior-year month may themselves be interior gaps (true-zero
    bases).  Outside-window months remain missing_data/no_base.
    """
    rows = _s1_rows() + [_row("S9-OBS-END", "2026-09-09", "S9-CUST-END", "华南", "渠道B", 50.0, 0.0)]
    svc, meta = _service(tmp_path, rows, "S9 窗内真实零与零基期")
    draft, _ = _spec(svc, meta.id, "窗内真实零", regions=["华东"], channels=["渠道A"])
    period = draft["confirmation"]["period"]
    assert period["coverage_start"] == "2025-06" and period["coverage_end"] == "2026-09"
    assert period["observed_months"] == 4 and period["calendar_span_months"] == 16
    assert "2026-07" in period["missing_months"] and "2026-08" in period["missing_months"]

    # S5 shape: current zero, previous observed positive, prior-year interior gap.
    _, july_spec = _spec(svc, meta.id, "窗内缺口零值", month="2026-07", regions=["华东"], channels=["渠道A"])
    july = svc.create_dashboard(july_spec)["snapshot"]
    current = july["metrics"]
    assert (current["net_sales"]["value"], current["net_sales"]["numeric"], current["net_sales"]["status"], current["net_sales"]["complete"]) == ("0.00", 0.0, "zero", True)
    assert (current["orders"]["value"], current["orders"]["numeric"], current["orders"]["status"], current["orders"]["complete"]) == ("0", 0, "zero", True)
    assert (current["purchasing_customers"]["value"], current["purchasing_customers"]["numeric"], current["purchasing_customers"]["status"]) == ("0", 0, "zero")
    assert (current["refund_amount"]["status"], current["gross_sales"]["status"]) == ("zero", "zero")
    assert current["avg_order_value"]["status"] == "not_comparable" and current["avg_order_value"]["reason"] == "zero_denominator"
    assert current["avg_order_value"]["value"] is None and current["avg_order_value"]["numeric"] is None
    mom = july["comparisons"]["mom"]
    assert mom["month"] == "2026-06" and mom["status"] == "ok"
    for metric_id in ("net_sales", "orders", "refund_amount", "gross_sales", "purchasing_customers"):
        growth = mom["metrics"][metric_id]
        assert growth["status"] == "ok" and growth["pct"] == -100.0 and growth["display"] == "-100.0%"
        assert growth["base_numeric"] is not None and growth["base_numeric"] > 0
    assert mom["metrics"]["net_sales"]["base_numeric"] == 200.0 and mom["metrics"]["orders"]["base_numeric"] == 2
    assert mom["metrics"]["avg_order_value"]["status"] == "not_comparable" and mom["metrics"]["avg_order_value"]["reason"] == "zero_denominator"
    yoy = july["comparisons"]["yoy"]
    assert yoy["month"] == "2025-07" and yoy["status"] == "zero"
    assert yoy["valid_line_count"] == 0 and yoy["reason"] is None
    for metric_id in ("net_sales", "orders", "refund_amount", "gross_sales", "purchasing_customers"):
        growth = yoy["metrics"][metric_id]
        assert growth["status"] == "not_comparable" and growth["reason"] == "nonpositive_base"
        assert growth["display"] == "不可比" and growth["pct"] is None
        assert growth["base_status"] == "zero" and growth["base_value"] != "缺数据" and growth["base_numeric"] == 0
        assert growth["reason_text"] == "对比期基数为零或为负，增长率无业务意义"
    assert yoy["metrics"]["avg_order_value"]["status"] == "not_comparable" and yoy["metrics"]["avg_order_value"]["reason"] == "zero_denominator"
    # Observations, not gaps, are plotted.
    assert [p["month"] for p in july["trends"]["trend"]["points"]] == ["2025-06", "2026-05", "2026-06", "2026-09"]
    assert "2026-07" not in json.dumps(july["trends"], ensure_ascii=False)
    # Trace keeps the current true-zero fact and the exact zero-base reason.
    trace_current = {t["metric_id"]: t for t in july["trace"] if t["role"] == "current"}
    assert trace_current["net_sales"]["value"] == "0.00" and trace_current["net_sales"]["numeric"] == 0.0 and trace_current["net_sales"]["status"] == "zero"
    assert trace_current["avg_order_value"]["value"] == "不可比" and trace_current["avg_order_value"]["reason"] == "zero_denominator"
    trace_yoy_base = {t["metric_id"]: t for t in july["trace"] if t["role"] == "yoy_base"}
    assert trace_yoy_base["net_sales"]["value"] == "0.00" and trace_yoy_base["net_sales"]["status"] == "zero" and trace_yoy_base["net_sales"]["period_month"] == "2025-07"
    trace_yoy = {t["metric_id"]: t for t in july["trace"] if t["role"] == "yoy"}
    assert trace_yoy["net_sales"]["value"] == "不可比" and trace_yoy["net_sales"]["reason"] == "nonpositive_base"
    page = svc.report(july["snapshot_id"], confirmed=True)["html"]
    assert "真实零" in page and "nonpositive_base" in page and "zero_denominator" in page and "no_base" in page
    # The report narrative states factual zero and the real reason; it does not
    # incorrectly claim the prior-year month is outside coverage.
    assert "2025-07" in page and "本月为 0.00 元（真实零）" in page

    # S6 shape: current zero and both previous/prior-year bases are interior gaps.
    _, august_spec = _spec(svc, meta.id, "零值对零基期", month="2026-08", regions=["华东"], channels=["渠道A"])
    august = svc.create_dashboard(august_spec)["snapshot"]
    assert august["metrics"]["net_sales"]["status"] == "zero" and august["metrics"]["net_sales"]["value"] == "0.00"
    for role, base_month in (("mom", "2026-07"), ("yoy", "2025-08")):
        block = august["comparisons"][role]
        assert block["month"] == base_month and block["status"] == "zero" and block["valid_line_count"] == 0
        for metric_id in ("net_sales", "orders", "refund_amount", "gross_sales", "purchasing_customers"):
            growth = block["metrics"][metric_id]
            assert growth["status"] == "not_comparable" and growth["reason"] == "nonpositive_base"
            assert growth["base_status"] == "zero" and growth["base_numeric"] == 0 and growth["pct"] is None
        assert block["metrics"]["avg_order_value"]["reason"] == "zero_denominator"
    # Outside the calendar span the same explicit filter remains missing data/no_base.
    _, outside_spec = _spec(svc, meta.id, "窗外缺数据", month="2024-07", regions=["华东"], channels=["渠道A"])
    outside = svc.create_dashboard(outside_spec)["snapshot"]
    for metric in outside["metrics"].values():
        assert metric["status"] == "missing_data" and metric["reason"] == "out_of_coverage"
        assert metric["value"] is None and metric["numeric"] is None
    for growth in outside["comparisons"]["mom"]["metrics"].values():
        assert growth["status"] == "not_comparable" and growth["reason"] == "current_missing_data"
    for metric_id in ("net_sales", "orders", "refund_amount", "gross_sales", "purchasing_customers"):
        assert outside["comparisons"]["yoy"]["metrics"][metric_id]["status"] == "not_comparable"


def test_d04_legitimate_unseen_dimension_values_execute_with_honest_zero(tmp_path):
    svc, meta = _service(tmp_path, _s1_rows(), "S1 未观测维度")

    # Out-of-coverage month + unseen-but-well-formed dimension names: executes
    # as missing data (month is unobserved), not as an unknown-filter error.
    _, future = _spec(svc, meta.id, "未观测月份与区域", month="2030-01", regions=["火星"], channels=["未观测渠道"])
    future_snap = svc.create_dashboard(future)["snapshot"]
    assert future_snap["metrics"]["net_sales"]["status"] == "missing_data"
    assert future_snap["metrics"]["net_sales"]["reason"] == "out_of_coverage"
    assert future_snap["comparisons"]["mom"]["metrics"]["net_sales"]["reason"] == "current_missing_data"
    assert [p["month"] for p in future_snap["trends"]["trend"]["points"]] == ["2025-06", "2026-05", "2026-06"]

    # Observed month, legitimate region with no matching rows: a verified empty
    # slice is genuine zero sales/orders/customers, not partial and not missing.
    _d, unseen = _spec(svc, meta.id, "未观测区域真实零", month="2026-06", regions=["火星"], channels=[])
    zero = svc.create_dashboard(unseen)["snapshot"]
    assert zero["metrics"]["net_sales"]["value"] == "0.00" and zero["metrics"]["net_sales"]["numeric"] == 0.0
    assert zero["metrics"]["net_sales"]["status"] == "zero" and zero["metrics"]["net_sales"]["complete"] is True
    assert zero["metrics"]["orders"]["numeric"] == 0 and zero["metrics"]["orders"]["status"] == "zero"
    assert zero["metrics"]["purchasing_customers"]["numeric"] == 0
    assert zero["metrics"]["avg_order_value"]["value"] is None
    assert zero["metrics"]["avg_order_value"]["status"] == "not_comparable"
    assert zero["metrics"]["avg_order_value"]["reason"] == "zero_denominator"
    assert zero["trends"]["trend"]["points"] and all(
        p["value"] == 0 and p["status"] == "zero" for p in zero["trends"]["trend"]["points"]
    )
    assert zero["comparisons"]["mom"]["metrics"]["net_sales"]["status"] == "not_comparable"
    assert zero["comparisons"]["mom"]["metrics"]["net_sales"]["reason"] == "nonpositive_base"
    # The selected dimension itself has no rows to rank; no fabricated members.
    for dimension in zero["contributions"]["contribution"]["dimensions"].values():
        assert dimension["entries"] == []

    # Well-formed unseen channel also executes; a malformed month still fails.
    _d, channel = _spec(svc, meta.id, "未观测渠道真实零", month="2026-06", regions=[], channels=["渠道Z"])
    zero_channel = svc.create_dashboard(channel)["snapshot"]
    assert zero_channel["metrics"]["net_sales"]["status"] == "zero"
    from dataagent.bi.errors import BIError

    bad = copy.deepcopy(channel)
    bad["name"] = "非法月份"
    bad["filters"]["month"] = "2030-13"
    with pytest.raises(BIError) as exc:
        svc.create_dashboard(bad)
    assert exc.value.code == "invalid_spec"


def test_trace_units_shares_and_report_rows_reconcile_without_duplicate_symbols(tmp_path):
    svc, meta = _service(tmp_path, _s1_rows(), "S1 追溯对账")
    _, spec = _spec(svc, meta.id, "全区域追溯", month="2026-06", regions=[], channels=[])
    snap = svc.create_dashboard(spec)["snapshot"]
    # S1 all-region June net = East/A 200 + North/B 999 = 1199.00.
    assert snap["metrics"]["net_sales"]["value"] == "1199.00"
    assert snap["metrics"]["orders"]["value"] == "3"
    assert snap["metrics"]["avg_order_value"]["value"] == "399.67"
    page = svc.report(snap["snapshot_id"], confirmed=True)["html"]
    trace = snap["trace"]
    assert len(trace) >= 37 and len({row["trace_id"] for row in trace}) == len(trace)

    shares = 0
    for row in trace:
        value = str(row["value"])
        assert value and value not in ("None", "null", "undefined")
        assert "%%" not in value and "不可比元" not in value and "不可比单" not in value
        if value.endswith("%") or value == "不可比":
            assert row.get("unit") == "", f"{row['trace_id']} must not append a unit to a ratio or unavailable growth"
        # Every numeric cell in the exported report is the exact same trace value.
        assert f'<span class="trace-num">{html.escape(value)}</span>' in page, row["trace_id"]
        if row.get("share_pct") is not None:
            shares += 1
            assert row["share_pct"] > 0 and str(row["share_display"]).endswith("%")
            assert f'<div class="trace-share">占比 {html.escape(str(row["share_display"]))}</div>' in page
            # Share is a separate block, never squeezed into the value line.
            assert str(row["share_display"]) not in value
    assert shares == 4, "two region and two channel net-sales contribution entries carry shares"
    assert len(re.findall(r'<td class="mono">T\d{3}</td>', page)) == len(trace)
    assert '<div class="trace-value-line">' in page and '<div class="trace-share">占比 83.3%</div>' in page
    # Long wrapped labels/ratios must be able to break rather than overflow the A4 cell.
    assert "overflow-wrap: anywhere" in page and ".trace-value-line" in page and "flex-wrap: wrap" in page

    # A ratio trace (growth) has no unit node; an amount keeps exactly one unit.
    growth = next(row for row in trace if row["role"] == "mom" and row["metric_id"] == "net_sales")
    amount = next(row for row in trace if row["role"] == "current" and row["metric_id"] == "net_sales")
    assert growth["value"] == "+28.0%" and growth["unit"] == ""
    assert amount["value"] == "1199.00" and amount["unit"] == "元"
    # Contribution trace numbers equal the chart's own frozen entries.
    entries = {e["label"]: e for e in snap["contributions"]["contribution"]["dimensions"]["region"]["entries"]}
    region_trace = {row["label"].split()[-1]: row for row in trace if row["role"] == "contribution_entry" and "区域贡献" in row["label"]}
    for label, entry in entries.items():
        assert region_trace[label]["value"] == entry["display"] == f"{entry['value']:.2f}"
        assert not str(entry["display"]).endswith("元")
        assert region_trace[label]["share_pct"] == entry["share_pct"]


def test_registry_boundary_notes_reach_confirmation_snapshot_and_report(tmp_path):
    """T7-F6: boundary notes are versioned registry content, not empty labels."""
    svc, meta = _service(tmp_path, _s1_rows(), "S1 边界说明")
    draft, spec = _spec(svc, meta.id, "S1 口径边界", regions=["华东"], channels=["渠道A"])
    snap = svc.create_dashboard(spec)["snapshot"]
    page = svc.report(snap["snapshot_id"], confirmed=True)["html"]

    required = {
        "net_sales": ("金额", "退款额", "partial", "不计增长率", "nonpositive_base", "no_base", "missing_data", "真实零"),
        "orders": ("订单号", "partial", "不计增长率", "nonpositive_base", "no_base", "missing_data", "真实零"),
        "avg_order_value": ("zero_denominator", "partial", "不计增长率", "nonpositive_base", "no_base", "missing_data", "真实零"),
        "purchasing_customers": ("客户标识", "partial", "不计增长率", "nonpositive_base", "no_base", "missing_data", "真实零"),
    }
    confirmation = {metric["id"]: metric for metric in draft["confirmation"]["metrics"]}
    assert '<div class="def-missing">缺失与边界：</div>' not in page
    for metric_id, tokens in required.items():
        note = snap["metrics"][metric_id]["missing"]
        assert note and note == confirmation[metric_id]["missing"]
        for token in tokens:
            assert token in note, (metric_id, token)
        assert f'缺失与边界：{html.escape(note)}' in page
        assert f'缺失处理：{note}' not in page  # the report is self-contained HTML, not a React view
    assert 'class="def-missing"' in page and page.count('class="def-missing"') == 4
    # Formula, unit and semantic version travel together with the boundary note.
    for metric_id in required:
        metric = snap["metrics"][metric_id]
        assert metric["formula"] and metric["unit"]
        assert snap["semantics_version"] == "bi-sem-1.0"
