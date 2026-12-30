"""R11 round-4 (t19) regressions for period-aware zero-denominator reasons.

T18-F2: a comparison period outside the covered calendar has no baseline; an
unavailable YoY AOV baseline must not be reported as a zero denominator.
T18-F3: a zero AOV denominator belongs to the period that has no orders, so
the local text must not blame the comparison period when it actually has
orders (or when both periods are zero).

Fixtures below are synthetic rows constructed locally.  Expected codes,
counts, percentages and messages are independent literals, not imported from
the product implementation.
"""
from __future__ import annotations

import json

from dataagent.bi.engine import REASON_TEXT
from dataagent.bi.service import BIService
from dataagent.bi.synthetic import COLUMNS, write_csv
from dataagent.store import DatasetStore


CURRENT_ZERO = "本期零订单，客单价分母为零"
BASE_ZERO = "对比期零订单，客单价分母为零"
BOTH_ZERO = "本期与对比期均零订单，客单价分母为零"
OLD_WRONG = "对比期无有效订单，客单价分母为零"


def _row(order, date, customer, region, channel, amount, refund=0.0, status="已完成"):
    return {
        "订单号": order, "订单日期": date, "客户ID": customer, "区域": region,
        "渠道": channel, "商品": "合成测试商品", "数量": 1, "金额": amount,
        "退款额": refund, "订单状态": status,
    }


def _dashboard(tmp_path, rows, label, month="2026-06", regions=None, channels=None):
    store = DatasetStore(tmp_path / f"{label}-datasets")
    csv_path = tmp_path / f"{label}.csv"
    write_csv(csv_path, rows, COLUMNS)
    meta = store.ingest(csv_path, label)
    svc = BIService(store, root=tmp_path / f"{label}-bi", clock=lambda: "2026-07-01T00:00:00Z")
    spec = svc.draft(meta.id, f"{label} 口径回归")["draft_spec"]
    spec["name"] = f"{label} 口径回归"
    spec["filters"] = {"month": month, "regions": regions or [], "channels": channels or []}
    created = svc.create_dashboard(spec)
    return svc, created["snapshot"]


def test_t19_s9_outside_base_is_no_base_before_current_zero_denominator(tmp_path):
    # Three observed months inside a 13-month calendar.  Select an interior
    # empty month (true zero) while last year's month is before the first
    # observation, so the YoY baseline is absent rather than a zero value.
    rows = [
        _row("T19-JUN", "2025-06-10", "C-1", "华东", "渠道A", 100.0),
        _row("T19-MAY", "2026-05-10", "C-2", "华东", "渠道A", 160.0),
        _row("T19-CUR", "2026-06-10", "C-3", "华东", "渠道A", 200.0),
        _row("T19-OTHER-REGION", "2026-06-11", "C-9", "华北", "渠道A", 999.0),
    ]
    svc, snap = _dashboard(tmp_path, rows, "S9", month="2025-07", regions=["华东"], channels=["渠道A"])
    cur = snap["metrics"]
    assert [(cur[m]["value"], cur[m]["status"], cur[m]["reason"]) for m in ("net_sales", "orders", "purchasing_customers")] == [
        ("0.00", "zero", None), ("0", "zero", None), ("0", "zero", None),
    ]
    assert cur["avg_order_value"]["value"] is None
    assert (cur["avg_order_value"]["status"], cur["avg_order_value"]["reason"]) == ("not_comparable", "zero_denominator")
    assert cur["avg_order_value"]["reason_text"] == CURRENT_ZERO
    assert cur["avg_order_value"]["complete"] is True

    # Previous month 2025-06 has one order of 100: current zero is the cause
    # for MoM AOV.  Additive and count metrics have a real -100% change.
    mom = snap["comparisons"]["mom"]
    assert mom["month"] == "2025-06"
    for metric_id in ("net_sales", "orders", "purchasing_customers"):
        assert (mom["metrics"][metric_id]["status"], mom["metrics"][metric_id]["display"]) == ("ok", "-100.0%")
    assert (mom["metrics"]["avg_order_value"]["status"], mom["metrics"]["avg_order_value"]["reason"]) == ("not_comparable", "zero_denominator")
    assert mom["metrics"]["avg_order_value"]["reason_text"] == CURRENT_ZERO
    assert mom["metrics"]["avg_order_value"]["base_value"] == "100.00"

    # T18-F2: outside covered calendar => no_base for every metric.  This
    # check intentionally probes AOV first because it also has zero orders.
    yoy = snap["comparisons"]["yoy"]
    assert yoy["month"] == "2024-07" and yoy["status"] == "missing_data"
    for metric_id in ("net_sales", "orders", "avg_order_value", "purchasing_customers"):
        growth = yoy["metrics"][metric_id]
        assert (growth["status"], growth["reason"], growth["pct"], growth["display"]) == ("not_comparable", "no_base", None, "不可比")
        assert growth["base_status"] == "missing_data" and growth["base_value"] is None
        assert growth["reason_text"] == REASON_TEXT["no_base"] == "对比期位于数据覆盖范围之外或无数据"

    # Backend snapshot (card, insight, trace) and exported report must all
    # carry the period-correct text, and the old wrong sentence must be gone.
    dumped = json.dumps(snap, ensure_ascii=False)
    assert OLD_WRONG not in dumped
    assert CURRENT_ZERO in dumped
    assert any(CURRENT_ZERO in line and "客单价" in line for line in snap["insights"])
    trace_yoy_aov = next(t for t in snap["trace"] if t["role"] == "yoy" and t["metric_id"] == "avg_order_value")
    assert (trace_yoy_aov["status"], trace_yoy_aov["reason"], trace_yoy_aov["value"]) == ("not_comparable", "no_base", "不可比")
    assert trace_yoy_aov["reason_text"] == REASON_TEXT["no_base"]
    trace_mom_aov = next(t for t in snap["trace"] if t["role"] == "mom" and t["metric_id"] == "avg_order_value")
    assert trace_mom_aov["reason_text"] == CURRENT_ZERO
    page = svc.report(snap["snapshot_id"], confirmed=True)["html"]
    assert CURRENT_ZERO in page and OLD_WRONG not in page
    assert "基期 2025-06：100.00" in page


def test_t19_positive_current_with_actual_zero_base_blames_comparison_period(tmp_path):
    # 2025-07 is an interior unobserved true-zero slice and is the MoM base.
    # Current 2025-08 has positive sales and one order, so the comparison
    # period (not the current period) owns the zero AOV denominator.
    rows = [
        _row("T19-MAY", "2025-05-10", "C-1", "华东", "渠道A", 100.0),
        _row("T19-AUG", "2025-08-10", "C-2", "华东", "渠道A", 220.0),
    ]
    svc, snap = _dashboard(tmp_path, rows, "BASE", month="2025-08", regions=["华东"], channels=["渠道A"])
    assert (snap["metrics"]["net_sales"]["value"], snap["metrics"]["avg_order_value"]["value"]) == ("220.00", "220.00")
    assert snap["metrics"]["avg_order_value"]["status"] == "ok"
    growth = snap["comparisons"]["mom"]["metrics"]["avg_order_value"]
    assert growth["base_month"] == "2025-07"
    assert (growth["base_value"], growth["base_status"]) == (None, "not_comparable")
    assert (growth["status"], growth["reason"], growth["reason_text"]) == ("not_comparable", "zero_denominator", BASE_ZERO)

    # Base trace rows and the report's comparison cards/insights must also
    # attribute zero orders to the comparison period, not to the current one.
    dumped = json.dumps(snap, ensure_ascii=False)
    assert BASE_ZERO in dumped and OLD_WRONG not in dumped
    base_row = next(t for t in snap["trace"] if t["role"] == "mom_base" and t["metric_id"] == "avg_order_value")
    assert (base_row["status"], base_row["reason"], base_row["reason_text"]) == ("not_comparable", "zero_denominator", BASE_ZERO)
    assert any(BASE_ZERO in line and "客单价" in line for line in snap["insights"])
    page = svc.report(snap["snapshot_id"], confirmed=True)["html"]
    assert BASE_ZERO in page and OLD_WRONG not in page


def test_t19_both_periods_zero_is_explicit_and_not_attributed_to_one_side(tmp_path):
    # Coverage 2025-05..2026-06.  Selected 2025-07 and its previous month
    # 2025-06 are both interior empty true-zero slices.
    rows = [
        _row("T19-START", "2025-05-10", "C-1", "华东", "渠道A", 100.0),
        _row("T19-END", "2026-06-10", "C-2", "华东", "渠道A", 200.0),
    ]
    svc, snap = _dashboard(tmp_path, rows, "BOTH", month="2025-07", regions=["华东"], channels=["渠道A"])
    current = snap["metrics"]["avg_order_value"]
    assert (current["status"], current["reason"], current["reason_text"]) == ("not_comparable", "zero_denominator", CURRENT_ZERO)
    growth = snap["comparisons"]["mom"]["metrics"]["avg_order_value"]
    assert (growth["status"], growth["reason"], growth["reason_text"]) == ("not_comparable", "zero_denominator", BOTH_ZERO)
    # YoY base 2024-07 is outside the covered calendar: absence wins over
    # both zero denominators.
    yoy = snap["comparisons"]["yoy"]["metrics"]["avg_order_value"]
    assert (yoy["status"], yoy["reason"], yoy["reason_text"]) == ("not_comparable", "no_base", REASON_TEXT["no_base"])
    dumped = json.dumps(snap, ensure_ascii=False)
    assert BOTH_ZERO in dumped and OLD_WRONG not in dumped
    page = svc.report(snap["snapshot_id"], confirmed=True)["html"]
    assert BOTH_ZERO in page and CURRENT_ZERO in page and OLD_WRONG not in page
