"""Deterministic local metric/aggregation engine.

All numbers are computed here, on this machine, from the local dataset.  The
engine is generic over a canonical order-line semantic model: business column
names arrive only through the validated ``field_map``.  No generated code/SQL
is evaluated and no raw record ever leaves this module — the output contains
only aggregates, statuses, definitions and reconciliation traces.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

import pandas as pd

from .errors import BIError
from .registry import METRICS, NARRATIVE_VERSION, ROLES, STATUS_FAMILIES

CENT = Decimal("0.01")
ONE_DECIMAL = Decimal("0.1")
REASON_TEXT = {
    "incomplete_input": "部分输入缺失，暂不可比",
    "nonpositive_base": "对比期基数为零或为负，增长率无业务意义",
    # A zero-denominator explanation must name the period whose orders are
    # actually zero.  PeriodAgg.metric() defaults to the selected/current
    # period; comparison bases and growth results use the context helpers below.
    "zero_denominator": "本期零订单，客单价分母为零",
    "no_base": "对比期位于数据覆盖范围之外或无数据",
    "current_missing_data": "本期缺数据，无法计算变化",
    "month_absent": "该月份在数据中缺失",
    "out_of_coverage": "该月份在数据中未观测到（缺失月份或不在已观测范围内）",
    "not_computed": "未计算",
}
ZERO_DENOMINATOR_BASE_TEXT = "对比期零订单，客单价分母为零"
ZERO_DENOMINATOR_BOTH_TEXT = "本期与对比期均零订单，客单价分母为零"


def _reason_text(reason: str | None, *, zero_denominator_period: str = "current") -> str | None:
    """Explain a reason code in the period context that actually caused it."""
    if not reason:
        return None
    if reason == "zero_denominator":
        return {
            "current": REASON_TEXT["zero_denominator"],
            "base": ZERO_DENOMINATOR_BASE_TEXT,
            "both": ZERO_DENOMINATOR_BOTH_TEXT,
        }[zero_denominator_period]
    return REASON_TEXT.get(reason, reason)


def _id(value: Any) -> str | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    text = str(value).strip()
    if not text:
        return None
    if re.fullmatch(r"-?\d+\.0", text):
        return text[:-2]
    return text


def _dim(value: Any) -> str:
    if value is None:
        return "未分类"
    try:
        if pd.isna(value):
            return "未分类"
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return text or "未分类"


def _money(value: Any) -> Decimal | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, Decimal):
        return value.quantize(CENT, rounding=ROUND_HALF_UP)
    return Decimal(str(value)).quantize(CENT, rounding=ROUND_HALF_UP)


def _month(value: Any) -> tuple[str | None, str | None]:
    if value is None:
        return None, None
    stamp = pd.to_datetime(value, errors="coerce")
    if pd.isna(stamp):
        return None, None
    return stamp.strftime("%Y-%m"), stamp.strftime("%Y-%m-%d")


def month_add(month: str, delta: int) -> str:
    year, mon = (int(part) for part in month.split("-"))
    index = year * 12 + (mon - 1) + delta
    return f"{index // 12:04d}-{index % 12 + 1:02d}"


def months_between(start: str, end: str) -> list[str]:
    out: list[str] = []
    cursor = start
    while cursor <= end and len(out) < 600:
        out.append(cursor)
        cursor = month_add(cursor, 1)
    return out


def _status_family(value: Any) -> str:
    if value is None:
        return "effective"
    try:
        if pd.isna(value):
            return "effective"
    except (TypeError, ValueError):
        pass
    norm = str(value).strip().lower()
    if norm in STATUS_FAMILIES["cancelled"]:
        return "cancelled"
    return "effective"


@dataclass
class Row:
    order_id: str | None
    customer_id: str | None
    month: str | None
    date: str | None
    region: str
    channel: str
    family: str
    amount: Decimal | None
    refund: Decimal | None
    currency: str | None

    def compact(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id, "customer_id": self.customer_id, "month": self.month,
            "date": self.date, "region": self.region, "channel": self.channel,
            "family": self.family, "amount": self.amount, "refund": self.refund,
            "currency": self.currency,
        }


def prepare_rows(df: pd.DataFrame, field_map: dict[str, str | None]) -> list[Row]:
    """Convert local dataframe to canonical internal rows (never serialised)."""
    # Last-line defence: even if a caller bypasses spec/service validation,
    # restricted source columns can never be materialised into display
    # dimensions or filters.  Raises a safe 422 without echoing the column.
    from .field_policy import assert_field_map_allowed

    assert_field_map_allowed(df, field_map)
    rows: list[Row] = []
    cols = {role: field_map.get(role) for role in ROLES}
    for record in df.to_dict(orient="records"):
        raw_date = record.get(cols["order_date"]) if cols["order_date"] else None
        month, date = _month(raw_date)
        currency = record.get(cols["currency"]) if cols.get("currency") else None
        currency_text = None if currency is None or (isinstance(currency, float) and pd.isna(currency)) else str(currency).strip().upper()
        rows.append(
            Row(
                order_id=_id(record.get(cols["order_id"])),
                customer_id=_id(record.get(cols["customer_id"])),
                month=month,
                date=date,
                region=_dim(record.get(cols["region"])),
                channel=_dim(record.get(cols["channel"])),
                family=_status_family(record.get(cols["status"])),
                amount=_money(record.get(cols["amount"])),
                refund=_money(record.get(cols["refund"])),
                currency=currency_text,
            )
        )
    return rows


def domains_from_rows(rows: list[Row]) -> dict[str, list[str]]:
    months = sorted({row.month for row in rows if row.month})
    regions = sorted({row.region for row in rows})
    channels = sorted({row.channel for row in rows})
    return {"months": months, "regions": regions, "channels": channels}


def _format_metric(metric_id: str, value: Decimal | int | None) -> str | None:
    if value is None:
        return None
    kind = METRICS[metric_id]["kind"]
    if kind == "integer":
        return str(int(value))
    return f"{Decimal(value).quantize(CENT, rounding=ROUND_HALF_UP):.2f}"


def _json_value(metric_id: str, value: Decimal | int | None) -> float | int | None:
    if value is None:
        return None
    if METRICS[metric_id]["kind"] == "integer":
        return int(value)
    return float(Decimal(value).quantize(CENT, rounding=ROUND_HALF_UP))


@dataclass
class PeriodAgg:
    month: str
    status: str  # ok | partial | zero | missing_data
    reason: str | None
    valid_rows: int
    cancelled_rows: int
    missing_rows: dict[str, int]
    values: dict[str, Decimal | int | None]
    metric_status: dict[str, str]
    complete: dict[str, bool]
    reasons: dict[str, str | None]
    customers_count: int
    orders_count: int

    def metric(self, metric_id: str, *, base_period: bool = False) -> dict[str, Any]:
        meta = METRICS[metric_id]
        value = self.values.get(metric_id)
        status = self.metric_status.get(metric_id, self.status)
        reason = self.reasons.get(metric_id)
        return {
            "id": metric_id,
            "name": meta["name"],
            "unit": meta["unit"],
            "formula": meta["formula"],
            "missing": meta["missing"],
            "value": _format_metric(metric_id, value),
            "numeric": _json_value(metric_id, value),
            "status": status,
            "complete": bool(self.complete.get(metric_id, False)),
            "reason": reason,
            "reason_text": _reason_text(reason, zero_denominator_period="base" if base_period else "current"),
        }


def _aggregate(rows: list[Row], month: str, covered: set[str], *, regions: list[str], channels: list[str]) -> PeriodAgg:
    in_dims = [r for r in rows if (not regions or r.region in regions) and (not channels or r.channel in channels)]
    month_rows = [r for r in in_dims if r.month == month]
    cancelled = sum(1 for r in month_rows if r.family == "cancelled")
    valid = [r for r in month_rows if r.family == "effective"]
    missing = {
        "amount": sum(1 for r in valid if r.amount is None),
        "refund": sum(1 for r in valid if r.refund is None),
        "order_id": sum(1 for r in valid if r.order_id is None),
        "customer_id": sum(1 for r in valid if r.customer_id is None),
    }
    missing["incomplete_rows"] = sum(1 for r in valid if r.amount is None or r.refund is None)
    if month not in covered:
        # Only a month outside the continuous calendar span between the first
        # and last observed months is missing data (no_base).  Interior months
        # without any observed row are still inside the covered calendar: for
        # an explicit slice / comparison base they are an empty true-zero slice.
        # Trends only draw observed months, so no gap is ever zero-filled in a chart.
        reason = "out_of_coverage"
        missing_data = True
    elif not month_rows:
        # The month is inside the continuous calendar span but there are no
        # observed rows for the selected slice.  This is a genuine empty slice
        # (true zero for additive/count metrics, zero denominator for AOV).
        missing_data = False
        reason = None
    else:
        missing_data = False
        reason = None
    if missing_data:
        mstatus = {metric_id: "missing_data" for metric_id in METRICS}
        return PeriodAgg(
            month=month, status="missing_data", reason=reason, valid_rows=0, cancelled_rows=0,
            missing_rows=missing, values={metric_id: None for metric_id in METRICS},
            metric_status=mstatus, complete={metric_id: False for metric_id in METRICS},
            reasons={metric_id: reason for metric_id in METRICS}, customers_count=0, orders_count=0,
        )

    gross = sum((r.amount for r in valid if r.amount is not None), Decimal("0.00"))
    refund = sum((r.refund for r in valid if r.refund is not None), Decimal("0.00"))
    net = (gross - refund).quantize(CENT, rounding=ROUND_HALF_UP)
    order_ids = {r.order_id for r in valid if r.order_id is not None}
    customer_ids = {r.customer_id for r in valid if r.customer_id is not None}
    orders_count = len(order_ids)
    customers_count = len(customer_ids)
    aov = (net / orders_count).quantize(CENT, rounding=ROUND_HALF_UP) if orders_count > 0 else None

    values: dict[str, Decimal | int | None] = {
        "net_sales": net,
        "orders": orders_count,
        "avg_order_value": aov,
        "purchasing_customers": customers_count,
        "refund_amount": refund,
        "gross_sales": gross,
    }
    input_incomplete = bool(valid) and any(missing[key] > 0 for key in ("amount", "refund", "order_id", "customer_id"))
    measure_incomplete = any(missing[key] > 0 for key in ("amount", "refund"))
    metric_status: dict[str, str] = {}
    complete: dict[str, bool] = {}
    reasons: dict[str, str | None] = {}

    # Additive sales measures
    for metric_id in ("net_sales", "refund_amount", "gross_sales"):
        partial = (missing["amount"] > 0 or missing["refund"] > 0) if metric_id == "net_sales" else (
            missing["refund"] > 0 if metric_id == "refund_amount" else missing["amount"] > 0
        )
        metric_status[metric_id] = "partial" if partial else ("zero" if values[metric_id] == 0 else "ok")
        complete[metric_id] = not partial
        reasons[metric_id] = "incomplete_input" if partial else None

    # Count metrics: zero valid rows is a true zero; missing measure fields
    # still count rows/IDs but make the result incomplete.
    metric_status["orders"] = "zero" if orders_count == 0 else "ok"
    complete["orders"] = not (input_incomplete or missing["order_id"] > 0)
    reasons["orders"] = "incomplete_input" if not complete["orders"] and orders_count > 0 else None
    metric_status["purchasing_customers"] = "zero" if customers_count == 0 else "ok"
    complete["purchasing_customers"] = not (input_incomplete or missing["customer_id"] > 0)
    reasons["purchasing_customers"] = "incomplete_input" if not complete["purchasing_customers"] and customers_count > 0 else None

    if orders_count == 0:
        metric_status["avg_order_value"] = "not_comparable"
        complete["avg_order_value"] = not bool(valid)
        reasons["avg_order_value"] = "zero_denominator"
    elif measure_incomplete or missing["order_id"] > 0:
        metric_status["avg_order_value"] = "partial"
        complete["avg_order_value"] = False
        reasons["avg_order_value"] = "incomplete_input"
    else:
        metric_status["avg_order_value"] = "ok"
        complete["avg_order_value"] = True
        reasons["avg_order_value"] = None

    any_partial = any(metric_status[m] == "partial" for m in ("net_sales", "refund_amount", "gross_sales")) or any(
        not complete[m] and metric_status[m] in ("ok", "partial") for m in ("orders", "purchasing_customers", "avg_order_value")
    )
    overall = "partial" if any_partial else ("zero" if not valid else "ok")
    return PeriodAgg(
        month=month, status=overall, reason=None, valid_rows=len(valid), cancelled_rows=cancelled,
        missing_rows=missing, values=values, metric_status=metric_status, complete=complete,
        reasons=reasons, customers_count=customers_count, orders_count=orders_count,
    )


def _growth(current: PeriodAgg, base: PeriodAgg, metric_id: str, *, base_month: str, role: str) -> dict[str, Any]:
    cur = current.metric(metric_id)
    old = base.metric(metric_id, base_period=True)
    kind = METRICS[metric_id]["kind"]
    base_value = old["value"]
    out: dict[str, Any] = {
        "status": "not_comparable", "pct": None, "display": "不可比", "reason": None, "reason_text": None,
        "absolute_delta": None, "base_value": base_value, "base_numeric": old["numeric"], "base_status": old["status"],
        "base_month": base_month, "role": role, "complete": False,
    }
    # Absolute delta is still factual when both periods have a computable value.
    if cur["numeric"] is not None and old["numeric"] is not None and cur["status"] in ("ok", "zero", "partial") and old["status"] in ("ok", "zero", "partial"):
        delta = Decimal(str(cur["numeric"])) - Decimal(str(old["numeric"]))
        if kind == "integer":
            out["absolute_delta"] = f"{int(delta):+d}"
        else:
            out["absolute_delta"] = f"{delta.quantize(CENT, rounding=ROUND_HALF_UP):+.2f}"

    def cannot(reason: str) -> dict[str, Any]:
        out["reason"] = reason
        zero_denominator_period = "current"
        if reason == "zero_denominator":
            current_zero = cur["status"] == "not_comparable" and cur["reason"] == "zero_denominator"
            base_zero = old["status"] == "not_comparable" and old["reason"] == "zero_denominator"
            if current_zero and base_zero:
                zero_denominator_period = "both"
            elif base_zero:
                zero_denominator_period = "base"
        out["reason_text"] = _reason_text(reason, zero_denominator_period=zero_denominator_period)
        return out

    if cur["status"] == "missing_data" or cur["numeric"] is None and cur["reason"] != "zero_denominator":
        return cannot("current_missing_data")
    # Incomplete current input takes precedence over an absent/incomplete base:
    # the headline growth is "not comparable because inputs are incomplete".
    # D-03 applies to every metric, including AOV when the current period has
    # a partial row; this must be resolved before an absent base.
    if cur["status"] == "partial" or not cur["complete"]:
        return cannot("incomplete_input")
    # T18-F2: an outside-calendar/unobserved base has no usable baseline for
    # any metric, including AOV.  A complete current period with zero orders
    # is still not comparable with a base that does not exist; only a base
    # inside the covered calendar can be a real zero-denominator base.
    if old["status"] == "missing_data":
        return cannot("no_base")
    if cur["status"] == "not_comparable":
        return cannot(cur["reason"] or "zero_denominator")
    if old["status"] == "not_comparable" and old["reason"] == "zero_denominator":
        return cannot("zero_denominator")
    # partial data on either side suppresses growth, consistent with the frozen state machine.
    if old["status"] == "partial" or not old["complete"] or old["status"] == "not_comparable":
        return cannot("incomplete_input")
    base_num = Decimal(str(old["numeric"]))
    cur_num = Decimal(str(cur["numeric"]))
    if base_num <= 0:
        return cannot("nonpositive_base")
    pct = ((cur_num - base_num) / base_num * Decimal("100")).quantize(ONE_DECIMAL, rounding=ROUND_HALF_UP)
    out.update({"status": "ok", "pct": float(pct), "display": f"{pct:+.1f}%", "reason": None, "reason_text": None, "complete": True})
    return out


def _period_summary(agg: PeriodAgg, metric_ids: list[str], *, base_period: bool = False) -> dict[str, Any]:
    return {
        "month": agg.month,
        "status": agg.status,
        "reason": agg.reason,
        "valid_line_count": agg.valid_rows,
        "cancelled_line_count": agg.cancelled_rows,
        "missing_rows": agg.missing_rows,
        "metrics": {metric_id: agg.metric(metric_id, base_period=base_period) for metric_id in metric_ids},
    }


def _filtered(rows: list[Row], regions: list[str], channels: list[str]) -> list[Row]:
    return [r for r in rows if (not regions or r.region in regions) and (not channels or r.channel in channels)]


def _trend(spec_chart: dict[str, Any], rows: list[Row], observed: set[str], coverage: list[str], month: str, regions: list[str], channels: list[str]) -> dict[str, Any]:
    metric_id = spec_chart["metric"]
    if spec_chart.get("window", "coverage") == "last12":
        start = month_add(month, -11)
        end = month
    else:
        start, end = coverage[0], coverage[-1]
        # D-04: plot only months that actually exist in the dataset.  Interior
        # calendar gaps are omitted entirely: no null placeholder, no zero fill.
    months = [item for item in sorted(observed) if start <= item <= end]
    covered = set(coverage)
    points: list[dict[str, Any]] = []
    for item in months:
        agg = _aggregate(rows, item, covered, regions=regions, channels=channels)
        m = agg.metric(metric_id)
        points.append({
            "month": item, "value": m["numeric"], "display": m["value"] if m["numeric"] is not None else ("不可比" if m["status"] == "not_comparable" else "缺数据"),
            "status": m["status"], "complete": m["complete"], "reason": m["reason"], "reason_text": m["reason_text"],
        })
    return {
        "id": spec_chart["id"], "type": "trend", "title": spec_chart.get("title") or f"{METRICS[metric_id]['name']}月度趋势",
        "metric": metric_id, "metric_name": METRICS[metric_id]["name"], "unit": METRICS[metric_id]["unit"],
        "window": spec_chart.get("window", "coverage"), "start": start, "end": end, "points": points,
    }


def _contributions(spec_chart: dict[str, Any], rows: list[Row], covered: set[str], month: str, regions: list[str], channels: list[str]) -> dict[str, Any]:
    metric_id = spec_chart["metric"]
    dims = ["region", "channel"] if spec_chart.get("dimension", "both") == "both" else [spec_chart.get("dimension", "region")]
    dim_labels = {"region": "区域", "channel": "渠道"}
    out: dict[str, Any] = {"id": spec_chart["id"], "type": "contribution", "title": spec_chart.get("title") or "贡献排行", "metric": metric_id, "metric_name": METRICS[metric_id]["name"], "unit": METRICS[metric_id]["unit"], "month": month, "dimensions": {}}
    dims_rows = _filtered(rows, regions, channels)
    for dimension in dims:
        keys = sorted({getattr(r, dimension) for r in dims_rows if r.family == "effective" and r.month == month})
        entries: list[dict[str, Any]] = []
        for key in keys:
            subset = [r for r in dims_rows if getattr(r, dimension) == key]
            agg = _aggregate(subset, month, covered, regions=[], channels=[])
            m = agg.metric(metric_id)
            entries.append({
                "key": key, "label": key, "value": m["numeric"], "display": m["value"] if m["value"] is not None else ("不可比" if m["status"] == "not_comparable" else "缺数据"),
                "status": m["status"], "complete": m["complete"], "reason": m["reason"], "reason_text": m["reason_text"],
                "share_pct": None, "share_display": "不适用",
            })
        total_agg = _aggregate(dims_rows, month, covered, regions=[], channels=[])
        total_metric = total_agg.metric(metric_id)
        share_status = "ok"
        if not METRICS[metric_id]["additive"]:
            share_status = "not_applicable"
        elif total_metric["status"] == "missing_data":
            share_status = "missing_data"
        elif total_metric["numeric"] is None or total_metric["numeric"] <= 0:
            share_status = "not_applicable"
        if share_status == "ok":
            total_num = Decimal(str(total_metric["numeric"]))
            for entry in entries:
                if entry["value"] is not None:
                    share = (Decimal(str(entry["value"])) / total_num * Decimal("100")).quantize(ONE_DECIMAL, rounding=ROUND_HALF_UP)
                    entry["share_pct"] = float(share)
                    entry["share_display"] = f"{share:.1f}%"
        entries.sort(key=lambda e: (e["value"] is None, -(e["value"] or 0), e["key"]))
        out["dimensions"][dimension] = {
            "dimension": dimension, "label": dim_labels[dimension], "entries": entries,
            "total_value": total_metric["numeric"], "total_display": total_metric["value"] if total_metric["value"] is not None else "不可比",
            "total_status": total_metric["status"], "total_complete": total_metric["complete"], "share_status": share_status,
            "share_note": None if share_status == "ok" else ("非可加指标不计算占比" if share_status == "not_applicable" and not METRICS[metric_id]["additive"] else "合计非正或不可用，占比不适用"),
        }
    return out


def _key_changes(spec_chart: dict[str, Any], rows: list[Row], covered: set[str], month: str, regions: list[str], channels: list[str], months: list[str]) -> dict[str, Any]:
    metric_id = spec_chart.get("metric", "net_sales")
    prev_month = month_add(month, -1)
    dims_rows = _filtered(rows, regions, channels)
    keys: set[tuple[str, str]] = set()
    for r in dims_rows:
        if r.family == "effective" and r.month in (month, prev_month):
            keys.add((r.region, r.channel))
    items: list[dict[str, Any]] = []
    for region, channel in sorted(keys):
        subset = [r for r in dims_rows if r.region == region and r.channel == channel]
        cur = _aggregate(subset, month, covered, regions=[], channels=[])
        # Only a comparison month outside the continuous calendar span makes
        # _aggregate return missing_data and _growth report no_base.  Observed
        # months and unobserved interior months whose selected slice is empty
        # are genuine zeros and remain valid bases (nonpositive_base when zero).
        prev = _aggregate(subset, prev_month, covered, regions=[], channels=[])
        growth = _growth(cur, prev, metric_id, base_month=prev_month, role="mom")
        cur_m = cur.metric(metric_id)
        prev_m = prev.metric(metric_id, base_period=True)
        delta_num = None
        if cur_m["numeric"] is not None and prev_m["numeric"] is not None:
            delta_num = float(Decimal(str(cur_m["numeric"])) - Decimal(str(prev_m["numeric"])))
        items.append({
            "key": f"{region} / {channel}", "region": region, "channel": channel,
            "current_value": cur_m["numeric"], "current_display": cur_m["value"] if cur_m["value"] is not None else "缺数据",
            "current_status": cur_m["status"], "current_complete": cur_m["complete"],
            "previous_value": prev_m["numeric"], "previous_display": prev_m["value"] if prev_m["value"] is not None else ("缺数据" if prev_m["status"] == "missing_data" else "不可比"),
            "previous_status": prev_m["status"], "previous_complete": prev_m["complete"],
            "delta_numeric": delta_num, "delta_display": growth["absolute_delta"] or "—",
            "mom_status": growth["status"], "mom_display": growth["display"], "mom_pct": growth["pct"],
            "mom_reason": growth["reason"], "mom_reason_text": growth["reason_text"],
            "filters": {"month": month, "regions": [region], "channels": [channel]},
        })
    items.sort(key=lambda i: (i["delta_numeric"] is None, -abs(i["delta_numeric"] or 0), i["key"]))
    top = items[:8]
    return {
        "id": spec_chart["id"], "type": "changes", "title": spec_chart.get("title") or "重点变化明细",
        "metric": metric_id, "metric_name": METRICS[metric_id]["name"], "unit": METRICS[metric_id]["unit"],
        "month": month, "previous_month": prev_month, "rows": top, "total_candidates": len(items),
        "note": "按区域×渠道明细汇总，以变化额绝对值排序；仅为事实性描述，不推断原因。",
    }


def _insights(snapshot: dict[str, Any], spec: dict[str, Any]) -> list[str]:
    month = snapshot["scope"]["month"]
    metrics = snapshot["metrics"]
    mom = snapshot["comparisons"]["mom"]
    yoy = snapshot["comparisons"]["yoy"]
    bullets: list[str] = []
    for metric_id in spec["metrics"]:
        m = metrics[metric_id]
        label = f"{m['name']}（{m['unit']}）"
        if m["status"] == "missing_data":
            bullets.append(f"{label}：本月缺数据，不计算变化。")
            continue
        if m["status"] == "not_comparable":
            bullets.append(f"{label}：本月不可比，原因：{m['reason_text'] or m['reason']}。")
            continue
        text = f"{label}本月为 {m['value']} {m['unit']}"
        if m["status"] == "zero":
            text += "（真实零）"
        if m["status"] == "partial" or not m["complete"]:
            text += "，为部分数据"
        parts: list[str] = []
        for role, label_cn in (("mom", "环比"), ("yoy", "同比")):
            g = snapshot["comparisons"][role]["metrics"][metric_id]
            if g["status"] == "ok":
                parts.append(f"{label_cn} {g['display']}（对比 {g['base_month']}，基期值 {g['base_value']}）")
            else:
                parts.append(f"{label_cn}不可比（{g['reason_text'] or g['reason']}）")
        bullets.append(text + "；" + "；".join(parts) + "。")
        if m["status"] == "not_comparable":
            continue
    # Descriptive contribution observation, no causal language.
    for chart in spec["charts"]:
        if chart["type"] == "contribution":
            data = snapshot["contributions"][chart["id"]]
            for dimension, block in data["dimensions"].items():
                if block["entries"] and block["share_status"] == "ok":
                    top = block["entries"][0]
                    bullets.append(f"描述性汇总：本月{block['label']}中{data['metric_name']}最高的是“{top['label']}”，为 {top['display']} {data['unit']}，占该维度合计 {top['share_display']}；这不表示因果关系。")
                    break
            break
    for chart in spec["charts"]:
        if chart["type"] == "changes":
            data = snapshot["changes"][chart["id"]]
            if data["rows"]:
                top = data["rows"][0]
                if top["delta_numeric"] is not None:
                    change_word = "增加" if top["delta_numeric"] > 0 else ("减少" if top["delta_numeric"] < 0 else "持平")
                    growth_text = f"，环比 {top['mom_display']}" if top["mom_status"] == "ok" else f"，环比不可比（{top['mom_reason_text']}）"
                    bullets.append(f"重点变化：{top['key']} 的{data['metric_name']}较上月{change_word} {top['delta_display'].lstrip('+-')}，本月 {top['current_display']}，上月 {top['previous_display']}{growth_text}。仅描述历史变化，不推断原因。")
            break
    return bullets


def compute_result(spec: dict[str, Any], rows: list[Row]) -> dict[str, Any]:
    """Run the full deterministic local computation for a validated spec."""
    domains = domains_from_rows(rows)
    observed = set(domains["months"])
    # D-04: the covered calendar is the continuous natural-month span between
    # the first and last observation.  Interior months with no observed rows
    # are empty true-zero slices for explicit selections / comparison bases;
    # only months outside this span are missing data.  Trends and coverage
    # metadata keep reporting actually observed months separately.
    coverage = sorted(domains["months"])
    calendar_span = months_between(coverage[0], coverage[-1]) if observed else []
    missing_months = [item for item in calendar_span if item not in observed]
    covered = set(calendar_span)
    if not coverage:
        raise BIError("no_data", "数据集没有可解析的订单日期，无法计算月度指标", status=422)
    month = spec["filters"]["month"] or coverage[-1]
    regions = spec["filters"]["regions"]
    channels = spec["filters"]["channels"]
    currencies = sorted({r.currency for r in rows if r.currency})
    if len(currencies) > 1:
        raise BIError("multi_currency", "数据包含多币种，不能直接相加；请先按单一币种拆分数据集", status=422)
    currency = currencies[0] if currencies else (spec.get("currency_assumption") or "CNY")
    local_filters = {"regions": regions, "channels": channels}

    current = _aggregate(rows, month, covered, **local_filters)
    prev_month = month_add(month, -1)
    yoy_month = month_add(month, -12)
    previous = _aggregate(rows, prev_month, covered, **local_filters)
    prior_year = _aggregate(rows, yoy_month, covered, **local_filters)
    metric_ids = list(METRICS)

    current_metrics = {m: current.metric(m) for m in metric_ids}
    comparisons: dict[str, Any] = {}
    for role, base, base_month in (("mom", previous, prev_month), ("yoy", prior_year, yoy_month)):
        comparisons[role] = {
            "role": role,
            "month": base_month,
            "status": base.status,
            "reason": base.reason,
            "reason_text": REASON_TEXT.get(base.reason or "", None),
            "valid_line_count": base.valid_rows,
            "cancelled_line_count": base.cancelled_rows,
            "metrics": {m: _growth(current, base, m, base_month=base_month, role=role) for m in metric_ids},
        }

    snapshot: dict[str, Any] = {
        "title": spec["name"],
        "report_title": spec["report"]["title"],
        "grain": spec["grain"],
        "grain_label": "订单明细行",
        "semantics_version": spec["semantics_version"],
        "narrative_version": NARRATIVE_VERSION,
        "narrative_mode": "local_template",
        "currency": currency,
        "scope": {
            "month": month,
            "regions": regions,
            "channels": channels,
            "data_coverage": {
                "start": coverage[0], "end": coverage[-1], "months": len(coverage),
                "observed_months": len(coverage), "calendar_span_months": len(calendar_span),
                "missing_months": missing_months,
            },
            "filter_description": {
                "regions": "全部区域" if not regions else "、".join(regions),
                "channels": "全部渠道" if not channels else "、".join(channels),
                "month": month,
                "comparison_rule": "环比取上一个自然月、同比取上年同月；对比期沿用相同的区域/渠道筛选，不被月份筛选裁剪。",
            },
        },
        "metrics": current_metrics,
        "kpis": list(spec["metrics"]),
        "comparisons": comparisons,
        "cards": {
            "current": _period_summary(current, metric_ids),
            "previous": _period_summary(previous, metric_ids, base_period=True),
            "prior_year": _period_summary(prior_year, metric_ids, base_period=True),
        },
        "trends": {},
        "contributions": {},
        "changes": {},
        "chart_defs": spec["charts"],
        "layout": spec["layout"],
        "scope_valid_line_count": current.valid_rows,
        "scope_cancelled_line_count": current.cancelled_rows,
        "insights": [],
        "limitations": [],
        "trace": [],
    }
    for chart in spec["charts"]:
        if chart["type"] == "trend":
            snapshot["trends"][chart["id"]] = _trend(chart, rows, observed, calendar_span, month, regions, channels)
        elif chart["type"] == "contribution":
            snapshot["contributions"][chart["id"]] = _contributions(chart, rows, covered, month, regions, channels)
        elif chart["type"] == "changes":
            snapshot["changes"][chart["id"]] = _key_changes(chart, rows, covered, month, regions, channels, coverage)

    snapshot["insights"] = _insights(snapshot, spec)
    limitations = [
        "本报告由本地确定性引擎基于当前合成经营数据计算；不使用外部模型生成叙述，不联网、不外发。",
        "数据未提供成本、目标、转化分母，因此不计算毛利率、达成率、转化率，也不生成无依据的综合评分。",
        "已取消订单整行剔除；退款随原订单日期归期；全额退款订单仍计入订单量与购买客户数，会稀释客单价。",
        "金额或退款额为空的行不计入对应求和并标记为部分数据；部分数据期间不计算增长率。",
        "同比/环比仅在基期为正且两侧输入完整时给出百分比；对比期在日历覆盖范围之外或基期为非正时明确不可比。",
        "覆盖区间为数据首末观测月之间的连续自然月：窗内未观测月份按空切片真实零处理、可作为基期；窗外月份才是缺数据。趋势只绘制实际存在记录的月份，缺失月份不补零、不占位；有效记录汇总为零的月份也是真实零。",
        "结果仅描述历史汇总与变化，不构成因果判断或未来预测；导出文件一经保存无法远程撤回。",
    ]
    incomplete_rows = current.missing_rows["incomplete_rows"]
    if incomplete_rows:
        limitations.append(f"本期有 {incomplete_rows} 条有效明细行缺少金额或退款额，相关求和与客单价为部分数据。")
    if missing_months:
        limitations.append("数据日历跨度内未观测到的月份：" + "、".join(missing_months) + f"（共 {len(missing_months)} 个），按空切片真实零处理并可作基期；趋势不补零、不占位。")
    snapshot["limitations"] = limitations
    snapshot["trace"] = _build_trace(snapshot, spec)
    return snapshot


def _build_trace(snapshot: dict[str, Any], spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Trace every displayed number back to metric, scope, filter and formula."""
    month = snapshot["scope"]["month"]
    base_filters = {"month": month, "regions": snapshot["scope"]["regions"], "channels": snapshot["scope"]["channels"]}
    rows: list[dict[str, Any]] = []

    def add(*, metric_id: str, role: str, label: str, period_month: str, value: Any, numeric: Any, unit: str, status: str, complete: bool, reason: str | None, filters: dict[str, Any], component: str, formula: str, share_pct: float | None = None, share_display: str | None = None, reason_text: str | None = None) -> None:
        # A unit is appended only to a real numeric value.  Percent growth
        # already carries its percent sign in ``value``; words such as 缺数据 /
        # 不可比 are complete displays on their own.  This prevents strings like
        # "+0.0%%" or "不可比元" in the report and every other consumer.
        display_unit = unit if numeric is not None and unit not in ("", "—", "%") else ""
        rows.append({
            "trace_id": f"T{len(rows) + 1:03d}", "component": component, "metric_id": metric_id, "metric_name": METRICS[metric_id]["name"],
            "role": role, "label": label, "period_month": period_month, "value": value, "numeric": numeric, "unit": display_unit,
            "share_pct": share_pct, "share_display": share_display if share_pct is not None else None,
            # Growth/base rows pass the period-specific explanation computed
            # by _growth; other rows use the selected-period default.
            "status": status, "complete": bool(complete), "reason": reason,
            "reason_text": (reason_text if reason_text is not None else _reason_text(reason)) if reason is not None else None,
            "filters": {"month": filters["month"], "regions": list(filters["regions"]), "channels": list(filters["channels"])},
            "scope_key": f"{filters['month']}|{','.join(filters['regions']) or '*'}|{','.join(filters['channels']) or '*'}",
            "formula": formula, "grain": "order_line",
        })

    # 1) KPI current + base values + growth rates
    for metric_id in spec["metrics"]:
        meta = METRICS[metric_id]
        m = snapshot["metrics"][metric_id]
        add(metric_id=metric_id, role="current", label=f"本月 {meta['name']}", period_month=month, value=m["value"] if m["value"] is not None else ("不可比" if m["status"] == "not_comparable" else "缺数据"), numeric=m["numeric"], unit=meta["unit"], status=m["status"], complete=m["complete"], reason=m["reason"], filters=base_filters, component="kpi", formula=meta["formula"])
    for role, role_label in (("mom", "环比"), ("yoy", "同比")):
        block = snapshot["comparisons"][role]
        for metric_id in spec["metrics"]:
            meta = METRICS[metric_id]
            g = block["metrics"][metric_id]
            base = block["metrics"][metric_id]
            base_reason = g["reason"] if base["base_value"] is None else None
            add(metric_id=metric_id, role=f"{role}_base", label=f"{role_label}基期 {meta['name']}（{g['base_month']}）", period_month=g["base_month"], value=base["base_value"] if base["base_value"] is not None else ("缺数据" if base["base_status"] == "missing_data" else "不可比"), numeric=base["base_numeric"], unit=meta["unit"], status=base["base_status"], complete=base["base_status"] in ("ok", "zero") and base["base_value"] is not None and not (g["status"] == "not_comparable" and g["reason"] == "incomplete_input"), reason=base_reason, reason_text=(g["reason_text"] if base_reason is not None else None), filters=base_filters, component=f"kpi_{role}_base", formula=meta["formula"])
            add(metric_id=metric_id, role=role, label=f"{meta['name']}{role_label}", period_month=month, value=g["display"], numeric=g["pct"], unit="%" if g["status"] == "ok" else "—", status=g["status"], complete=g["complete"], reason=g["reason"], reason_text=g["reason_text"], filters=base_filters, component=f"kpi_{role}", formula=f"({meta['name']}本期 − 同维度{role_label}基期) ÷ {role_label}基期 × 100%；基期为 {g['base_month']}")

    # 2) Trend points actually drawn
    for chart_id, trend in snapshot["trends"].items():
        for point in trend["points"]:
            add(metric_id=trend["metric"], role="trend_point", label=f"趋势 {trend['metric_name']} {point['month']}", period_month=point["month"], value=point["display"], numeric=point["value"], unit=trend["unit"], status=point["status"], complete=point["complete"], reason=point["reason"], filters={"month": point["month"], "regions": snapshot["scope"]["regions"], "channels": snapshot["scope"]["channels"]}, component=f"trend:{chart_id}", formula=METRICS[trend["metric"]]["formula"])

    # 3) Contribution entries and totals
    for chart_id, data in snapshot["contributions"].items():
        metric_id = data["metric"]
        meta = METRICS[metric_id]
        for dimension, block in data["dimensions"].items():
            for entry in block["entries"]:
                filters = {"month": month, "regions": [entry["key"]] if dimension == "region" else snapshot["scope"]["regions"], "channels": [entry["key"]] if dimension == "channel" else snapshot["scope"]["channels"]}
                add(metric_id=metric_id, role="contribution_entry", label=f"{block['label']}贡献 {entry['label']}", period_month=month, value=entry["display"], numeric=entry["value"], unit=meta["unit"], status=entry["status"], complete=entry["complete"], reason=entry["reason"], filters=filters, component=f"contribution:{chart_id}:{dimension}", formula=f"{meta['formula']}；占比 = 该成员值 ÷ {block['label']}合计 × 100%（仅可加指标且合计为正）", share_pct=entry.get("share_pct"), share_display=entry.get("share_display"))
            add(metric_id=metric_id, role="contribution_total", label=f"{block['label']}贡献合计", period_month=month, value=block["total_display"], numeric=block["total_value"], unit=meta["unit"], status=block["total_status"], complete=block["total_complete"], reason=None, filters=base_filters, component=f"contribution_total:{chart_id}:{dimension}", formula=meta["formula"])

    # 4) Key changes rows
    for chart_id, data in snapshot["changes"].items():
        metric_id = data["metric"]
        meta = METRICS[metric_id]
        for idx, item in enumerate(data["rows"]):
            filters = {"month": month, "regions": [item["region"]], "channels": [item["channel"]]}
            prev_filters = {"month": data["previous_month"], "regions": [item["region"]], "channels": [item["channel"]]}
            add(metric_id=metric_id, role="change_current", label=f"变化表 {item['key']} 本月", period_month=month, value=item["current_display"], numeric=item["current_value"], unit=meta["unit"], status=item["current_status"], complete=item["current_complete"], reason=None, filters=filters, component=f"changes:{chart_id}:{idx}", formula=f"{meta['formula']}（区域×渠道切片）")
            add(metric_id=metric_id, role="change_previous", label=f"变化表 {item['key']} 上月", period_month=data["previous_month"], value=item["previous_display"], numeric=item["previous_value"], unit=meta["unit"], status=item["previous_status"], complete=item["previous_complete"], reason=None, filters=prev_filters, component=f"changes:{chart_id}:{idx}", formula=f"{meta['formula']}（区域×渠道切片）")
            add(metric_id=metric_id, role="change_delta", label=f"变化表 {item['key']} 变化额", period_month=data["previous_month"], value=item["delta_display"], numeric=item["delta_numeric"], unit=meta["unit"], status="ok" if item["delta_numeric"] is not None else "not_comparable", complete=item["delta_numeric"] is not None, reason=None if item["delta_numeric"] is not None else "incomplete_input", filters=filters, component=f"changes:{chart_id}:{idx}", formula=f"本月 − 上月（{data['previous_month']}）")
            add(metric_id=metric_id, role="change_mom", label=f"变化表 {item['key']} 环比", period_month=month, value=item["mom_display"], numeric=item["mom_pct"], unit="%" if item["mom_status"] == "ok" else "—", status=item["mom_status"], complete=item["mom_status"] == "ok", reason=item["mom_reason"], reason_text=item["mom_reason_text"], filters=filters, component=f"changes:{chart_id}:{idx}", formula=f"(本月 − 上月) ÷ 上月 × 100%；基期为 {data['previous_month']}")
    return rows
