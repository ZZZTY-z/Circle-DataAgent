"""Server-side deterministic A4 report renderer.

The PDF pipeline prints a frozen snapshot rendered as standalone, script-free
HTML with inline SVG charts. No model-generated HTML, no external resources,
no chat sidebar and no raw records are included. Every displayed number comes
from the frozen snapshot and has a trace row (metric + scope + status).
"""
from __future__ import annotations

import html
import re
from typing import Any

REPORT_TEMPLATE_VERSION = "a4-report-1"

STATUS_LABELS = {
    "ok": "正常",
    "zero": "真实零",
    "partial": "部分数据",
    "missing_data": "缺数据",
    "not_comparable": "不可比",
}

SECTION_LABELS = {
    "period": "报告期间",
    "scope": "筛选范围",
    "kpis": "核心指标",
    "changes": "主要变化",
    "charts": "图表",
    "insights": "结论与限制",
    "definitions": "口径注释",
    "trace": "数字追溯表",
}
SECTION_ORDER = ["period", "scope", "kpis", "changes", "charts", "insights", "definitions", "trace"]


def _e(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def report_filename(snapshot: dict[str, Any]) -> str:
    title = str(snapshot.get("report_title") or snapshot.get("title") or "经营分析报告")
    safe = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", title).strip(" ._")[:60] or "经营分析报告"
    month = str((snapshot.get("scope") or {}).get("month") or "period")
    snapshot_id = str(snapshot.get("snapshot_id") or "")
    suffix = re.sub(r"[^0-9a-f]", "", snapshot_id)[-6:] or "snapshot"
    return f"{safe}_{month}_{suffix}.pdf"


def _status_label(status: str, complete: bool = True) -> str:
    if status == "ok" and not complete:
        return "部分数据"
    return STATUS_LABELS.get(status, status or "—")


def _pill(status: str, complete: bool = True, *, text: str | None = None) -> str:
    cls = status if status in ("ok", "zero", "partial", "missing_data", "not_comparable") else "not_comparable"
    if status == "ok" and not complete:
        cls = "partial"
    label = text if text is not None else _status_label(status, complete)
    return f'<span class="pill pill-{_e(cls)}">{_e(label)}</span>'


def _fmt_axis(value: float) -> str:
    if value is None:
        return ""
    if abs(value) >= 10000:
        return f"{value / 10000:.1f}万".replace(".0万", "万")
    if float(value).is_integer():
        return f"{int(value):,}"
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def _wrap_label(label: str, width: int = 13, max_lines: int = 2) -> list[str]:
    """Wrap CJK/long labels into at most max_lines lines without clipping."""
    text = str(label)
    lines: list[str] = []
    while text and len(lines) < max_lines:
        lines.append(text[:width])
        text = text[width:]
    if text:
        lines[-1] = lines[-1][: max(1, width - 1)] + "…"
    return lines or [""]


# ------------------------------------------------------------------ SVGs
def _svg_trend(trend: dict[str, Any]) -> str:
    points = trend.get("points") or []
    width, height = 760, 252
    left, right, top, bottom = 66, 22, 24, 50
    pw, ph = width - left - right, height - top - bottom
    values = [p["value"] for p in points if isinstance(p.get("value"), (int, float))]
    if not values:
        return (
            f'<svg class="chart-svg" viewBox="0 0 {width} 140" role="img" aria-label="{_e(trend.get("title"))}">'
            f'<rect x="0" y="0" width="{width}" height="140" rx="8" fill="#f8fafc"/>'
            f'<text x="{width / 2}" y="76" text-anchor="middle" font-size="14" fill="#64748b">当前筛选下该指标暂无可绘制数值（缺数据或不可比）</text></svg>'
        )
    vmin = min(0.0, min(values))
    vmax = max(0.0, max(values))
    if vmax == vmin:
        vmax = vmin + 1.0
    n = len(points)

    def x_of(i: int) -> float:
        if n <= 1:
            return left + pw / 2
        return left + pw * i / (n - 1)

    def y_of(v: float) -> float:
        return top + ph - (v - vmin) / (vmax - vmin) * ph

    parts: list[str] = [
        f'<svg class="chart-svg" viewBox="0 0 {width} {height}" role="img" aria-label="{_e(trend.get("title"))}：{_e(trend.get("metric_name"))}，{_e(trend.get("start"))} 至 {_e(trend.get("end"))}">',
        '<rect x="0" y="0" width="760" height="252" rx="8" fill="#f8fafc"/>',
        f'<title>{_e(trend.get("title"))}</title>',
    ]
    # Y grid + labels
    for k in range(5):
        v = vmin + (vmax - vmin) * k / 4
        y = y_of(v)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + pw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="10.5" fill="#64748b">{_e(_fmt_axis(v))}</text>')
    # zero line emphasized
    if vmin < 0 < vmax:
        parts.append(f'<line x1="{left}" y1="{y_of(0):.1f}" x2="{left + pw}" y2="{y_of(0):.1f}" stroke="#94a3b8" stroke-width="1.2"/>')
    # X labels: at most 7 ticks, no overlap
    tick_count = min(7, n)
    tick_indices = sorted({round(k * (n - 1) / max(1, tick_count - 1)) for k in range(tick_count)}) if n > 1 else [0]
    for idx in tick_indices:
        x = x_of(idx)
        anchor = "middle"
        if x < left + 34:
            anchor = "start"
        elif x > left + pw - 34:
            anchor = "end"
        parts.append(f'<text x="{x:.1f}" y="{top + ph + 22}" text-anchor="{anchor}" font-size="10.5" fill="#64748b">{_e(points[idx]["month"])}</text>')
    parts.append(f'<text x="{left}" y="{height - 6}" font-size="10" fill="#94a3b8">单位：{_e(trend.get("unit"))} · 实心点正常/真实零，空心点部分数据，× 表示缺数据或不可比（不按零绘制）</text>')
    # line segments (split on None)
    segment: list[str] = []
    for i, point in enumerate(points):
        v = point.get("value")
        if isinstance(v, (int, float)):
            segment.append(f"{x_of(i):.1f},{y_of(float(v)):.1f}")
        else:
            if len(segment) >= 2:
                parts.append(f'<polyline points="{" ".join(segment)}" fill="none" stroke="#2563eb" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round"/>')
            elif len(segment) == 1:
                x, y = segment[0].split(",")
                parts.append(f'<circle cx="{x}" cy="{y}" r="3" fill="#2563eb"/>')
            segment = []
    if len(segment) >= 2:
        parts.append(f'<polyline points="{" ".join(segment)}" fill="none" stroke="#2563eb" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round"/>')
    elif len(segment) == 1:
        x, y = segment[0].split(",")
        parts.append(f'<circle cx="{x}" cy="{y}" r="3" fill="#2563eb"/>')
    # Points
    for i, point in enumerate(points):
        x = x_of(i)
        v = point.get("value")
        if isinstance(v, (int, float)):
            y = y_of(float(v))
            if point.get("complete", True) and point.get("status") != "partial":
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.4" fill="#2563eb"/>')
            else:
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="#ffffff" stroke="#d97706" stroke-width="1.8"/>')
        else:
            y = top + ph - 8
            parts.append(f'<path d="M{x - 4:.1f},{y - 4:.1f} L{x + 4:.1f},{y + 4:.1f} M{x + 4:.1f},{y - 4:.1f} L{x - 4:.1f},{y + 4:.1f}" stroke="#b45309" stroke-width="1.8" stroke-linecap="round"/>')
    parts.append("</svg>")
    return "".join(parts)


def _svg_contribution(block: dict[str, Any], data: dict[str, Any], max_rows: int = 20) -> str:
    entries = list(block.get("entries") or [])[:max_rows]
    width = 760
    left_label, plot_left, plot_right, value_x = 18, 210, 624, 646
    pw = plot_right - plot_left
    row_h, top = 30, 12
    height = max(64, top + max(1, len(entries)) * row_h + 12)
    parts: list[str] = [f'<svg class="chart-svg" viewBox="0 0 {width} {height}" role="img" aria-label="{_e(block.get("label"))}{_e(data.get("metric_name"))}贡献排行">']
    parts.append(f'<rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#f8fafc"/>')
    if not entries:
        parts.append(f'<text x="{width / 2}" y="38" text-anchor="middle" font-size="13" fill="#64748b">当前筛选下暂无可展示的贡献数据</text></svg>')
        return "".join(parts)
    values = [float(e["value"]) for e in entries if isinstance(e.get("value"), (int, float))]
    vmin = min([0.0] + values)
    vmax = max([0.0] + values)
    if vmax == vmin:
        vmax = vmin + 1.0
    span = vmax - vmin

    def x_of(v: float) -> float:
        return plot_left + (v - vmin) / span * pw

    zero_x = x_of(0.0)
    parts.append(f'<line x1="{zero_x:.1f}" y1="{top - 4}" x2="{zero_x:.1f}" y2="{height - 10}" stroke="#cbd5e1" stroke-width="1"/>')
    for i, entry in enumerate(entries):
        cy = top + i * row_h + row_h / 2
        label_lines = _wrap_label(str(entry.get("label")), width=13, max_lines=2)
        parts.append(f'<title>{_e(entry.get("label"))}</title>')
        for li, line in enumerate(label_lines):
            ly = cy + 4 - (len(label_lines) - 1) * 7 + li * 14
            parts.append(f'<text x="{left_label}" y="{ly:.1f}" font-size="12" fill="#0f172a">{_e(line)}</text>')
        v = entry.get("value")
        bar_h = 14
        if isinstance(v, (int, float)):
            fv = float(v)
            x0 = min(zero_x, x_of(fv))
            w = max(1.5, abs(x_of(fv) - zero_x))
            color = "#3b82f6" if fv >= 0 else "#ef4444"
            if entry.get("status") == "partial" or not entry.get("complete", True):
                color = "#d97706"
            parts.append(f'<rect x="{x0:.1f}" y="{cy - bar_h / 2:.1f}" width="{w:.1f}" height="{bar_h}" rx="3" fill="{color}"/>')
        value_text = str(entry.get("display", "—"))
        parts.append(f'<text x="{value_x}" y="{cy + 4:.1f}" font-size="12" fill="#0f172a" font-weight="600">{_e(value_text)}</text>')
        share = entry.get("share_display") or ""
        if share and share != "不适用":
            parts.append(f'<text x="{value_x + 68}" y="{cy + 4:.1f}" font-size="10.5" fill="#64748b">{_e(share)}</text>')
    if len(block.get("entries") or []) > max_rows:
        parts.append(f'<text x="{left_label}" y="{height - 2}" font-size="10" fill="#94a3b8">仅展示前 {max_rows} 项，完整明细见追溯表</text>')
    parts.append("</svg>")
    return "".join(parts)


# ------------------------------------------------------------------ pages
def _page_header(section_code: str, section_name: str) -> str:
    return (
        '<div class="running-head"><span class="brand"><span class="brand-mark">BI</span> 经营分析报告 · 本地冻结快照</span>'
        f'<span class="chapter">{_e(section_code)} · {_e(section_name)}</span></div>'
    )


def _footer(snapshot: dict[str, Any], page_no: int, total: int) -> str:
    return (
        '<div class="running-foot"><span>快照 ' + _e(snapshot.get("snapshot_id")) + ' · 数据版本 ' + _e(snapshot.get("data_version")) +
        '</span><span class="page-no">第 ' + str(page_no) + ' / ' + str(total) + ' 页</span></div>'
    )


def _kpi_card(metric: dict[str, Any], snap: dict[str, Any]) -> str:
    mid = metric["id"]
    g_mom = ((snap.get("comparisons") or {}).get("mom") or {}).get("metrics", {}).get(mid, {})
    g_yoy = ((snap.get("comparisons") or {}).get("yoy") or {}).get("metrics", {}).get(mid, {})
    status = metric.get("status", "missing_data")
    complete = bool(metric.get("complete", False))

    def growth(g: dict[str, Any], label: str) -> str:
        if g.get("status") == "ok":
            pct = g.get("pct")
            cls = "up" if isinstance(pct, (int, float)) and pct > 0 else ("down" if isinstance(pct, (int, float)) and pct < 0 else "flat")
            # Direction is conveyed by the signed display and colour; do not depend on
            # arrow glyphs, which are missing from some print fonts.
            return f'<span class="growth-item"><span class="growth-label">{_e(label)}</span><span class="growth-val {cls}">{_e(g.get("display"))}</span><span class="growth-base">基期 {_e(g.get("base_month"))}：{_e(g.get("base_value"))}</span></span>'
        return f'<span class="growth-item"><span class="growth-label">{_e(label)}</span><span class="growth-val nc">不可比</span><span class="growth-base">{_e(g.get("reason_text") or "无可用基期")}</span></span>'

    if status == "not_comparable":
        value_html = '<div class="kpi-value nc">不可比</div>'
    elif status == "missing_data" or metric.get("numeric") is None:
        value_html = '<div class="kpi-value missing">缺数据</div>'
    else:
        value_html = f'<div class="kpi-value">{_e(metric.get("value"))}<span class="kpi-unit">{_e(metric.get("unit"))}</span></div>'
    flag = ""
    if status == "zero":
        flag = '<span class="kpi-flag">真实零（窗内空切片或已观测切片汇总为零）</span>'
    elif status == "partial":
        flag = '<span class="kpi-flag warn">部分数据：存在缺失金额/退款额行</span>'
    elif status == "ok" and not complete:
        flag = '<span class="kpi-flag warn">部分数据：存在缺少客户/订单标识的行</span>'
    reason = ""
    if status in ("missing_data", "not_comparable") and metric.get("reason_text"):
        reason = f'<div class="kpi-reason">{_e(metric.get("reason_text"))}</div>'
    return (
        '<div class="kpi-card">'
        f'<div class="kpi-top"><span class="kpi-name">{_e(metric.get("name"))}</span>{_pill(status, complete)}</div>'
        f'{value_html}{reason}{flag}'
        f'<div class="kpi-formula">{_e(metric.get("formula"))}</div>'
        f'<div class="growth-row">{growth(g_mom, "环比")}{growth(g_yoy, "同比")}</div>'
        '</div>'
    )


def _changes_table(chart: dict[str, Any]) -> str:
    rows = chart.get("rows") or []
    if not rows:
        return '<div class="empty-box">当前筛选与上月筛选下均无有效切片（或窗内空切片无变化、窗外月份缺数据），暂无可列示的区域×渠道重点变化。</div>'
    body = []
    for item in rows:
        body.append(
            "<tr>"
            f'<td class="strong">{_e(item.get("key"))}</td>'
            f'<td class="num">{_e(item.get("current_display"))}</td>'
            f'<td class="num">{_e(item.get("previous_display"))}</td>'
            f'<td class="num">{_e(item.get("delta_display"))}</td>'
            f'<td>{_pill(item.get("mom_status", "not_comparable"), item.get("mom_status") == "ok", text=item.get("mom_display") if item.get("mom_status") == "ok" else "不可比")}'
            + (f'<div class="sub">{_e(item.get("mom_reason_text"))}</div>' if item.get("mom_status") != "ok" else "")
            + "</td></tr>"
        )
    return (
        '<table class="data-table changes-table"><thead><tr>'
        '<th>区域 / 渠道</th><th class="num">本期 ' + _e(chart.get("month")) + '</th><th class="num">上期 ' + _e(chart.get("previous_month")) + '</th><th class="num">变化额</th><th>环比</th>'
        '</tr></thead><tbody>' + "".join(body) + "</tbody></table>"
    )


def management_summary(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Deterministic, snapshot-bound executive summary (no model call)."""
    metrics = snapshot.get("metrics") if isinstance(snapshot.get("metrics"), dict) else {}
    lines: list[str] = []
    for mid in snapshot.get("kpis") or []:
        metric = metrics.get(mid)
        if not isinstance(metric, dict):
            continue
        name = str(metric.get("name") or mid)
        if metric.get("status") in ("missing_data", "not_comparable") or metric.get("numeric") is None:
            lines.append(f"{name}：缺数据或不可比")
            continue
        mom = ((snapshot.get("comparisons") or {}).get("mom") or {}).get("metrics", {}).get(mid, {})
        growth = ""
        if isinstance(mom, dict) and mom.get("status") == "ok" and mom.get("display"):
            growth = f"，环比 {mom.get('display')}"
        lines.append(f"{name} {metric.get('value')} {metric.get('unit') or ''}{growth}".strip())
    insights = [str(x) for x in (snapshot.get("insights") or []) if str(x).strip()][:3]
    limitations = [str(x) for x in (snapshot.get("limitations") or []) if str(x).strip()][:1]
    return {"metrics": lines, "highlights": insights, "limitation": limitations[0] if limitations else ""}


def build_report_html(spec: dict[str, Any], snapshot: dict[str, Any]) -> str:
    """Render all report sections into explicit, independently paginated A4 sheets."""
    snapshot = snapshot
    scope = snapshot.get("scope") or {}
    filters = scope.get("filter_description") or {}
    coverage = scope.get("data_coverage") or {}
    title = snapshot.get("report_title") or (spec.get("report") or {}).get("title") or snapshot.get("title") or "经营分析报告"
    sections = (spec.get("report") or {}).get("sections") or SECTION_ORDER
    pages: list[dict[str, Any]] = []

    # ---------------- Page 1: title + period + scope
    meta_items = [
        ("报告期间", scope.get("month")),
        ("数据版本", snapshot.get("data_version")),
        ("统计粒度", snapshot.get("grain_label") or "订单明细行"),
        ("数据覆盖", f'{coverage.get("start")} 至 {coverage.get("end")}（实际观测 {coverage.get("months")} 个月）'),
        ("生成时间", snapshot.get("generated_at")),
        ("冻结快照", snapshot.get("snapshot_id")),
    ]
    meta_html = "".join(
        f'<div class="meta-item"><div class="meta-k">{_e(k)}</div>'
        f'<div class="meta-v{" mono-version" if k == "数据版本" else ""}">{_e(v)}</div></div>'
        for k, v in meta_items
    )
    scope_html = (
        '<div class="scope-grid">'
        f'<div><span class="scope-k">月份</span><span class="scope-v">{_e(filters.get("month") or scope.get("month"))}</span></div>'
        f'<div><span class="scope-k">区域</span><span class="scope-v">{_e(filters.get("regions"))}</span></div>'
        f'<div><span class="scope-k">渠道</span><span class="scope-v">{_e(filters.get("channels"))}</span></div>'
        f'<div><span class="scope-k">币种</span><span class="scope-v">单一币种 {_e(snapshot.get("currency"))}</span></div>'
        '</div>'
        f'<p class="note">{_e(filters.get("comparison_rule"))}</p>'
        f'<p class="note">本期有效明细行 {_e(snapshot.get("scope_valid_line_count"))} 行；整行剔除的已取消明细 {_e(snapshot.get("scope_cancelled_line_count"))} 行。所有指标仅覆盖上方筛选范围。</p>'
    )
    kpi_cards = "".join(_kpi_card(snapshot["metrics"][mid], snapshot) for mid in snapshot.get("kpis", []) if mid in snapshot.get("metrics", {}))
    page1 = (
        '<div class="cover-head"><div class="eyebrow">LOCAL BUSINESS INTELLIGENCE · FROZEN SNAPSHOT</div>'
        f'<h1>{_e(title)}</h1><div class="subtitle">{_e(snapshot.get("title"))} · 数据口径版本 {_e(snapshot.get("semantics_version"))}</div></div>'
        f'<div class="meta-strip">{meta_html}</div>'
        '<section class="block" id="sec-period"><div class="sec-head"><span class="sec-no">01</span><h2>报告期间</h2></div>'
        f'<p class="lead">本报告按订单日期所属自然月归期，主报告期为 <strong>{_e(scope.get("month"))}</strong>；环比对比期 {_e((snapshot.get("comparisons") or {}).get("mom", {}).get("month"))}，同比对比期 {_e((snapshot.get("comparisons") or {}).get("yoy", {}).get("month"))}。退款随原订单日期归期，不按退款发生日重排。</p></section>'
        '<section class="block" id="sec-scope"><div class="sec-head"><span class="sec-no">02</span><h2>筛选范围</h2></div>'
        f'{scope_html}</section>'
    )
    pages.append({"code": "01–02", "name": "报告期间 · 筛选范围", "sections": ["period", "scope"], "body": page1, "cls": "page-cover"})
    # Keep the four KPI cards on their own explicit A4 sheet. Combining them with
    # the cover caused Chromium to spill the grid onto a second physical page,
    # leaving that continuation without a running header and shifting every
    # printed "第 n / N 页" by one. One declared sheet must equal one printed page.
    kpi_page = (
        '<section class="block" id="sec-kpis"><div class="sec-head"><span class="sec-no">03</span><h2>核心指标</h2><span class="sec-hint">与看板同一冻结快照</span></div>'
        f'<div class="kpi-grid">{kpi_cards}</div>'
        '<p class="note">以上指标均来自导出时冻结的结果快照，与看板使用同一指标口径和筛选范围；标注“部分数据”的指标仅展示已有汇总值，输入不完整时不计算增长率。</p>'
        '</section>'
    )
    pages.append({"code": "03", "name": "核心指标", "sections": ["kpis"], "body": kpi_page, "cls": "page-kpis"})

    # ---------------- Page 2: key changes
    if "changes" in sections:
        blocks = []
        for chart in snapshot.get("chart_defs", []):
            if chart.get("type") != "changes" or chart["id"] not in snapshot.get("changes", {}):
                continue
            data = snapshot["changes"][chart["id"]]
            blocks.append(
                f'<div class="chart-title-row"><h3>{_e(data.get("title"))}</h3><span class="unit-tag">{_e(data.get("metric_name"))} · 单位：{_e(data.get("unit"))}</span></div>'
                + _changes_table(data)
                + f'<p class="note">{_e(data.get("note"))} 共 {_e(data.get("total_candidates"))} 个候选切片，最多展示前 8 项。</p>'
            )
        if not blocks:
            blocks.append('<div class="empty-box">本报告未配置重点变化表。</div>')
        body = '<section class="block" id="sec-changes"><div class="sec-head"><span class="sec-no">04</span><h2>主要变化</h2><span class="sec-hint">较上月 · 同区域同渠道</span></div>' + "".join(blocks) + "</section>"
        pages.append({"code": "04", "name": "主要变化", "sections": ["changes"], "body": body, "cls": "page-changes"})

    # ---------------- Charts (pack blocks on A4 pages without clipping)
    if "charts" in sections:
        chart_blocks: list[tuple[str, int]] = []
        for chart in snapshot.get("chart_defs", []):
            cid, ctype = chart["id"], chart["type"]
            if ctype == "trend" and cid in snapshot.get("trends", {}):
                trend = snapshot["trends"][cid]
                block_html = (
                    '<div class="chart-block"><div class="chart-title-row">'
                    f'<h3>{_e(trend.get("title"))}</h3><span class="unit-tag">{_e(trend.get("metric_name"))} · 单位：{_e(trend.get("unit"))} · {_e(trend.get("start"))} 至 {_e(trend.get("end"))}</span></div>'
                    + _svg_trend(trend) + "</div>"
                )
                chart_blocks.append((block_html, 360))
            elif ctype == "contribution" and cid in snapshot.get("contributions", {}):
                data = snapshot["contributions"][cid]
                for _dim, block in (data.get("dimensions") or {}).items():
                    shown = min(20, len(block.get("entries") or []))
                    svg = _svg_contribution(block, data)
                    total_note = f'<p class="chart-total"><span>合计 {_e(block.get("label"))}：<strong>{_e(block.get("total_display"))}</strong> {_e(data.get("unit"))}</span>'
                    if block.get("share_status") == "ok":
                        total_note += '<span>占比为该成员 ÷ 该维度合计；按当期筛选范围计算</span>'
                    elif block.get("share_note"):
                        total_note += f'<span>{_e(block.get("share_note"))}</span>'
                    total_note += "</p>"
                    block_html = (
                        '<div class="chart-block"><div class="chart-title-row">'
                        f'<h3>{_e(data.get("title"))} · {_e(block.get("label"))}</h3><span class="unit-tag">{_e(data.get("metric_name"))} · 单位：{_e(data.get("unit"))} · {_e(data.get("month"))}</span></div>'
                        + svg + total_note + "</div>"
                    )
                    chart_blocks.append((block_html, 92 + max(1, shown) * 30 + (20 if len(block.get("entries") or []) > 20 else 0)))
        if not chart_blocks:
            chart_blocks = [('<div class="empty-box">本报告未配置可绘制的图表。</div>', 120)]
        budget = 900
        chunks: list[list[str]] = []
        current: list[str] = []
        used = 0
        for block_html, est in chart_blocks:
            if current and used + est > budget:
                chunks.append(current)
                current = []
                used = 0
            current.append(block_html)
            used += est
        if current:
            chunks.append(current)
        for i, chunk in enumerate(chunks):
            if i == 0:
                body = '<section class="block" id="sec-charts"><div class="sec-head"><span class="sec-no">05</span><h2>图表</h2><span class="sec-hint">趋势 / 贡献排行 · 数据同冻结快照</span></div>' + "".join(chunk) + "</section>"
            else:
                body = '<section class="block" id="sec-charts-cont"><div class="sec-head"><span class="sec-no">05</span><h2>图表（续）</h2></div>' + "".join(chunk) + "</section>"
            pages.append({"code": "05" if i == 0 else "05 续", "name": "图表" if i == 0 else "图表（续）", "sections": ["charts"], "body": body, "cls": "page-charts"})

    # ---------------- Page: insights & limitations (with executive summary)
    if "insights" in sections:
        insights = snapshot.get("insights") or []
        li = "".join(f"<li>{_e(item)}</li>" for item in insights) or "<li>当前筛选与数据条件下没有可陈述的指标结论。</li>"
        limits = "".join(f"<li>{_e(item)}</li>" for item in (snapshot.get("limitations") or []))
        summary = management_summary(snapshot)
        summary_metrics = "".join(f"<li>{_e(item)}</li>" for item in summary.get("metrics") or [])
        summary_highlights = "".join(f"<li>{_e(item)}</li>" for item in summary.get("highlights") or [])
        summary_limit = (
            f'<p class="note">口径与限制：{_e(summary.get("limitation"))}</p>'
            if summary.get("limitation") else ""
        )
        body = (
            '<section class="block" id="sec-insights"><div class="sec-head"><span class="sec-no">06</span><h2>管理层摘要与结论</h2><span class="sec-hint">本地加密快照 · 有据可查</span></div>'
            '<div class="callout summary"><strong>管理层摘要：</strong>以下要点全部来自本报告同一冻结快照与指标口径，供快速阅读。</div>'
            f'<h3 class="sub-head">核心指标一览</h3><ul class="summary-list">{summary_metrics or "<li>暂无可用核心指标。</li>"}</ul>'
            f'<h3 class="sub-head">管理层关注要点</h3><ul class="insight-list">{summary_highlights or li}</ul>'
            f'{summary_limit}'
            '<div class="callout neutral"><strong>阅读说明：</strong>以下结论仅复述本快照中的数值、变化与筛选状态，由本地确定性模板生成，不调用模型、不推断因果、不做预测。</div>'
            f'<h3 class="sub-head">基于数据的观察</h3><ul class="insight-list">{li}</ul>'
            f'<h3 class="sub-head">口径与使用限制</h3><ul class="limit-list">{limits}</ul>'
            '</section>'
        )
        pages.append({"code": "06", "name": "管理层摘要与结论", "sections": ["insights"], "body": body, "cls": "page-insights"})

    # ---------------- Page: definitions
    if "definitions" in sections:
        defs = []
        for mid in snapshot.get("kpis", []):
            metric = snapshot["metrics"].get(mid)
            if not metric:
                continue
            defs.append(
                '<div class="def-card">'
                f'<div class="def-head"><span class="def-name">{_e(metric.get("name"))}</span><span class="def-unit">单位：{_e(metric.get("unit"))}</span></div>'
                f'<div class="def-formula">{_e(metric.get("formula"))}</div>'
                f'<div class="def-missing">缺失与边界：{_e(metric.get("missing"))}</div>'
                '</div>'
            )
        notes = [
            "统计粒度固定为订单明细行（grain=order_line）：同一订单多行明细逐行求和、订单号去重计数，避免把整单金额重复累加。",
            "取消订单整行剔除；全额退款订单仍计入订单量，并在本例口径下计入购买客户数，因此会稀释客单价。",
            "零分母、无基期、基期非正或任一侧数据不完整（partial / incomplete）时，增长率明确显示“不可比”及原因，不输出百分比。",
            "覆盖区间为数据首末观测月之间的连续自然月：窗内未观测月份按空切片真实零处理并可作基期，窗外月份为缺数据；趋势只绘制实际存在记录的月份，缺失月份不补零、不占位。",
            "数据未提供成本、目标、转化分母，不推测毛利率、达成率、转化率；不生成无依据综合评分，也不做定基指数。",
            "报告使用导出时冻结的结果快照，与看板同指标口径；模型仅可输出经校验的声明式规格，本报告 HTML 由本地代码生成。",
        ]
        li = "".join(f"<li>{_e(x)}</li>" for x in notes)
        body = (
            '<section class="block" id="sec-definitions"><div class="sec-head"><span class="sec-no">07</span><h2>口径注释</h2><span class="sec-hint">指标注册表 ' + _e(snapshot.get("semantics_version")) + '</span></div>'
            f'<div class="def-grid">{"".join(defs)}</div>'
            f'<h3 class="sub-head">通用统计口径</h3><ol class="def-notes">{li}</ol>'
            '</section>'
        )
        pages.append({"code": "07", "name": "口径注释", "sections": ["definitions"], "body": body, "cls": "page-definitions"})

    # ---------------- Trace table paginated across sheets
    if "trace" in sections:
        trace_rows = snapshot.get("trace") or []
        # Dense numeric/status/share cells and long Chinese source labels make
        # trace rows taller than ordinary prose.  Twelve rows per A4 sheet keeps
        # worst-case wrapped rows clear of the running footer; a fixed row count
        # that overflowed made Chrome emit an unnumbered physical fragment.
        per_page = 12
        chunks = [trace_rows[i:i + per_page] for i in range(0, len(trace_rows), per_page)] or [[]]
        total_trace_pages = len(chunks)
        for pi, chunk in enumerate(chunks):
            trs = []
            for row in chunk:
                status = row.get("status", "")
                complete = bool(row.get("complete", False))
                filt = row.get("filters") or {}
                region_txt = "、".join(filt.get("regions") or []) or "全部区域"
                channel_txt = "、".join(filt.get("channels") or []) or "全部渠道"
                share_html = (
                    f'<div class="trace-share">占比 {_e(row.get("share_display"))}</div>'
                    if row.get("share_pct") is not None and row.get("share_display") else ""
                )
                unit_html = f'<span class="trace-unit">{_e(row.get("unit"))}</span>' if row.get("unit") else ""
                trs.append(
                    "<tr>"
                    f'<td class="mono">{_e(row.get("trace_id"))}</td>'
                    f'<td><div class="trace-label">{_e(row.get("label"))}</div><div class="trace-role">{_e(row.get("role"))} · {_e(row.get("component"))}</div></td>'
                    f'<td>{_e(row.get("metric_name"))}</td>'
                    f'<td class="mono">{_e(row.get("period_month"))}</td>'
                    f'<td class="num strong trace-value"><div class="trace-value-line"><span class="trace-num">{_e(row.get("value"))}</span>{unit_html}</div>{share_html}</td>'
                    f'<td>{_pill(status, complete)}' + (f'<div class="sub">{_e(row.get("reason_text"))}</div>' if row.get("reason_text") else "") + '</td>'
                    f'<td><div>{_e(filt.get("month"))} · {_e(region_txt)} · {_e(channel_txt)}</div><div class="sub">口径：{_e(row.get("formula"))}</div></td>'
                    "</tr>"
                )
            table = (
                '<table class="data-table trace-table"><thead><tr><th>追溯ID</th><th>项目 / 组件</th><th>指标</th><th>期间</th><th class="num">数值</th><th>状态</th><th>筛选与公式</th></tr></thead>'
                f'<tbody>{"".join(trs)}</tbody></table>'
            )
            if pi == 0:
                body = (
                    '<section class="block" id="sec-trace"><div class="sec-head"><span class="sec-no">08</span><h2>数字追溯表</h2><span class="sec-hint">'
                    + _e(snapshot.get("snapshot_id")) + ' · 共 ' + str(len(trace_rows)) + ' 条</span></div>'
                    '<div class="callout neutral">表中每条记录均由同一冻结快照生成；按指标 ID、筛选范围、期间与角色可回查看板与后台结果。追溯表中的数值包含基期与中间变化量，状态“环比/同比不可比”的行不应被解释为百分比。</div>'
                    + table + "</section>"
                )
                code = "08"
                name = "数字追溯表"
            else:
                body = '<section class="block" id="sec-trace-cont"><div class="sec-head"><span class="sec-no">08</span><h2>数字追溯表（续）</h2><span class="sec-hint">第 ' + str(pi + 1) + ' / ' + str(total_trace_pages) + ' 页</span></div>' + table + "</section>"
                code = "08 续"
                name = "数字追溯表（续）"
            pages.append({"code": code, "name": name, "sections": ["trace"], "body": body, "cls": "page-trace"})

    total = len(pages)
    rendered_pages: list[str] = []
    for idx, page in enumerate(pages, start=1):
        rendered_pages.append(
            f'<div class="page {page["cls"]}" data-sheet="{idx}" data-sections="{",".join(page["sections"])}">'
            + _page_header(page["code"], page["name"])
            + '<div class="page-body">' + page["body"] + "</div>"
            + _footer(snapshot, idx, total)
            + "</div>"
        )
    css = _CSS
    script_free_note = "本报告为本地冻结快照渲染，不包含脚本、外部资源或聊天记录。"
    return (
        '<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; img-src data:; font-src \'none\'; script-src \'none\'">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<meta name="generator" content="Circle DataAgent local report renderer {REPORT_TEMPLATE_VERSION}">'
        f'<meta name="dcterms.created" content="{_e(snapshot.get("generated_at"))}">'
        f'<title>{_e(title)} · {_e(scope.get("month"))}</title><style>{css}</style></head>'
        f'<body><main id="report" data-total-pages="{total}" data-snapshot-id="{_e(snapshot.get("snapshot_id"))}" data-report-template="{REPORT_TEMPLATE_VERSION}" aria-label="{_e(title)}">'
        + "".join(rendered_pages)
        + f'<div hidden data-report-note="{_e(script_free_note)}"></div></main></body></html>'
    )


_CSS = r"""
@page { size: A4 portrait; margin: 0; }
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body { background: #e7edf4; color: #0f172a; font-family: "Noto Sans SC", "Microsoft YaHei", "PingFang SC", "Source Han Sans SC", "WenQuanYi Micro Hei", sans-serif; -webkit-print-color-adjust: exact; print-color-adjust: exact; font-size: 10.5pt; line-height: 1.6; }
#report { display: block; }
.page { width: 210mm; min-height: 297mm; margin: 8mm auto; background: #ffffff; position: relative; padding: 12mm 13mm 17mm 13mm; box-shadow: 0 8px 28px rgba(15, 23, 42, .14); overflow-wrap: anywhere; word-break: break-word; }
.running-head { display: flex; justify-content: space-between; align-items: center; gap: 8mm; border-bottom: 0.4mm solid #dbe4ee; padding-bottom: 2.4mm; font-size: 8.2pt; color: #64748b; margin-bottom: 5mm; }
.brand { display: inline-flex; align-items: center; gap: 2mm; font-weight: 600; color: #334155; }
.brand-mark { display: inline-flex; align-items: center; justify-content: center; width: 6.4mm; height: 6.4mm; border-radius: 1.6mm; background: #1d4ed8; color: #fff; font-size: 7.4pt; font-weight: 700; letter-spacing: .02em; }
.chapter { color: #64748b; text-align: right; }
.running-foot { position: absolute; left: 13mm; right: 13mm; bottom: 6.5mm; display: flex; justify-content: space-between; align-items: center; gap: 6mm; border-top: 0.4mm solid #e2e8f0; padding-top: 2.4mm; font-size: 7.8pt; color: #64748b; }
.page-no { font-variant-numeric: tabular-nums; font-weight: 600; color: #334155; white-space: nowrap; }
.page-body { display: block; }
.cover-head { margin-bottom: 4.4mm; }
.eyebrow { font-size: 7.8pt; letter-spacing: .14em; color: #2563eb; font-weight: 700; margin-bottom: 1.4mm; }
h1 { font-size: 21pt; line-height: 1.32; margin: 0 0 1.4mm 0; color: #0b1b3a; letter-spacing: -.01em; }
.subtitle { color: #64748b; font-size: 9.2pt; }
.meta-strip { display: grid; grid-template-columns: repeat(3, 1fr); gap: 2mm; margin: 0 0 4.4mm 0; padding: 3mm 3.4mm; background: #f8fafc; border: 0.3mm solid #e2e8f0; border-radius: 2.4mm; }
.meta-item { min-width: 0; }
.meta-k { font-size: 7.4pt; color: #64748b; margin-bottom: .4mm; }
.meta-v { font-size: 8.6pt; font-weight: 600; color: #1e293b; line-height: 1.45; }
.meta-v.mono-version { font-family: "Cascadia Mono", "Consolas", "SFMono-Regular", monospace; font-size: 7.1pt; line-height: 1.55; word-break: break-all; }
.block { margin-bottom: 3.2mm; }
.sec-head { display: flex; align-items: baseline; gap: 2.4mm; margin: 0 0 2mm 0; padding-bottom: 1.2mm; border-bottom: 0.35mm solid #e2e8f0; }
.sec-no { display: inline-flex; align-items: center; justify-content: center; min-width: 7mm; height: 6.2mm; padding: 0 1.2mm; border-radius: 1.4mm; background: #eff6ff; color: #1d4ed8; font-size: 8pt; font-weight: 700; font-variant-numeric: tabular-nums; flex: none; }
h2 { font-size: 13pt; margin: 0; color: #0f172a; line-height: 1.35; }
.sec-hint { margin-left: auto; font-size: 8pt; color: #64748b; font-weight: 400; text-align: right; }
.lead { margin: 0; font-size: 10pt; color: #334155; line-height: 1.7; }
.summary-list { margin: 0 0 1.6mm 0; padding-left: 5mm; columns: 2; column-gap: 7mm; }
.summary-list li { margin: 0 0 1.1mm 0; font-size: 8.9pt; line-height: 1.55; color: #0f172a; break-inside: avoid; }
.callout.summary { background: #eff6ff; border-left: 1mm solid #2563eb; color: #1e3a8a; margin-bottom: 2.4mm; }
strong { font-weight: 700; color: #0f172a; }
.scope-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1.8mm 4mm; margin-bottom: 1.8mm; }
.scope-grid > div { display: flex; align-items: baseline; gap: 2.4mm; background: #f8fafc; border-radius: 1.8mm; padding: 1.8mm 2.4mm; min-width: 0; }
.scope-k { color: #64748b; font-size: 8.4pt; flex: none; }
.scope-v { font-weight: 600; font-size: 9.4pt; color: #0f172a; }
.note { color: #64748b; font-size: 8.4pt; line-height: 1.65; margin: 1.2mm 0 0 0; }
.kpi-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 3mm; }
.kpi-card { border: 0.32mm solid #dbe4ee; border-radius: 2.6mm; padding: 3mm 3.4mm; background: #ffffff; min-width: 0; break-inside: avoid; }
.kpi-top { display: flex; justify-content: space-between; align-items: center; gap: 2mm; margin-bottom: 1mm; }
.kpi-name { font-size: 9.6pt; color: #475569; font-weight: 600; }
.pill { display: inline-block; padding: .35mm 1.8mm; border-radius: 99mm; font-size: 7.4pt; line-height: 1.5; font-weight: 600; white-space: nowrap; }
.pill-ok { background: #dcfce7; color: #166534; }
.pill-zero { background: #e0f2fe; color: #075985; }
.pill-partial { background: #fef3c7; color: #92400e; }
.pill-missing_data { background: #fee2e2; color: #991b1b; }
.pill-not_comparable { background: #e2e8f0; color: #334155; }
.kpi-value { font-size: 22pt; font-weight: 700; line-height: 1.25; color: #0b1b3a; font-variant-numeric: tabular-nums; letter-spacing: -.02em; }
.kpi-value.nc, .kpi-value.missing { font-size: 15pt; color: #64748b; letter-spacing: 0; }
.kpi-unit { font-size: 8.6pt; font-weight: 500; color: #64748b; margin-left: 1.6mm; letter-spacing: 0; }
.kpi-flag { display: block; font-size: 7.8pt; color: #475569; margin-top: .6mm; }
.kpi-flag.warn { color: #b45309; }
.kpi-reason { font-size: 8.2pt; color: #475569; }
.kpi-formula { font-size: 7.8pt; color: #64748b; margin-top: 1mm; line-height: 1.5; }
.growth-row { display: grid; grid-template-columns: 1fr 1fr; gap: 2mm; margin-top: 2mm; padding-top: 1.8mm; border-top: 0.3mm dashed #e2e8f0; }
.growth-item { display: block; min-width: 0; }
.growth-label { display: block; font-size: 7.6pt; color: #64748b; }
.growth-val { display: block; font-size: 11pt; font-weight: 700; font-variant-numeric: tabular-nums; line-height: 1.35; }
.growth-val.up { color: #15803d; }
.growth-val.down { color: #b91c1c; }
.growth-val.flat { color: #475569; }
.growth-val.nc { color: #64748b; font-size: 10pt; }
.growth-base { display: block; font-size: 7.4pt; color: #64748b; line-height: 1.45; }
h3 { font-size: 10.6pt; margin: 0; color: #0f172a; line-height: 1.45; }
.chart-title-row { display: flex; justify-content: space-between; align-items: baseline; gap: 3mm; margin-bottom: 1.8mm; flex-wrap: wrap; }
.unit-tag { font-size: 7.8pt; color: #64748b; white-space: nowrap; }
.unit-tag { white-space: normal; text-align: right; }
.chart-block { margin-bottom: 3.6mm; break-inside: avoid; }
.chart-svg { display: block; width: 100%; height: auto; border-radius: 2mm; }
.chart-total { display: flex; justify-content: space-between; gap: 4mm; flex-wrap: wrap; margin: 1.4mm 0 0 0; font-size: 8.2pt; color: #475569; }
.chart-total strong { font-size: 9pt; }
.empty-box { background: #f8fafc; border: 0.3mm dashed #cbd5e1; border-radius: 2mm; padding: 6mm; text-align: center; color: #64748b; font-size: 9.4pt; }
.data-table { width: 100%; border-collapse: collapse; table-layout: fixed; font-size: 8.8pt; }
.data-table th { background: #f1f5f9; color: #475569; font-weight: 600; text-align: left; padding: 2mm 2mm; border-bottom: 0.35mm solid #cbd5e1; font-size: 8pt; line-height: 1.4; }
.data-table td { padding: 1.9mm 2mm; border-bottom: 0.28mm solid #e2e8f0; vertical-align: top; line-height: 1.5; overflow-wrap: anywhere; }
.data-table .num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.data-table .strong { font-weight: 600; color: #0f172a; }
.changes-table th:nth-child(1) { width: 22%; }
.changes-table th:nth-child(2), .changes-table th:nth-child(3), .changes-table th:nth-child(4) { width: 16%; }
.changes-table th:nth-child(5) { width: 30%; }
.sub { font-size: 7.6pt; color: #64748b; line-height: 1.45; margin-top: .5mm; }
.callout { border-radius: 2mm; padding: 2.6mm 3mm; font-size: 8.8pt; line-height: 1.65; margin-bottom: 3mm; }
.callout.neutral { background: #f1f5f9; color: #334155; border-left: 1mm solid #94a3b8; }
.sub-head { font-size: 10pt; margin: 2.4mm 0 1.2mm 0; color: #1e293b; }
.insight-list, .limit-list, .def-notes { margin: 0; padding-left: 5mm; }
.insight-list li { margin-bottom: 2mm; font-size: 9.6pt; line-height: 1.72; color: #1e293b; }
.limit-list li { margin-bottom: 1.4mm; font-size: 9pt; line-height: 1.68; color: #334155; }
.def-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 2.6mm; margin-bottom: 1.4mm; }
.def-card { border: 0.3mm solid #dbe4ee; border-radius: 2.2mm; padding: 2.6mm 3mm; background: #fbfdff; break-inside: avoid; }
.def-head { display: flex; justify-content: space-between; gap: 2mm; align-items: baseline; margin-bottom: 1.2mm; }
.def-name { font-weight: 700; font-size: 10pt; color: #0f172a; }
.def-unit { font-size: 7.8pt; color: #2563eb; white-space: nowrap; }
.def-formula { font-size: 8.2pt; color: #334155; line-height: 1.6; }
.def-missing { font-size: 7.8pt; color: #64748b; margin-top: 1.2mm; line-height: 1.6; }
.def-notes li { margin-bottom: 1.5mm; font-size: 8.6pt; line-height: 1.68; color: #334155; }
.trace-table { font-size: 7.4pt; line-height: 1.45; }
.trace-table th { padding: 1.6mm 1.4mm; font-size: 7.3pt; }
.trace-table td { padding: 1.25mm 1.4mm; line-height: 1.42; overflow-wrap: anywhere; word-break: break-word; }
.trace-table th:nth-child(1) { width: 8%; }
.trace-table th:nth-child(2) { width: 19%; }
.trace-table th:nth-child(3) { width: 9%; }
.trace-table th:nth-child(4) { width: 8%; }
.trace-table th:nth-child(5) { width: 16%; }
.trace-table th:nth-child(6) { width: 11%; }
.trace-table th:nth-child(7) { width: 29%; }
.trace-table td.trace-value { text-align: right; white-space: normal; overflow-wrap: anywhere; word-break: break-word; }
.trace-value-line { display: flex; flex-wrap: wrap; justify-content: flex-end; align-items: baseline; gap: .3mm .6mm; max-width: 100%; }
.trace-num { white-space: nowrap; font-variant-numeric: tabular-nums; }
.trace-share { display: block; max-width: 100%; margin-top: .35mm; color: #64748b; font-size: 6.8pt; font-weight: 400; line-height: 1.4; white-space: normal; overflow-wrap: anywhere; }
.trace-table .pill { font-size: 6.8pt; padding: .15mm 1.2mm; }
.trace-label { font-weight: 600; color: #1e293b; }
.trace-role { font-size: 6.6pt; color: #64748b; margin-top: .2mm; }
.trace-unit { font-size: 6.6pt; color: #64748b; font-weight: 400; white-space: nowrap; flex: none; }
.mono { font-family: "Cascadia Mono", "Consolas", "SFMono-Regular", monospace; font-size: 7.2pt; font-variant-numeric: tabular-nums; }
.trace-table .sub { font-size: 6.8pt; line-height: 1.4; }
@media print {
  html, body { background: #ffffff !important; }
  .page { margin: 0 !important; box-shadow: none !important; break-after: page; page-break-after: always; }
  .page:last-child { break-after: auto; page-break-after: auto; }
}
"""
