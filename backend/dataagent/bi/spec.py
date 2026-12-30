"""Versioned declarative dashboard spec: construction, validation, NL planning.

No model-generated code, SQL, script, expression or HTML is ever accepted.
The spec can only reference registry metric IDs and semantic role mappings;
unknown keys, metrics, operations, fields or recipients fail closed.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import unicodedata
from typing import Any, Callable

import pandas as pd

from .errors import BIError
from .field_policy import PUBLIC, assert_field_map_allowed, classify_columns, new_policy_error, public_columns
from .registry import (
    METRICS,
    NARRATIVE_VERSION,
    REPORT_TEMPLATE_VERSION,
    ROLES,
    SEMANTICS_VERSION,
    SPEC_SCHEMA_VERSION,
    STATUS_FAMILIES,
    suggest_roles,
)
from .skill import PROVIDER_BASE_SYSTEM, PROVIDER_MAX_TOKENS
from .usage import (
    ProviderResult,
    aggregate_reported,
    estimate_component_proxies,
    estimate_proxies,
    make_usage,
    usage_fields,
)

REPORT_SECTIONS = ["period", "scope", "kpis", "changes", "charts", "insights", "definitions", "trace"]
CHART_TYPES = {"trend", "contribution", "changes"}
TOP_KEYS = {
    "schema_version", "spec_version", "dashboard_id", "name", "dataset_id", "data_version",
    "semantics_version", "grain", "field_map", "currency_assumption", "metrics", "charts",
    "filters", "layout", "report", "created_at", "updated_at",
}
REQUIRED_TOP = {
    "name", "dataset_id", "data_version", "semantics_version", "grain", "field_map",
    "metrics", "charts", "filters", "layout", "report",
}
FILTER_KEYS = {"month", "regions", "channels"}
REPORT_KEYS = {"title", "sections", "narrative_mode"}
CHART_KEYS = {
    "trend": {"id", "type", "title", "metric", "window"},
    "contribution": {"id", "type", "title", "metric", "dimension"},
    "changes": {"id", "type", "title", "metric"},
}
_ID_RE = re.compile(r"^[a-z][a-z0-9_]{1,31}$")
_MONTH_RE = re.compile(r"^(?!0000)\d{4}-(0[1-9]|1[0-2])$")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ASSIGNMENT_KEYS = {"metrics", "charts", "layout", "name", "filters", "currency_assumption"}


def _err(code: str, message: str, status: int = 422, **details: Any) -> BIError:
    return BIError(code, message, status=status, details=details)


def _check_text(value: Any, field: str, *, max_len: int = 80) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _err("invalid_spec", f"{field} 必须是非空文本", field=field)
    value = value.strip()
    if len(value) > max_len:
        raise _err("invalid_spec", f"{field} 超过 {max_len} 个字符", field=field)
    if _CONTROL_RE.search(value) or "<" in value or ">" in value or "\x00" in value:
        raise _err("invalid_spec", f"{field} 包含不允许的控制字符或标记", field=field)
    return value


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _validate_names(values: Any, field: str, domains: list[str] | None) -> list[str]:
    """Validate filter syntax only.

    D-04: legitimate region/channel names are not required to exist in the
    current dataset.  An unobserved name is an empty slice (all-zero counts,
    no rows), not a spec error and not a reason to widen an existing filter.
    ``domains`` is accepted for callers but deliberately not used to reject.
    """
    if not isinstance(values, list) or len(values) > 50:
        raise _err("invalid_spec", f"{field} 必须是字符串列表", field=field)
    out: list[str] = []
    for value in values:
        if not isinstance(value, str) or not value or len(value) > 60 or _CONTROL_RE.search(value):
            raise _err("invalid_spec", f"{field} 包含非法筛选值", field=field)
        if value in out:
            raise _err("invalid_spec", f"{field} 包含重复筛选值", field=field)
        out.append(value)
    return out


def validate_spec(
    spec: Any,
    *,
    schema: dict[str, Any],
    domains: dict[str, list[str]] | None = None,
    expected_dataset: str | None = None,
) -> dict[str, Any]:
    """Validate a declarative spec before execution and again on load/save.

    ``schema`` is a local metadata object: columns/types/coverage/currency.
    ``domains`` is local metadata only; filter values are syntax-checked and
    unobserved (but legitimate) values execute as empty slices under D-04.
    Returns a canonical copy with normalised defaults; never executes anything.
    """
    if not isinstance(spec, dict):
        raise _err("invalid_spec", "规格必须是 JSON 对象")
    columns: list[str] = list(schema.get("columns") or [])
    df: pd.DataFrame = schema["df"]
    column_policy = classify_columns(df)
    public_source_columns = [column for column in columns if column_policy.get(column) == PUBLIC]
    extra = sorted(set(spec) - TOP_KEYS)
    if extra:
        raise _err("unknown_field", "规格包含未声明的字段（禁止代码/SQL/脚本/HTML 字段）", fields=extra)
    missing_top = sorted(REQUIRED_TOP - set(spec))
    if missing_top:
        raise _err("invalid_spec", "规格缺少必填声明", fields=missing_top)

    if spec.get("schema_version", SPEC_SCHEMA_VERSION) != SPEC_SCHEMA_VERSION:
        raise _err("unsupported_schema_version", "不支持的规格版本")
    if spec["semantics_version"] != SEMANTICS_VERSION:
        raise _err("unsupported_semantics_version", "指标口径版本不匹配，请刷新模板")
    if not isinstance(spec["dataset_id"], str) or not spec["dataset_id"]:
        raise _err("invalid_spec", "dataset_id 非法")
    if expected_dataset is not None and spec["dataset_id"] != expected_dataset:
        raise _err("dataset_mismatch", "规格引用的数据集与当前数据集不一致")
    if spec["dataset_id"] != schema.get("dataset_id"):
        raise _err("dataset_mismatch", "规格引用的数据集不存在或不一致")
    if spec["grain"] != "order_line":
        raise _err("unsupported_grain", "仅支持“订单明细行”粒度；整单粒度需先按订单号聚合")
    if not isinstance(spec["data_version"], str) or not spec["data_version"]:
        raise _err("invalid_spec", "data_version 非法")

    # ---- field map: role whitelist + source-column whitelist ----
    fmap = spec["field_map"]
    if not isinstance(fmap, dict):
        raise _err("invalid_spec", "field_map 必须是对象")
    unknown_roles = sorted(set(fmap) - set(ROLES))
    if unknown_roles:
        raise _err("unknown_field", "field_map 包含未定义语义角色", fields=unknown_roles)
    clean_map: dict[str, str | None] = {}
    missing_columns: list[dict[str, Any]] = []
    for role, meta in ROLES.items():
        column = fmap.get(role)
        if column is None or column == "":
            if meta["required"]:
                missing_columns.append({"role": role, "label": meta["label"], "mapped": None})
            clean_map[role] = None
            continue
        if not isinstance(column, str) or len(column) > 128 or _CONTROL_RE.search(column):
            raise _err("unknown_field", "字段映射值非法", role=role)
        policy = column_policy.get(column)
        if policy is not None and policy != PUBLIC:
            # Existing restricted/masked column: a disclosure attempt, never a
            # plain "field was renamed" response.
            raise new_policy_error(role)
        if column not in columns:
            # Never echo a restricted column name back in a remap response.
            safe_mapped = column if column in public_source_columns else "[restricted]"
            missing_columns.append({"role": role, "label": meta["label"], "mapped": safe_mapped})
            continue
        clean_map[role] = column
    # Structural disclosure gate: runs before type checks, domains, rows,
    # cache or snapshot creation.  All non-public classifications fail closed.
    assert_field_map_allowed(df, clean_map, policies=column_policy)
    if missing_columns:
        suggestions = suggest_roles(public_source_columns)
        raise _err(
            "needs_remap", "数据集缺少规格所需字段（可能已重命名），请重映射后再执行",
            fields=missing_columns,
            candidates={item["role"]: suggestions.get(item["role"], {}).get("candidates", []) for item in missing_columns},
            columns=public_source_columns,
        )
    used: dict[str, str] = {}
    for role, column in clean_map.items():
        if column is None:
            continue
        if column in used:
            raise _err("invalid_spec", "不同语义角色不能映射到同一字段", fields=[used[column], role], column=column)
        used[column] = role

    # ---- currency ----
    currency_assumption = spec.get("currency_assumption")
    if clean_map.get("currency") is None:
        if not currency_assumption:
            raise _err("invalid_spec", "未映射币种字段时必须声明 currency_assumption", field="currency_assumption")
        currency_assumption = _check_text(currency_assumption, "currency_assumption", max_len=12).upper()
    elif currency_assumption:
        currency_assumption = _check_text(currency_assumption, "currency_assumption", max_len=12).upper()

    # ---- types and status vocabulary ----
    issues: list[dict[str, str]] = []
    date_col = clean_map["order_date"]
    parsed_dates = pd.to_datetime(df[date_col], errors="coerce")
    if df[date_col].notna().any() and parsed_dates.notna().sum() == 0:
        issues.append({"field": date_col, "role": "order_date", "reason": "不是可解析的日期"})
    for role in ("amount", "refund"):
        column = clean_map[role]
        numeric = pd.to_numeric(df[column], errors="coerce")
        bad = df[column].notna() & numeric.isna()
        if bad.any():
            issues.append({"field": column, "role": role, "reason": "包含非数值内容"})
        elif numeric.notna().any() and (numeric.fillna(0) < 0).any():
            issues.append({"field": column, "role": role, "reason": "包含负数金额"})
    status_col = clean_map["status"]
    status_norms = {alias for aliases in STATUS_FAMILIES.values() for alias in aliases}
    raw_status = df[status_col].dropna().astype(str).str.strip().str.lower()
    unknown_status = sorted(set(raw_status) - status_norms)
    if unknown_status:
        issues.append({"field": status_col, "role": "status", "reason": "包含无法识别的订单状态: " + ", ".join(unknown_status[:5])})
    cur_col = clean_map.get("currency")
    if cur_col:
        cur = df[cur_col]
        if cur.isna().any():
            issues.append({"field": cur_col, "role": "currency", "reason": "币种字段包含空值"})
        cur_values = sorted({str(v).strip().upper() for v in cur.dropna().tolist()})
        if len(cur_values) > 1:
            issues.append({"field": cur_col, "role": "currency", "reason": "包含多币种: " + ", ".join(cur_values[:5])})
        if len(cur_values) == 1 and currency_assumption and cur_values[0] != currency_assumption:
            issues.append({"field": cur_col, "role": "currency", "reason": f"币种为 {cur_values[0]}，与声明 {currency_assumption} 不一致"})
    if issues:
        codes = {item["role"] for item in issues}
        code = "multi_currency" if "currency" in codes and any("多币种" in item["reason"] for item in issues) else "field_type_invalid"
        raise _err(code, "字段内容不满足指标口径前提：" + "；".join(item["reason"] for item in issues), issues=issues)

    # ---- metrics / charts / layout ----
    metrics = spec["metrics"]
    if not isinstance(metrics, list) or not 1 <= len(metrics) <= 6:
        raise _err("invalid_spec", "指标卡需保留 1–6 个指标")
    if any(not isinstance(m, str) or m not in METRICS for m in metrics):
        raise _err("unknown_metric", "包含未注册的指标 ID", metrics=[m for m in metrics if not isinstance(m, str) or m not in METRICS])
    if len(set(metrics)) != len(metrics):
        raise _err("invalid_spec", "指标卡包含重复指标")

    charts = spec["charts"]
    if not isinstance(charts, list) or not 1 <= len(charts) <= 6:
        raise _err("invalid_spec", "至少保留 1 个、最多 6 个图表组件")
    clean_charts: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for raw in charts:
        if not isinstance(raw, dict):
            raise _err("invalid_spec", "图表声明必须是对象")
        ctype = raw.get("type")
        if ctype not in CHART_TYPES:
            raise _err("unsupported_operation", "不支持的图表/运算类型", chart_type=ctype)
        extra_chart = sorted(set(raw) - CHART_KEYS[ctype])
        if extra_chart:
            raise _err("unknown_field", "图表声明包含未允许字段", fields=extra_chart)
        cid = raw.get("id")
        if not isinstance(cid, str) or not _ID_RE.match(cid) or cid == "cards" or cid in seen_ids:
            raise _err("invalid_spec", "图表组件 ID 非法或重复", chart_id=cid)
        seen_ids.add(cid)
        title = _check_text(raw.get("title", ""), f"charts.{cid}.title", max_len=80) if raw.get("title") is not None else ""
        metric = raw.get("metric", "net_sales")
        if not isinstance(metric, str) or metric not in METRICS:
            raise _err("unknown_metric", "图表引用了未注册的指标", metric=metric)
        chart: dict[str, Any] = {"id": cid, "type": ctype, "metric": metric}
        if title:
            chart["title"] = title
        if ctype == "trend":
            window = raw.get("window", "coverage")
            if window not in ("coverage", "last12"):
                raise _err("unsupported_operation", "趋势窗口仅支持 coverage 或 last12", window=window)
            chart["window"] = window
        elif ctype == "contribution":
            dimension = raw.get("dimension", "both")
            if dimension not in ("region", "channel", "both"):
                raise _err("unsupported_operation", "贡献维度仅支持 region/channel/both", dimension=dimension)
            chart["dimension"] = dimension
        clean_charts.append(chart)

    layout = spec["layout"]
    allowed_layout = {"cards", *seen_ids}
    if (
        not isinstance(layout, list)
        or len(layout) != len(allowed_layout)
        or any(not isinstance(x, str) for x in layout)
        or set(layout) != allowed_layout
    ):
        raise _err("invalid_layout", "布局必须且只能包含 cards 与每个图表组件各一次", layout=layout, expected=sorted(allowed_layout))

    # ---- filters ----
    filters = spec["filters"]
    if not isinstance(filters, dict):
        raise _err("invalid_spec", "filters 必须是对象")
    extra_filters = sorted(set(filters) - FILTER_KEYS)
    if extra_filters:
        raise _err("unknown_field", "filters 包含未声明字段", fields=extra_filters)
    month = filters.get("month")
    if month is not None:
        if not isinstance(month, str) or not _MONTH_RE.match(month):
            raise _err("invalid_spec", "月份筛选必须为 YYYY-MM 或 null", field="month")
        # D-04: any well-formed YYYY-MM is an executable declarative filter.
        # Whether that month was observed is an execution fact (missing_data /
        # no_base), never an invalid-spec error.  The comparison months are
        # derived from this value and are never clipped by data coverage.
    dom = domains or {}
    regions = _validate_names(filters.get("regions", []), "regions", dom.get("regions"))
    channels = _validate_names(filters.get("channels", []), "channels", dom.get("channels"))
    clean_filters = {"month": month, "regions": regions, "channels": channels}

    # ---- report ----
    report = spec["report"]
    if not isinstance(report, dict):
        raise _err("invalid_spec", "report 必须是对象")
    extra_report = sorted(set(report) - REPORT_KEYS)
    if extra_report:
        raise _err("unknown_field", "report 包含未声明字段", fields=extra_report)
    report_title = _check_text(report.get("title"), "report.title", max_len=80)
    sections = report.get("sections")
    if sections != REPORT_SECTIONS:
        raise _err("invalid_spec", "报告章节必须为固定的八个声明式章节", sections=REPORT_SECTIONS)
    if report.get("narrative_mode", NARRATIVE_VERSION) != "local_template":
        raise _err("unsupported_narrative", "报告叙述仅允许本地模板；未启用 AI 叙述或外部发送")
    name = _check_text(spec["name"], "name", max_len=60)

    clean: dict[str, Any] = {
        "schema_version": SPEC_SCHEMA_VERSION,
        "spec_version": int(spec.get("spec_version") or 0),
        "dashboard_id": spec.get("dashboard_id"),
        "name": name,
        "dataset_id": spec["dataset_id"],
        "data_version": spec["data_version"],
        "semantics_version": SEMANTICS_VERSION,
        "grain": "order_line",
        "field_map": clean_map,
        "metrics": list(metrics),
        "charts": clean_charts,
        "filters": clean_filters,
        "layout": list(layout),
        "report": {"title": report_title, "sections": list(REPORT_SECTIONS), "narrative_mode": "local_template"},
    }
    if currency_assumption:
        clean["currency_assumption"] = currency_assumption
    for key in ("created_at", "updated_at"):
        if spec.get(key):
            clean[key] = str(spec[key])
    return clean


def execution_fingerprint(spec: dict[str, Any]) -> str:
    """Hash only execution-relevant declarations (not title/layout cosmetics)."""
    payload = {
        "execution": "bi-exec/1",
        "semantics_version": spec["semantics_version"],
        "grain": spec["grain"],
        "field_map": spec["field_map"],
        "currency_assumption": spec.get("currency_assumption"),
        "metrics": spec["metrics"],
        "charts": [{k: v for k, v in chart.items() if k not in ("title",)} for chart in spec["charts"]],
        "filters": spec["filters"],
        "narrative_version": NARRATIVE_VERSION,
        "report_template": REPORT_TEMPLATE_VERSION,
        "sections": spec["report"]["sections"],
        "narrative_mode": spec["report"]["narrative_mode"],
    }
    return sha256_hex(canonical_json(payload))


def build_draft(
    *,
    dataset_id: str,
    dataset_name: str,
    data_version: str,
    schema: dict[str, Any],
    now: str,
    title: str | None = None,
) -> dict[str, Any]:
    # Draft construction only ever proposes ordinary business columns.  The
    # service passes its already-filtered schema; apply the policy again here
    # so direct callers cannot obtain a PII/hard-protected mapping either.
    columns = public_columns(list(schema.get("columns") or []))
    detected = suggest_roles(columns)
    fmap = {role: detected[role]["mapped"] for role in ROLES}
    months = list(schema.get("months") or [])
    name = (title or f"{dataset_name} 经营分析看板").strip()[:60]
    spec: dict[str, Any] = {
        "schema_version": SPEC_SCHEMA_VERSION,
        "spec_version": 0,
        "dashboard_id": None,
        "name": name,
        "dataset_id": dataset_id,
        "data_version": data_version,
        "semantics_version": SEMANTICS_VERSION,
        "grain": "order_line",
        "field_map": fmap,
        "metrics": ["net_sales", "orders", "avg_order_value", "purchasing_customers"],
        "charts": [
            {"id": "trend", "type": "trend", "title": "净销售额月度趋势", "metric": "net_sales", "window": "coverage"},
            {"id": "contribution", "type": "contribution", "title": "区域 / 渠道贡献排行", "metric": "net_sales", "dimension": "both"},
            {"id": "changes", "type": "changes", "title": "重点变化明细（较上月）", "metric": "net_sales"},
        ],
        "filters": {"month": months[-1] if months else None, "regions": [], "channels": []},
        "layout": ["cards", "trend", "contribution", "changes"],
        "report": {
            "title": f"{dataset_name} 经营分析报告"[:80],
            "sections": list(REPORT_SECTIONS),
            "narrative_mode": "local_template",
        },
        "created_at": now,
        "updated_at": now,
    }
    if fmap.get("currency") is None:
        spec["currency_assumption"] = "CNY"
    return spec


def confirmation_card(spec: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    """Human-readable context confirmation data (no rows, only definitions)."""
    # D-04: schema["months"] contains only actually observed months.  The
    # calendar span and any unobserved months are disclosed separately so the
    # user confirms the same coverage semantics used by the engine and chart.
    from .engine import months_between

    months = list(schema.get("months") or [])
    calendar = months_between(months[0], months[-1]) if months else []
    observed_set = set(months)
    missing_months = [item for item in calendar if item not in observed_set]
    return {
        "title": "口径确认",
        "name": spec["name"],
        "grain": {
            "id": "order_line",
            "label": "订单明细行（一行 = 一条订单明细）",
            "warning": "金额按明细行求和；同一订单号的多行会分别累加，不能把整单金额重复加到每一行。订单量、购买客户数按订单号/客户标识去重。整单粒度不支持。",
        },
        "period": {
            "coverage_start": months[0] if months else None,
            "coverage_end": months[-1] if months else None,
            "observed_months": len(months),
            "calendar_span_months": len(calendar),
            "missing_months": missing_months,
            "coverage_note": "覆盖区间为数据首末观测月之间的连续自然月；窗内未观测月份按空切片真实零处理、可作为对比基期；趋势只绘制实际存在记录的月份，缺失月份不补零、不占位；窗外月份为缺数据。",
            "selected_month": spec["filters"]["month"],
            "comparison": "环比取同筛选条件下的上一个自然月；同比取上年同月；月份筛选不裁剪对比期。",
        },
        "filters": {
            "regions": spec["filters"]["regions"] or ["全部区域"],
            "channels": spec["filters"]["channels"] or ["全部渠道"],
        },
        "currency": spec.get("currency_assumption") or "以币种字段校验为单一币种",
        "missing": [
            "已取消订单整行剔除；退款随原订单日期归期。",
            "全额退款订单仍计入订单量与购买客户数，会稀释客单价。",
            "金额/退款额为空的行不计入对应求和，并标记为部分数据（partial）。",
            "有效订单为 0 时，客单价标记不可比（zero_denominator）；无基期或基期非正不计算增长率。",
            "覆盖区间为数据首末观测月之间的连续自然月；窗内未观测月份按空切片真实零处理并可作基期，仅窗外未观测月份不可作基期（no_base）；真实零与缺数据严格区分。",
            "缺成本、目标、转化分母，因此不推测毛利率、达成率、转化率，也不输出综合评分。",
        ],
        "metrics": [
            {
                "id": metric_id,
                "name": METRICS[metric_id]["name"],
                "formula": METRICS[metric_id]["formula"],
                "unit": METRICS[metric_id]["unit"],
                "missing": METRICS[metric_id]["missing"],
            }
            for metric_id in spec["metrics"]
        ],
        "field_map": [
            {"role": role, "label": ROLES[role]["label"], "column": spec["field_map"].get(role)}
            for role in ROLES
        ],
    }


# ---------------- natural-language planning (local by default) ----------------

# A BI-planning intent is an explicit request for a business dashboard/report,
# not any occurrence of the substring "report".  Non-BI diagnostic artefacts
# (data-quality / VIF / residual reports) are stripped before matching.
_NON_BI_INTENT_RE = re.compile(
    r"(?:data[\s_-]*)?quality[\s_-]*(?:reports?|dashboards?)"
    r"|vif[\s_-]*(?:reports?|dashboards?)"
    r"|(?:model|residual|diagnostic)[\s_-]*(?:reports?|dashboards?)"
    r"|(?:数据|统计|模型|分析)?质量(?:分析|评估|检验|诊断)?(?:报告|报表|看板)"
    r"|(?:VIF|方差膨胀(?:因子)?|相关性|残差|模型诊断|统计检验)(?:分析|检验|诊断)?(?:报告|报表|看板)",
    re.IGNORECASE,
)
_EN_BI_REPORT_RE = re.compile(
    r"\b(?:sales|business|operating|operation|management|executive|performance|"
    r"financial|finance|revenue|profit|kpi|bi)[\s_-]+reports?\b",
    re.IGNORECASE,
)
_EN_DASHBOARD_RE = re.compile(r"(?<![A-Za-z])dashboards?(?![A-Za-z])", re.IGNORECASE)
_ZH_BI_REPORT_RE = re.compile(
    r"(?:经营|销售|财务|业绩|管理|执行|业务|运营|BI|商业智能)[\s_-]*(?:分析)?(?:报告|报表)"
)


def has_bi_intent(message: str) -> bool:
    text = (message or "").strip()
    if not text:
        return False
    # Remove diagnostic-report phrases first so e.g. quality_report,
    # vif_report, 数据质量报告 or "解释数据质量报告" never load the BI skill.
    cleaned = _NON_BI_INTENT_RE.sub(" ", text)
    if "看板" in cleaned or "报表" in cleaned or "仪表盘" in cleaned:
        return True
    if _EN_DASHBOARD_RE.search(cleaned):
        return True
    if _EN_BI_REPORT_RE.search(cleaned) or _ZH_BI_REPORT_RE.search(cleaned):
        return True
    # A generic "经营分析" only qualifies when paired with a report/dashboard
    # deliverable (e.g. 经营分析报告); ordinary analysis remains on-demand-free.
    return bool(re.search(r"经营分析.{0,4}(?:报告|看板)", cleaned))


def _apply_nl_overrides(spec: dict[str, Any], message: str, domains: dict[str, list[str]]) -> dict[str, Any]:
    """Deterministic local rules.  Runs on the user's machine with full domain
    access; no text, value or summary leaves the process."""
    out = copy.deepcopy(spec)
    text = message or ""
    lower = text.lower()
    regions = [v for v in domains.get("regions", []) if v and v in text]
    channels = [v for v in domains.get("channels", []) if v and v in text]
    if regions:
        out["filters"]["regions"] = regions[:50]
    if channels:
        out["filters"]["channels"] = channels[:50]
    covered = domains.get("months", [])
    explicit = re.findall(r"(20\d{2})[-/.年]\s*(0?[1-9]|1[0-2])\s*月?", text)
    if explicit:
        year, month = explicit[-1]
        out["filters"]["month"] = f"{int(year):04d}-{int(month):02d}"
    elif any(word in lower for word in ("最新月", "最近一月", "本月", "latest")):
        out["filters"]["month"] = covered[-1] if covered else None
    wanted: list[str] = []
    metric_words = [
        ("net_sales", ("净销售额", "净额", "净销售", "net sales")),
        ("orders", ("订单量", "订单数", "orders")),
        ("avg_order_value", ("客单价", "aov")),
        ("purchasing_customers", ("购买客户数", "客户数", "customers")),
        ("refund_amount", ("退款额", "退款金额", "refunds")),
        ("gross_sales", ("退款前销售额", "gross sales")),
    ]
    for metric_id, words in metric_words:
        if any(word in lower for word in words):
            wanted.append(metric_id)
    if wanted:
        # keep default four first, then requested additions; explicit selection
        # for natural language narrows KPI cards to requested known metrics.
        ordered = [m for m in out["metrics"] if m in wanted] + [m for m in wanted if m not in out["metrics"]]
        out["metrics"] = ordered[:6]
    if any(word in text for word in ("近12", "近 12", "最近12", "去年一年", "12个月", "十二个月")):
        for chart in out["charts"]:
            if chart["type"] == "trend":
                chart["window"] = "last12"
    if "渠道" in text and "区域" not in text:
        for chart in out["charts"]:
            if chart["type"] == "contribution":
                chart["dimension"] = "channel"
    elif "区域" in text and "渠道" not in text and "区域/渠道" not in text:
        for chart in out["charts"]:
            if chart["type"] == "contribution":
                chart["dimension"] = "region"
    if any(word in text for word in ("以订单量", "订单量趋势")):
        for chart in out["charts"]:
            if chart["type"] == "trend":
                chart["metric"] = "orders"
                chart["title"] = "订单量月度趋势"
    title_match = re.search(r"(?:标题为|看板名为|命名为|叫做)[“\"']?([^”\"'，。]{2,40})", text)
    if title_match:
        out["name"] = title_match.group(1).strip()
    report_match = re.search(r"(?:报告标题为|报告名为|报告命名为)[“\"']?([^”\"'，。]{2,40})", text)
    if report_match:
        out["report"]["title"] = report_match.group(1).strip()
    return out


def plan_local(
    message: str,
    draft: dict[str, Any],
    domains: dict[str, list[str]],
) -> dict[str, Any]:
    if not has_bi_intent(message):
        return {"intent": False, "skill_loaded": False, "llm_calls": 0, "draft_spec": None}
    proposed = _apply_nl_overrides(draft, message, domains)
    return {"intent": True, "skill_loaded": True, "planner": "local_rules", "llm_calls": 0, "proposed_spec": proposed}


def plan_with_provider(
    provider: Callable[[dict[str, Any]], Any],
    *,
    message: str,
    draft: dict[str, Any],
    allowed_metadata: dict[str, Any],
    skill: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Optional declarative LLM planner boundary with honest usage accounting.

    The provider receives *only* the user message plus allowed metadata (column
    names, semantic roles, coverage); never rows, previews or aggregate values.
    Its output is parsed as JSON and merged only through whitelisted
    assignment keys, then validated by the same validator as manual specs.
    At most two provider attempts are made (one initial + one repair/retry).
    ``llm_calls`` counts completed provider responses; ``provider_attempts``
    counts dispatched invocations.  Only explicit ``ProviderResult.usage`` is
    reported as actual provider usage.  Character/tiktoken numbers are local
    estimates.  Plain provider strings/dicts retain legacy behaviour and are
    recorded with ``actual=False``.
    """
    if not isinstance(message, str) or not message.strip():
        raise _err("invalid_request", "请描述看板需求")
    calls = 0
    attempts = 0
    error: BIError | None = None
    proposed: Any = None
    request_texts: list[str] = []
    output_texts: list[str] = []
    completed_usages: list[dict[str, Any] | None] = []
    component_attempts: list[list[tuple[str, str]]] = []
    repair_info: dict[str, str] | None = None
    for _attempt in range(2):
        # Controlled chat input: base system + Digest + Skill contract +
        # optional repair note + the user message.  The Digest contains only
        # allowed metadata and declarative defaults, never data rows or
        # aggregate values.  The only adapter is an injected callable: no
        # network client, credentials, or bound tools exist here.
        digest = {
            "metadata": allowed_metadata,
            "draft": {
                "metrics": draft["metrics"],
                "charts": draft["charts"],
                "layout": draft["layout"],
                "filters": draft["filters"],
                "name": draft["name"],
                "report_title": draft["report"]["title"],
            },
            "constraints": [
                "只返回JSON对象，不得包含代码、SQL、脚本或HTML",
                "只能使用 metadata.metrics 中的指标ID与 metadata.charts 中的组件类型",
                "只能输出 name/metrics/charts/layout/filters/report_title 的受控修改",
            ],
        }
        digest_text = json.dumps(digest, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        messages: list[dict[str, str]] = [
            {"role": "system", "content": PROVIDER_BASE_SYSTEM},
            {"role": "system", "content": "受控 Digest（仅允许的元数据与声明式默认值）：\n" + digest_text},
        ]
        components: list[tuple[str, str]] = [
            ("base_system", PROVIDER_BASE_SYSTEM),
            ("digest", digest_text),
        ]
        if isinstance(skill, dict):
            # The skill is materialised only after an explicit BI intent was
            # matched.  It is an internal instruction/contract and contains no
            # data values or hidden columns.
            skill_text = (
                str(skill.get("system_prompt") or "")
                + "\n\nOUTPUT_CONTRACT（仅声明式 JSON 补丁）：\n"
                + json.dumps(skill.get("output_contract") or {}, ensure_ascii=False, sort_keys=True)
            )
            messages.append({"role": "system", "content": skill_text})
            components.append(("skill", skill_text))
        if error is not None:
            # A single controlled repair hint accompanies the second attempt.
            # It contains only the stable error code and public message; no
            # provider exception text, rows, aggregates or hidden fields.
            repair_info = {"code": error.code, "message": error.message}
            repair_text = (
                "上一次声明式输出未通过校验；只返回允许的 JSON 对象，不要代码、SQL、脚本或 HTML。"
                + json.dumps(repair_info, ensure_ascii=False, sort_keys=True)
            )
            messages.append({"role": "system", "content": repair_text})
            components.append(("repair", repair_text))
        messages.append({"role": "user", "content": message})
        components.append(("user_message", message))
        request = {
            "model": "injected_provider",
            "messages": messages,
            "tools": [],
            "max_tokens": PROVIDER_MAX_TOKENS,
        }
        if repair_info is not None:
            request["repair"] = dict(repair_info)
        component_attempts.append(components)
        request_text = json.dumps(request, ensure_ascii=False, sort_keys=True, default=str)
        request_texts.append(request_text)
        attempts += 1
        try:
            returned = provider(request)
        except Exception as exc:  # transport/runtime failure: at most one retry
            output_texts.append("")
            error = _err(
                "planner_provider_error",
                f"规划服务调用失败（{type(exc).__name__}），未生成规格",
            )
            continue
        calls += 1
        if isinstance(returned, ProviderResult):
            raw = returned.output
            reported = returned.usage
        else:
            raw = returned
            reported = None
        completed_usages.append(reported if isinstance(reported, dict) else None)
        if isinstance(raw, str):
            output_texts.append(raw)
        else:
            try:
                output_texts.append(json.dumps(raw, ensure_ascii=False, sort_keys=True, default=str))
            except Exception:
                output_texts.append("")
        try:
            if isinstance(raw, str):
                raw = json.loads(raw)
            if not isinstance(raw, dict):
                raise _err("planner_output_invalid", "规划输出必须是 JSON 对象")
            extra = sorted(set(raw) - _ASSIGNMENT_KEYS - {"report_title"})
            if extra:
                raise _err("planner_output_invalid", "规划输出包含未允许字段", fields=extra)
            candidate = copy.deepcopy(draft)
            if "name" in raw:
                candidate["name"] = raw["name"]
            if "metrics" in raw:
                candidate["metrics"] = raw["metrics"]
            if "charts" in raw:
                candidate["charts"] = raw["charts"]
            if "layout" in raw:
                candidate["layout"] = raw["layout"]
            if "filters" in raw:
                if not isinstance(raw["filters"], dict) or set(raw["filters"]) - FILTER_KEYS:
                    raise _err("planner_output_invalid", "筛选输出非法")
                candidate["filters"].update(raw["filters"])
            if "report_title" in raw:
                candidate["report"]["title"] = raw["report_title"]
            if "currency_assumption" in raw:
                value = raw["currency_assumption"]
                if not isinstance(value, str) or not value.strip() or len(value.strip()) > 12:
                    raise _err("planner_output_invalid", "currency_assumption 非法")
                candidate["currency_assumption"] = value.strip().upper()
            proposed = candidate
            error = None
            break
        except BIError as exc:
            error = exc
        except (ValueError, TypeError) as exc:
            error = _err("planner_output_invalid", f"规划输出不是合法 JSON：{exc}")
    aggregate = aggregate_reported(completed_usages)
    char_proxy, tiktoken_proxy = estimate_proxies(request_texts, output_texts)
    output_char_proxy, output_tiktoken_proxy = estimate_proxies([], output_texts)
    provider_contract = {
        "contract_version": "bi-provider-contract/1",
        "adapter": "injected_callable",
        "real_provider_client": False,
        "verification_status": "local_contract_proxy_only; real provider billing and tokenizer usage unverified",
        "model": "injected_provider",
        "request_shape": "chat_messages",
        "tools": [],
        "bound_tool_names": [],
        "tool_calls": 0,
        "max_tokens": PROVIDER_MAX_TOKENS,
        "max_tokens_limit": 2048,
        "input_components_proxy": estimate_component_proxies(component_attempts),
        "output_spec_proxy": {
            "proxy_version": "bi-output-spec/1",
            "estimated": True,
            "is_provider_usage": False,
            "char_proxy": output_char_proxy,
            "tiktoken_proxy": output_tiktoken_proxy,
        },
    }
    usage_complete = bool(
        aggregate["usage_complete"] and calls > 0 and attempts == calls
    )
    usage = make_usage(
        "nl_plan",
        llm_calls=calls,
        provider_attempts=attempts,
        actual=bool(aggregate["actual"]),
        input_tokens=aggregate["input_tokens"],
        output_tokens=aggregate["output_tokens"],
        total_tokens=aggregate["total_tokens"],
        char_proxy=char_proxy,
        tiktoken_proxy=tiktoken_proxy,
        cache={"hit": False, "kind": "planner_response"},
        data_version=draft.get("data_version"),
        spec_version=SPEC_SCHEMA_VERSION,
        semantics_version=SEMANTICS_VERSION,
        model="injected_provider" if attempts else None,
        recipient="model_provider:injected",
        usage_complete=usage_complete,
        usage_reported_calls=int(aggregate["usage_reported_calls"]),
        provider_usage=aggregate["provider_usage"],
    )
    usage["provider_contract"] = provider_contract
    if error is not None or proposed is None:
        details: dict[str, Any] = {
            "llm_calls": calls,
            "provider_attempts": attempts,
            "usage": usage,
        }
        details.update(usage_fields(usage))
        raise BIError(
            error.code if error else "planner_output_invalid",
            error.message if error else "规划失败",
            details=details,
        )
    return {
        "intent": True,
        "skill_loaded": True,
        "planner": "injected_provider",
        "llm_calls": calls,
        "provider_attempts": attempts,
        "usage": usage,
        "bound_tool_names": [],
        "tool_calls": 0,
        "proposed_spec": proposed,
    }
