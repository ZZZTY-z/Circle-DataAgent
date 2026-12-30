"""Declarative metric and semantic-role registries.

This is the *only* place where business vocabulary lives.  The execution
engine receives canonical roles through the spec's field_map, so a renamed
source schema is handled by remapping roles instead of changing code.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

SEMANTICS_VERSION = "bi-sem-1.0"
SPEC_SCHEMA_VERSION = "bi-spec/1"
NARRATIVE_VERSION = "local-template-1"
CACHE_KEY_VERSION = "bi-cache-key/1"
REPORT_TEMPLATE_VERSION = "a4-report-1"

# Semantic roles.  Required roles must be mapped before execution; currency is
# optional but then an explicit currency assumption is required.
ROLES: dict[str, dict[str, Any]] = {
    "order_id": {"label": "订单号", "required": True, "kind": "identifier"},
    "customer_id": {"label": "客户标识", "required": True, "kind": "identifier"},
    "order_date": {"label": "订单日期", "required": True, "kind": "date"},
    "region": {"label": "区域", "required": True, "kind": "category"},
    "channel": {"label": "渠道", "required": True, "kind": "category"},
    "status": {"label": "订单状态", "required": True, "kind": "category"},
    "amount": {"label": "明细金额", "required": True, "kind": "number"},
    "refund": {"label": "对应退款额", "required": True, "kind": "number"},
    "currency": {"label": "币种", "required": False, "kind": "category"},
}

# Default alias table for the supplied semantic model (synthetic retail
# order-line template).  Aliases are matched case-insensitively after removing
# whitespace/underscores; exact canonical names always rank first.
ROLE_ALIASES: dict[str, list[str]] = {
    "order_id": ["order_id", "orderid", "订单号", "订单编号", "单号", "oid"],
    "customer_id": ["customer_id", "customerid", "客户标识", "客户编号", "客户id", "cid", "member_id", "会员ID", "会员编号"],
    "order_date": ["order_date", "orderdate", "订单日期", "下单日期", "日期", "dt", "odate", "交易日期"],
    "region": ["region", "区域", "大区", "地区", "zone", "area"],
    "channel": ["channel", "渠道", "销售渠道", "chan"],
    "status": ["status", "订单状态", "状态", "order_status", "stat"],
    "amount": ["amount", "明细金额", "订单金额", "金额", "amt", "line_amount", "gmv"],
    "refund": ["refund", "对应退款额", "退款额", "退款金额", "refund_amount", "rfnd"],
    "currency": ["currency", "币种", "货币", "curr", "ccy"],
}

# Canonical order-status families used by the semantic model.  "cancelled"
# rows are excluded as whole rows; every other recognised row is effective.
STATUS_FAMILIES: dict[str, list[str]] = {
    "cancelled": ["已取消", "取消", "已撤单", "cancelled", "canceled", "cancel", "void"],
    "effective": [
        "已完成", "完成", "有效", "已支付", "已退款", "部分退款", "全额退款", "正常",
        "completed", "complete", "effective", "paid", "refunded", "partially_refunded",
        "partially-refunded", "closed", "ok",
    ],
}

assert set(ROLE_ALIASES) == set(ROLES)

METRICS: dict[str, dict[str, Any]] = {
    "net_sales": {
        "name": "净销售额",
        "unit": "元",
        "kind": "currency",
        "additive": True,
        "formula": "有效明细金额之和 − 对应退款额之和（已取消整行剔除；退款随原订单归期）",
        "missing": "单行金额或退款额为空时该分量不计入求和并标记为部分数据（partial），部分数据期间不计增长率；对比期基期为零或为负返回 nonpositive_base，对比期在数据首末观测月构成的日历跨度之外返回 no_base；窗内未观测月份按空切片真实零处理、可作为基期，窗外未观测月份为缺数据（missing_data），有有效记录但汇总为零也是真实零",
    },
    "orders": {
        "name": "订单量",
        "unit": "单",
        "kind": "integer",
        "additive": False,
        "formula": "有效订单号去重计数（全额退款订单仍计入）",
        "missing": "订单号为空的明细不参与去重并标记为部分数据（partial），部分数据期间不计增长率；对比期基期为零或为负返回 nonpositive_base，对比期在数据首末观测月构成的日历跨度之外返回 no_base；窗内未观测月份按空切片真实零处理、可作为基期，窗外未观测月份为缺数据（missing_data），有效记录计数为零也是真实零",
    },
    "avg_order_value": {
        "name": "客单价",
        "unit": "元/单",
        "kind": "currency",
        "additive": False,
        "formula": "净销售额 ÷ 去重订单量（全额退款订单计入分母，会稀释客单价）",
        "missing": "分母为 0 时标记不可比（zero_denominator），原因文字区分期间：本期零订单时明确为本期零订单；本期高于零而对比期零订单时明确为对比期零订单；两期均零订单时同时说明两期。分子或分母部分缺失时为部分数据（partial），部分数据期间不计增长率；对比期为非正数返回 nonpositive_base；对比期在数据首末观测月构成的日历跨度之外返回 no_base（优先于本期零分母解释）；窗内未观测月份按空切片真实零处理（本月客单价仍因零分母不可比）、可作为基期，窗外未观测月份为缺数据（missing_data），有有效记录但汇总为零也是真实零",
    },
    "purchasing_customers": {
        "name": "购买客户数",
        "unit": "人",
        "kind": "integer",
        "additive": False,
        "formula": "有效客户标识去重计数（全额退款订单的客户仍计入）",
        "missing": "客户标识为空的明细不参与去重并标记为部分数据（partial），部分数据期间不计增长率；对比期基期为零或为负返回 nonpositive_base，对比期在数据首末观测月构成的日历跨度之外返回 no_base；窗内未观测月份按空切片真实零处理、可作为基期，窗外未观测月份为缺数据（missing_data），有效记录计数为零也是真实零",
    },
    "refund_amount": {
        "name": "退款额",
        "unit": "元",
        "kind": "currency",
        "additive": True,
        "formula": "有效明细行的对应退款额之和（已取消整行剔除）",
        "missing": "退款额为空的行不计入求和并标记为部分数据（partial），部分数据期间不计增长率；对比期基期为零或为负返回 nonpositive_base，对比期在数据首末观测月构成的日历跨度之外返回 no_base；窗内未观测月份按空切片真实零处理、可作为基期，窗外未观测月份为缺数据（missing_data），有有效记录但汇总为零也是真实零",
    },
    "gross_sales": {
        "name": "退款前销售额",
        "unit": "元",
        "kind": "currency",
        "additive": True,
        "formula": "有效明细行的明细金额之和（未扣除退款）",
        "missing": "金额为空的行不计入求和并标记为部分数据（partial），部分数据期间不计增长率；对比期基期为零或为负返回 nonpositive_base，对比期在数据首末观测月构成的日历跨度之外返回 no_base；窗内未观测月份按空切片真实零处理、可作为基期，窗外未观测月份为缺数据（missing_data），有有效记录但汇总为零也是真实零",
    },
}

METRICS_REGISTRY_SHA256 = hashlib.sha256(
    json.dumps({"metrics": METRICS, "roles": ROLES, "status": STATUS_FAMILIES}, ensure_ascii=False, sort_keys=True).encode("utf-8")
).hexdigest()


def normalize_alias(value: str) -> str:
    return "".join(str(value).strip().lower().split()).replace("_", "").replace("-", "")


def suggest_roles(columns: list[str]) -> dict[str, dict[str, Any]]:
    """Map canonical roles to columns by exact name, then alias, then type hint."""
    normalized = {column: normalize_alias(column) for column in columns}
    mapping: dict[str, str | None] = {}
    used: set[str] = set()
    candidates: dict[str, list[str]] = {role: [] for role in ROLES}
    for role, aliases in ROLE_ALIASES.items():
        alias_norm = [normalize_alias(alias) for alias in aliases]
        ranked: list[str] = []
        for column in columns:
            norm = normalized[column]
            if norm == alias_norm[0] or column == role:
                ranked.insert(0, column)
            elif norm in alias_norm:
                ranked.append(column)
        # de-duplicate while keeping order
        ranked = list(dict.fromkeys(ranked))
        candidates[role] = ranked
        chosen = next((column for column in ranked if column not in used), None)
        mapping[role] = chosen
        if chosen is not None:
            used.add(chosen)
    roles: dict[str, dict[str, Any]] = {}
    for role, meta in ROLES.items():
        mapped = mapping[role]
        usable = [column for column in columns if column not in used]
        if mapped is not None:
            usable = [mapped] + usable
        roles[role] = {
            "label": meta["label"],
            "required": meta["required"],
            "kind": meta["kind"],
            "mapped": mapped,
            "candidates": usable,
            "detected_candidates": candidates[role],
        }
    return roles
