"""Disclosure levels shared by settings, brokers and the consent engine.

L0/L1/L2 are the standing, user-configured ceiling for routine analysis.
L3/L4 are never settings: they exist only as short-lived, server-issued grants
after an explicit decision on an exact preview.
"""
from __future__ import annotations

BASE_LEVELS = ("L0", "L1", "L2")
CONSENT_LEVELS = ("L3", "L4")
ALL_LEVELS = BASE_LEVELS + CONSENT_LEVELS

LEVEL_LABELS = {
    "L0": "基础结构",
    "L1": "字段语义与受控画像",
    "L2": "精确统计摘要",
    "L3": "类别原文与脱敏样本（逐次授权）",
    "L4": "指定范围原始值（逐次授权）",
}

_LEGACY_TO_BASE = {"schema": "L0", "strict": "L1", "aggregate": "L2"}


def normalize_base_level(value: object) -> str:
    text = str(value or "").strip()
    if text in BASE_LEVELS:
        return text
    # Missing/unrecognised persisted input fails closed at the least
    # permissive standing tier, never silently to a more revealing one.
    return _LEGACY_TO_BASE.get(text, "L0")


def normalize_request_level(value: object) -> str:
    text = str(value or "").strip().upper()
    if text == "L3":
        return "L3"
    if text == "L4":
        return "L4"
    raise ValueError("只有 L3 或 L4 可以发起额外披露申请；L0-L2 由全局披露档位控制")
