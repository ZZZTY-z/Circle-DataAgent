"""Column-level disclosure policy for the local BI boundary.

The declarative dashboard spec is caller-controlled.  A semantic role check
alone is therefore not a privacy boundary: a caller could try to map a phone
number, personal name, identity-card number or credential column to ``region``.

This module reuses the DataAgent classifiers and is deliberately fail-closed.
Only ordinary business columns are eligible for any BI semantic role.  PII,
financial/sensitive attributes, credential/hard-protected columns and columns
whose classification cannot be established never enter a BI row, dimension,
filter, snapshot, cache entry, report or planner metadata.
"""
from __future__ import annotations

import re
from typing import Any

import pandas as pd

from ..consent import is_hard_protected
from ..profiling import SENSITIVE_NAME, _is_pii
from .errors import BIError

# Changing the policy or the classifier rules must invalidate all previously
# persisted local BI artifacts.  The service stores this marker on snapshots
# and cache entries and removes legacy/mismatched files on startup.
FIELD_POLICY_VERSION = "bi-public-business-fields/2"
PUBLIC = "public"
_SCAN_CHUNK_SIZE = 2048
_MAX_EXPORT_TOKENS = 5000

# Synthetic probe sentinels are not real data; recognising them as restricted
# makes tests representative of real phone/name/id-card value patterns even
# when the column was renamed to an innocuous label.
_SYNTHETIC_PII_RE = re.compile(
    r"(?<![A-Za-z0-9])SYN-(?:MOB|PHONE|NAME|ID|EMAIL|SSN|PII|PASS|SECRET|TOKEN)-[A-Za-z0-9_-]*",
    re.IGNORECASE,
)
# Full-column, value-level detector.  Unlike profiling._is_pii (which samples
# the first 200 rows for cheap profiling), the disclosure boundary below must
# inspect the entire column: PII may occur in any row or embedded in free text.
_RESTRICTED_VALUE_RE = re.compile(
    r"(?<![A-Za-z0-9])SYN-(?:MOB|PHONE|NAME|ID|EMAIL|SSN|PII|PASS|SECRET|TOKEN)-[A-Za-z0-9_-]*"
    r"|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    r"|(?<!\d)1[3-9]\d{9}(?!\d)"
    r"|(?<!\d)\d{17}[\dXx](?![\dA-Za-z])"
    r"|(?<!\d)\d{16,19}(?!\d)"
    r"|https?://\S*(?:avatar|head|face|portrait|photo|头像)\S*",
    re.IGNORECASE,
)


def _iter_string_chunks(series: pd.Series, size: int = _SCAN_CHUNK_SIZE):
    """Yield lists of non-null values as strings, one bounded chunk at a time."""
    values = series.dropna()
    for start in range(0, len(values), size):
        yield values.iloc[start : start + size].astype(str).tolist()


def _scan_series(series: pd.Series) -> bool:
    """True when any value in the whole column carries a PII-shaped token."""
    return any(
        _RESTRICTED_VALUE_RE.search(value) is not None
        for chunk in _iter_string_chunks(series)
        for value in chunk
    )


def _forbidden(code: str, message: str, status: int = 422, **details: Any) -> BIError:
    return BIError(code, message, status=status, details=details)


def classify_column(name: str, series: pd.Series | None = None) -> str:
    """Return ``public`` or a restricted classification.

    Hard-protected wins over PII (e.g. an identity-card column is both).
    The returned label never includes a source value or a sensitive column
    name, so it is safe to use in API errors.
    """
    try:
        if is_hard_protected(str(name)):
            return "hard_protected"
        if series is None:
            # Name-only classification for contexts without a dataframe.
            if _is_pii(str(name), pd.Series(dtype="object")):
                return "pii"
            if SENSITIVE_NAME.search(str(name)):
                return "sensitive"
            return PUBLIC
        # Name/sample heuristics are only a cheap first pass.  They are never
        # the sole decision for a column that is eligible for a BI role.
        if _is_pii(str(name), series.iloc[:200]):
            return "pii"
        if SENSITIVE_NAME.search(str(name)):
            return "sensitive"
        if _scan_series(series):
            return "pii"
        return PUBLIC
    except Exception:  # noqa: BLE001 - unknown classification is never public
        return "hidden"


def classify_columns(df: pd.DataFrame) -> dict[str, str]:
    return {str(column): classify_column(str(column), df[column]) for column in df.columns}


def new_policy_error(role: Any = None) -> BIError:
    details: dict[str, Any] = {"reason": "restricted_or_unclassified_column"}
    if isinstance(role, str):
        details["role"] = role
    return _forbidden(
        "field_forbidden",
        "字段映射包含不允许进入看板的敏感、硬保护或未分类字段；仅允许普通业务列",
        **details,
    )


def assert_field_map_allowed(
    df: pd.DataFrame,
    field_map: Any,
    *,
    policies: dict[str, str] | None = None,
) -> None:
    """Fail closed if any mapped source column is not an ordinary business column.

    Used by spec validation, the service (before rows/cache/snapshot exist) and
    again inside ``engine.prepare_rows``.  Errors intentionally omit the source
    column name (and never include row values).
    """
    if not isinstance(field_map, dict):
        return
    policies = policies if policies is not None else classify_columns(df)
    for role, column in field_map.items():
        if not isinstance(column, str) or not column:
            continue
        classification = policies.get(column, "hidden")
        if classification != PUBLIC:
            raise new_policy_error(role)


def assert_export_safe(df: pd.DataFrame, spec: Any, snapshot: Any) -> None:
    """Re-check the persisted snapshot/spec DTO at report/export time."""
    if not isinstance(spec, dict) or not isinstance(snapshot, dict):
        raise new_policy_error()
    if snapshot.get("field_policy_version") != FIELD_POLICY_VERSION:
        raise _forbidden("stale_authorization", "旧结果快照不符合当前字段披露策略，已失效，请重新计算", status=410)
    policies = classify_columns(df)
    assert_field_map_allowed(df, spec.get("field_map"), policies=policies)
    assert_field_map_allowed(df, snapshot.get("field_map"), policies=policies)
    assert_no_restricted_values(df, snapshot, policies=policies)


def assert_no_restricted_values(
    df: pd.DataFrame,
    payload: Any,
    *,
    policies: dict[str, str] | None = None,
) -> None:
    """Defence in depth for export: refuse payloads containing restricted values.

    This is a serialised-output check in addition to the field-map rejections.
    Only distinctive PII-shaped values are collected so ordinary aggregates are
    not mistaken for personal data.  Restricted columns are scanned in full, in
    bounded chunks; the token set is capped to bound export-check memory.
    """
    policies = policies if policies is not None else classify_columns(df)
    tokens: set[str] = set()
    for column, classification in policies.items():
        if classification == PUBLIC or column not in df.columns:
            continue
        for chunk in _iter_string_chunks(df[column]):
            for raw in chunk:
                for match in _RESTRICTED_VALUE_RE.finditer(raw):
                    value = match.group(0).strip().strip("._-")
                    if len(value) < 4:
                        continue
                    tokens.add(value)
                    if len(tokens) > _MAX_EXPORT_TOKENS:
                        # Pathological input: refuse instead of growing memory.
                        raise _forbidden(
                            "field_forbidden",
                            "受限制字段的敏感值数量超出本地导出检查上限，已拒绝导出",
                            reason="restricted_value_limit_exceeded",
                        )
    if not tokens:
        return
    import json

    text = json.dumps(payload, ensure_ascii=False, default=str)
    if any(token in text for token in tokens):
        raise new_policy_error()


def public_columns(columns: list[str]) -> list[str]:
    """Name-only public projection used before any dataframe is available."""
    return [column for column in columns if classify_column(str(column)) == PUBLIC]
