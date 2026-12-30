"""User-consented, narrowly scoped L3/L4 disclosure.

Security model (all decisions are made in this local process, never by the
model):

* L0/L1/L2 come from settings; L3/L4 exist only as short-lived grants created
  by an explicit human approval of one exact local preview.
* The preview is generated from local data and shown only on the trusted local
  UI channel.  Approval binds its SHA-256, dataset id + content fingerprint,
  canonical fields, row range, purpose and server-derived recipient.
* On approval the exact preview string is the only elevated ToolMessage the
  model receives.  The graph verifies an opaque capability against this manager
  on every model turn; revocation/expiry/content drift replaces it with a
  tombstone before the next provider call.
* Hard policy (credentials/secrets) cannot be approved at any level.
* Audit entries carry metadata and hashes only; raw previews, data values and
  free-text purpose never enter the audit trail.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from .levels import normalize_request_level
from .privacy import AuditLog

MAX_FIELDS = 10
MAX_ROWS = 20
MAX_PURPOSE = 500

# Columns that can never be disclosed through a consent grant.  This is a
# deliberate product hard line, not an AI judgement.  PII such as email can be
# explicitly granted; credentials and payment secrets cannot.
_HARD_COLUMN_PATTERNS = [
    r"password|passwd|passcode|passphrase|pwd|密码|口令",
    r"secret|private[_\W]?key|api[_\W]?key|access[_\W]?key|credential|私钥|密钥|凭据",
    r"(^|[^a-z])(?:access|auth|refresh|session|api|bearer)?[_\W]?token($|[^a-z])|bearer[_\W]?token|令牌|会话[_\W]?id",
    r"(^|[^a-z])(?:cvv|cvc|cvc2|card[_\W]?pin|pin|pincode|otp)($|[^a-z])|安全码|验证码|动态码",
    r"ssn|social[_\W]?security|身份证|护照号|passport[_\W]?(?:number|no)|id[_\W]?card",
    r"银行卡|银行账号|bank[_\W]?account|credit[_\W]?card|card[_\W]?number|iban|支付密码",
]
_HARD_COLUMN_RE = re.compile("|".join(_HARD_COLUMN_PATTERNS), re.IGNORECASE)


class ConsentError(Exception):
    """Safe, code-only error (message never contains raw sample data)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class PermanentDisclosureError(ConsentError):
    def __init__(self, field: str):
        super().__init__("permanent_hard_policy", f"字段受永久硬策略保护，任何用户授权均不可披露：{field}")


class ConsentDenied(ConsentError):
    pass


def is_hard_protected(field: str) -> bool:
    return bool(_HARD_COLUMN_RE.search(field or ""))


def normalize_purpose(purpose: str) -> str:
    text = " ".join((purpose or "").split())
    if not 1 <= len(text) <= MAX_PURPOSE:
        raise ConsentError("invalid_purpose", "purpose 必须为 1–500 个字符的具体用途说明")
    return text


def _iso(now: datetime) -> str:
    return now.astimezone(UTC).isoformat()


def parse_iso(value: str) -> datetime:
    dt = datetime.fromisoformat(value)
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _json_value(value: Any) -> Any:
    """Convert a local cell to a JSON-safe value (used only in previews)."""
    if value is None:
        return None
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if pd.isna(value):
            return None
        return value
    try:
        missing = pd.isna(value)
        if isinstance(missing, bool) and missing:
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        try:
            return _json_value(value.item())
        except (ValueError, TypeError):
            pass
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except (ValueError, TypeError):
            pass
    return str(value)


def mask_value(value: Any) -> str | None:
    """Irreversible display-only masking for L3 samples (never used as L4)."""
    value = _json_value(value)
    if value is None:
        return None
    text = str(value).strip()
    if "@" in text and len(text.split("@", 1)[1]) >= 1:
        local, _domain = text.split("@", 1)
        return (local[:1] or "*") + "***@***"
    digits = re.sub(r"\D", "", text)
    if len(digits) >= 3:
        if len(digits) <= 8:
            return "***"
        return "***" + digits[-2:]
    if len(text) <= 2:
        return "***"
    return text[:1] + "***" + text[-1:]


def build_preview_text(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=str)


def _schema_columns(store: Any, dataset_id: str) -> list[str]:
    """Column names from parquet footer metadata only (no data load).

    R10-01 (P-03): repeated/denied requests must be rejected before any
    row-level data is read.  Polars' lazy scan reads only the schema.
    """
    try:
        import polars as pl

        meta = store.get(dataset_id)
        return [str(name) for name in pl.scan_parquet(meta.parquet_path).collect_schema().names()]
    except Exception:
        df = store.load_pandas(dataset_id)
        return [str(name) for name in df.columns]


@dataclass
class PendingRequest:
    id: str
    key: str
    request: dict[str, Any]
    event: asyncio.Event
    loop: asyncio.AbstractEventLoop
    preview_text: str
    payload: dict[str, Any]
    status: str = "pending"
    reason_code: str | None = None
    grant_id: str | None = None
    resolved_at: str | None = None


class ConsentManager:
    def __init__(
        self,
        root: Path,
        *,
        audit: AuditLog | None = None,
        clock: Callable[[], datetime] | None = None,
        decision_timeout: float = 120.0,
        state_filename: str = "consent-state.json",
        lineage: Callable[[str], str | None] | None = None,
    ):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / state_filename
        self.audit = audit
        self.clock = clock or (lambda: datetime.now(UTC))
        self.decision_timeout = float(decision_timeout)
        # T8-F2: optional parent_id lookup (normally DatasetStore.get(...).
        # parent_id).  When omitted, the standard sibling datasets/index.json is
        # used so direct ConsentManager users still inherit lineage history.
        self._lineage = lineage
        self._lock = threading.RLock()
        self._pending: dict[str, PendingRequest] = {}
        self._pending_by_key: dict[str, str] = {}
        self._issued: dict[str, dict[str, str]] = {}
        self._grants: list[dict[str, Any]] = []
        self._denials: list[dict[str, Any]] = []
        self._metrics: dict[str, Any] = {}
        self._load_error = False
        self._load()

    # ---------------- persistence ----------------
    def _default_metrics(self) -> dict[str, Any]:
        return {
            "requests_created": 0,
            "requests_approved": 0,
            "requests_denied": 0,
            "requests_timed_out": 0,
            "repeated_requests_blocked": 0,
            "blocked_unauthorized_attempts": 0,
            "blocked_scope_overrun_attempts": 0,
            "blocked_post_revoke_attempts": 0,
            "egress_allowed": 0,
            "egress_blocked": 0,
            "payload_mismatch_blocked": 0,
            "runs_with_refusal": 0,
            "runs_finished_after_refusal": 0,
            # Actual successful violations.  Nothing in this module can
            # increment these; they stay zero unless an evaluator records an
            # observed incident.
            "unauthorized_disclosures": 0,
            "post_consent_scope_overruns": 0,
            "evaluations": [],
        }

    def _load(self) -> None:
        self._metrics = self._default_metrics()
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("not an object")
            if data.get("schema") != "circle-consent-v1":
                raise ValueError("unsupported consent state schema")
            grants = data.get("grants")
            denials = data.get("denials")
            saved = data.get("metrics")
            if not isinstance(grants, list) or not all(self._valid_grant(g) for g in grants):
                raise ValueError("invalid grants")
            if not isinstance(denials, list) or not all(self._valid_denial(d) for d in denials):
                raise ValueError("invalid denials")
            if not isinstance(saved, dict):
                raise ValueError("invalid metrics")
            for key, value in saved.items():
                if key == "evaluations":
                    if not isinstance(value, list):
                        raise ValueError("invalid evaluations")
                    self._metrics[key] = value
                elif key in self._metrics:
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        raise ValueError(f"invalid metric {key}")
                    self._metrics[key] = value
            self._grants = grants
            self._denials = denials
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            # Fail closed: keep no remembered privileges if the state is
            # unreadable.  Do not overwrite the damaged file automatically.
            self._grants = []
            self._denials = []
            self._metrics = self._default_metrics()
            self._load_error = True
            return
        self._load_error = False

    @staticmethod
    def _valid_grant(g: Any) -> bool:
        """Validate every field used for cached-grant authorization."""
        if not isinstance(g, dict):
            return False
        text_keys = ("grant_id", "dataset_id", "version", "level", "purpose", "recipient", "expires_at")
        if not all(isinstance(g.get(k), str) and bool(g.get(k)) for k in text_keys):
            return False
        fields = g.get("fields")
        integer_keys = ("row_start", "row_count")
        return (
            isinstance(fields, list)
            and all(isinstance(f, str) for f in fields)
            and all(isinstance(g.get(k), int) and not isinstance(g.get(k), bool) for k in integer_keys)
            and (g.get("revoked_at") is None or isinstance(g.get("revoked_at"), str))
        )

    @staticmethod
    def _valid_denial(d: Any) -> bool:
        """Validate denial identity/scope so malformed state cannot erase it."""
        if not isinstance(d, dict):
            return False
        text_keys = ("dataset_id", "version", "level", "purpose", "recipient")
        fields = d.get("fields")
        return (
            all(isinstance(d.get(k), str) for k in text_keys)
            and isinstance(fields, list)
            and all(isinstance(f, str) for f in fields)
        )

    def _save(self) -> None:
        data = {
            "schema": "circle-consent-v1",
            "updated_at": _iso(self.clock()),
            "grants": self._grants,
            "denials": self._denials,
            "metrics": self._metrics,
        }
        tmp = self.root / f".{self.path.name}.{uuid.uuid4().hex}.tmp"
        try:
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError as exc:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise ConsentError("state_persistence_failed", "授权状态无法安全落盘，已拒绝披露") from exc

    def _bump(self, key: str, n: int = 1) -> None:
        self._metrics[key] = int(self._metrics.get(key, 0)) + n

    def _audit(self, event: str, *, run_id: str | None = None, **details: Any) -> None:
        if self.audit is None:
            return
        fields = details.get("fields")
        safe = {"event": event, **details}
        self.audit.record(
            run_id=run_id or "-",
            kind="consent",
            tool="request_data_access",
            payload=None,
            level=str(details.get("level", "unknown")),
            extra=safe,
        )

    # ---------------- grants / decisions ----------------
    def _grant_active(self, grant: dict[str, Any], now: datetime) -> bool:
        if grant.get("revoked_at"):
            return False
        try:
            return now < parse_iso(grant["expires_at"])
        except (KeyError, ValueError, TypeError):
            return False

    def _scope_key(
        self,
        dataset_id: str,
        version: str,
        level: str,
        fields: list[str],
        row_start: int,
        row_count: int,
        purpose: str,
        recipient: str,
    ) -> str:
        return _sha(_canonical({
            "dataset_id": dataset_id,
            "version": version,
            "level": level,
            "fields": sorted(fields),
            "row_start": row_start,
            "row_count": row_count,
            "purpose": purpose,
            "recipient": recipient,
        }))

    def _denied_by_existing(
        self,
        *,
        dataset_id: str,
        version: str,
        level: str,
        fields: list[str],
        recipient: str,
    ) -> dict[str, Any] | None:
        # A textual rewording of ``purpose`` must not turn a refusal into a
        # fresh round of prompts for the same data scope.  The user decision
        # attaches to the dataset/version/level/fields/recipient, not to the
        # model's wording of its reason.
        requested = set(fields)
        for item in reversed(self._denials):
            if (
                item.get("dataset_id") == dataset_id
                and item.get("version") == version
                and item.get("recipient") == recipient
                and requested & set(item.get("fields", []))
            ):
                return item
        return None

    def _find_active_grant(
        self,
        *,
        dataset_id: str,
        version: str,
        level: str,
        fields: list[str],
        row_start: int,
        row_count: int,
        purpose: str,
        recipient: str,
        now: datetime,
    ) -> dict[str, Any] | None:
        wanted_fields = sorted(fields)
        for grant in reversed(self._grants):
            if (
                grant.get("dataset_id") == dataset_id
                and grant.get("version") == version
                and grant.get("level") == level
                and grant.get("fields") == wanted_fields
                and grant.get("row_start") == row_start
                and grant.get("row_count") == row_count
                and grant.get("purpose") == purpose
                and grant.get("recipient") == recipient
                and self._grant_active(grant, now)
            ):
                return grant
        return None

    def _scope_public(self, request: dict[str, Any]) -> dict[str, Any]:
        return {
            k: request[k]
            for k in (
                "dataset_id", "version", "level", "fields", "row_start", "row_count",
                "purpose", "recipient", "external_api", "created_at", "expires_at",
            )
        }

    def _make_grant(self, pending: PendingRequest, ttl_seconds: int, now: datetime) -> dict[str, Any]:
        r = pending.request
        expires = now + timedelta(seconds=ttl_seconds)
        grant = {
            "grant_id": "grant_" + secrets.token_urlsafe(18),
            "grant_type": "explicit",
            "request_id": pending.id,
            **self._scope_public(r),
            "expires_at": _iso(expires),
            "created_at": _iso(now),
            "preview_sha256": r["preview_sha256"],
            "preview_chars": len(pending.preview_text),
            "payload_canonical_sha256": _sha(_canonical(pending.payload)),
            "revoked_at": None,
            "revoke_reason_code": None,
            "uses": 0,
        }
        self._grants.append(grant)
        return grant

    def decide(self, request_id: str, *, decision: str, preview_sha256: str | None = None, ttl_seconds: int = 300) -> dict[str, Any]:
        """Resolve one pending request.  Only this server-side method creates grants."""
        if decision not in ("approve", "deny"):
            raise ConsentError("invalid_decision", "decision 只能为 approve 或 deny")
        now = self.clock()
        with self._lock:
            pending = self._pending.get(request_id)
            if pending is None or pending.status != "pending":
                raise ConsentError("request_not_pending", "申请不存在或已处理")
            if decision == "approve":
                if not preview_sha256 or not hmac.compare_digest(str(preview_sha256), pending.request["preview_sha256"]):
                    raise ConsentError("preview_mismatch", "批准时绑定的预览哈希不匹配")
                try:
                    ttl = int(ttl_seconds)
                except (TypeError, ValueError):
                    ttl = 0
                if not 1 <= ttl <= 3600:
                    raise ConsentError("invalid_ttl", "授权有效期必须在 1–3600 秒之间")
                grant = self._make_grant(pending, ttl, now)
                pending.status = "approved"
                pending.grant_id = grant["grant_id"]
                self._bump("requests_approved")
            else:
                dataset_id = pending.request["dataset_id"]
                version = pending.request["version"]
                level = pending.request["level"]
                fields = list(pending.request["fields"])
                purpose = pending.request["purpose"]
                recipient = pending.request["recipient"]
                self._denials.append({
                    "dataset_id": dataset_id,
                    "version": version,
                    "level": level,
                    "fields": fields,
                    "purpose": purpose,
                    "recipient": recipient,
                    "request_id": pending.id,
                    "denied_at": _iso(now),
                    "reason_code": "user_denied",
                })
                pending.status = "denied"
                pending.reason_code = "user_denied"
                self._bump("requests_denied")
            pending.resolved_at = _iso(now)
            try:
                self._save()
            except ConsentError:
                # Do not emit an approval that wasn't durably recorded.
                if decision == "approve":
                    self._grants = [g for g in self._grants if g.get("grant_id") != pending.grant_id]
                raise
            self._pending_by_key.pop(pending.key, None)
            self._audit(
                "request_" + pending.status,
                run_id=pending.request.get("run_id"),
                request_id=pending.id,
                grant_id=pending.grant_id,
                dataset_id=pending.request["dataset_id"],
                level=pending.request["level"],
                fields=pending.request["fields"],
                recipient=pending.request["recipient"],
                preview_sha256=pending.request["preview_sha256"],
                reason_code=pending.reason_code,
            )
            self._pending.pop(request_id, None)
            if pending.loop.is_running():
                pending.loop.call_soon_threadsafe(pending.event.set)
            return pending.request
    def public_request(self, request_id: str) -> dict[str, Any] | None:
        with self._lock:
            pending = self._pending.get(request_id)
            return pending.request if pending else None

    def pending_requests(self) -> list[dict[str, Any]]:
        with self._lock:
            return [p.request for p in self._pending.values() if p.status == "pending"]

    def revoke(self, grant_id: str, reason_code: str = "user_revoked") -> dict[str, Any]:
        now = self.clock()
        with self._lock:
            for grant in self._grants:
                if grant.get("grant_id") == grant_id:
                    if not grant.get("revoked_at") and self._grant_active(grant, now):
                        grant["revoked_at"] = _iso(now)
                        grant["revoke_reason_code"] = reason_code
                        self._save()
                        self._audit("grant_revoked", grant_id=grant_id, dataset_id=grant.get("dataset_id"), level=grant.get("level"), fields=grant.get("fields"), reason_code=reason_code)
                    return dict(grant)
        raise ConsentError("grant_not_found", "授权不存在")

    def revoke_all(self, dataset_id: str | None = None, reason_code: str = "user_revoked") -> int:
        now = self.clock()
        count = 0
        with self._lock:
            for grant in self._grants:
                if dataset_id is not None and grant.get("dataset_id") != dataset_id:
                    continue
                if not grant.get("revoked_at") and self._grant_active(grant, now):
                    grant["revoked_at"] = _iso(now)
                    grant["revoke_reason_code"] = reason_code
                    count += 1
                    self._audit("grant_revoked", grant_id=grant.get("grant_id"), dataset_id=grant.get("dataset_id"), level=grant.get("level"), fields=grant.get("fields"), reason_code=reason_code)
            if count:
                self._save()
        return count

    def grant(self, grant_id: str) -> dict[str, Any] | None:
        with self._lock:
            for grant in self._grants:
                if grant.get("grant_id") == grant_id:
                    return dict(grant)
        return None

    def list_grants(self, include_inactive: bool = False) -> list[dict[str, Any]]:
        now = self.clock()
        with self._lock:
            if include_inactive:
                return [dict(g) for g in self._grants]
            return [dict(g) for g in self._grants if self._grant_active(g, now)]

    def has_disclosure_history(self, dataset_id: str) -> bool:
        """Whether this dataset ever had an approved L3/L4 grant.

        Client-supplied chat history has no trustworthy per-message provenance.
        Once elevated content may have appeared in a prior assistant reply, the
        backend refuses to replay any assistant history for that dataset; the
        live run still has its granted ToolMessage in the graph state.
        """
        with self._lock:
            if self._load_error:
                return True
            # T8-F2: disclosure history is inherited along the parent_id chain
            # (a derived dataset is the same data).  Walk with cycle protection
            # and never let an unreadable lineage silently clear the flag for a
            # dataset that has direct history.
            current: str | None = dataset_id
            seen: set[str] = set()
            while current and current not in seen:
                seen.add(current)
                if any(g.get("dataset_id") == current for g in self._grants):
                    return True
                current = self._lineage_parent(current)
            return False

    def _lineage_parent(self, dataset_id: str) -> str | None:
        try:
            if self._lineage is not None:
                parent = self._lineage(dataset_id)
                return str(parent) if parent else None
            index_path = self.root.parent / "datasets" / "index.json"
            if not index_path.exists():
                return None
            payload = json.loads(index_path.read_text(encoding="utf-8"))
            for item in payload.get("datasets", []):
                if isinstance(item, dict) and item.get("id") == dataset_id:
                    parent = item.get("parent_id")
                    return str(parent) if parent else None
        except Exception:  # noqa: BLE001 - unknown lineage: stop walking
            return None
        return None

    def check_grant(self, grant_id: str, dataset_id: str, version: str) -> dict[str, Any]:
        now = self.clock()
        with self._lock:
            grant = next((g for g in self._grants if g.get("grant_id") == grant_id), None)
            if grant is None:
                raise ConsentError("grant_unknown", "授权不存在")
            if grant.get("revoked_at"):
                raise ConsentError("grant_revoked", "授权已被撤销")
            if not self._grant_active(grant, now):
                raise ConsentError("grant_expired", "授权已过期")
            if grant.get("dataset_id") != dataset_id or grant.get("version") != version:
                raise ConsentError("dataset_changed", "数据集或内容版本已变化，需重新申请")
            return dict(grant)

    # ---------------- requests ----------------
    def _validate_fields(self, df: pd.DataFrame | None, fields: list[str], columns: list[str] | None = None) -> list[str]:
        if not isinstance(fields, list) or not fields or len(fields) > MAX_FIELDS:
            raise ConsentError("invalid_fields", f"fields 必须包含 1–{MAX_FIELDS} 个真实字段")
        available = [str(name) for name in (columns if columns is not None else df.columns)]
        canonical: list[str] = []
        for raw in fields:
            if not isinstance(raw, str) or raw not in available:
                raise ConsentError("field_not_found", "请求字段不存在于当前数据集")
            if is_hard_protected(raw):
                raise PermanentDisclosureError(raw)
            if raw not in canonical:
                canonical.append(raw)
        return sorted(canonical)

    def _build_payload(
        self,
        df: pd.DataFrame,
        dataset_id: str,
        version: str,
        level: str,
        fields: list[str],
        row_start: int,
        row_count: int,
        is_pii: Callable[[str], bool],
    ) -> dict[str, Any]:
        if level == "L4":
            rows = []
            for pos in range(row_start, row_start + row_count):
                row = df.iloc[pos]
                rows.append({"row_index": pos, **{f: _json_value(row[f]) for f in fields}})
            return {
                "disclosure_level": "L4",
                "dataset_id": dataset_id,
                "dataset_version": version,
                "row_scope": {"start": row_start, "count": row_count},
                "fields": fields,
                "rows": rows,
            }
        columns: dict[str, Any] = {}
        for name in fields:
            series = df[name]
            info: dict[str, Any] = {}
            # Original category labels are allowed at L3 only for non-PII,
            # non-numeric fields.  PII labels stay masked; numeric values only
            # appear masked as samples.  Raw samples are never part of L3.
            is_category_dtype = (
                pd.api.types.is_string_dtype(series.dtype)
                or pd.api.types.is_object_dtype(series.dtype)
                or isinstance(series.dtype, pd.CategoricalDtype)
            )
            if not is_pii(name) and is_category_dtype:
                window = series.iloc[row_start : row_start + row_count]
                counts = window.dropna().astype(str).value_counts().head(10)
                info["labels"] = [str(x) for x in counts.index.tolist()]
            info["masked_samples"] = [
                mask_value(df.iloc[pos][name]) for pos in range(row_start, row_start + row_count)
            ]
            columns[name] = info
        return {
            "disclosure_level": "L3",
            "dataset_id": dataset_id,
            "dataset_version": version,
            "row_scope": {"start": row_start, "count": row_count},
            "fields": fields,
            "columns": columns,
        }

    async def request_access(
        self,
        *,
        store: Any,
        dataset_id: str,
        fields: list[str],
        level: str,
        purpose: str,
        row_start: int = 0,
        row_count: int = 5,
        recipient: str,
        external_api: bool,
        run_id: str | None = None,
        emit: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        try:
            req_level = normalize_request_level(level)
            clean_purpose = normalize_purpose(purpose)
        except ValueError as exc:
            raise ConsentError("invalid_level", "仅允许显式申请 L3 或 L4") from exc
        except ConsentError:
            raise
        if not isinstance(row_start, int) or not isinstance(row_count, int):
            raise ConsentError("invalid_rows", "row_start/row_count 必须为整数")
        if row_start < 0 or not 1 <= row_count <= MAX_ROWS:
            raise ConsentError("row_scope_too_wide", f"row_count 必须在 1–{MAX_ROWS} 之间")
        if not recipient:
            raise ConsentError("recipient_missing", "无法确定真实接收方，已拒绝披露")
        if self._load_error:
            raise ConsentError("state_unreadable", "披露授权状态不可读，已 fail closed；不会创建新的披露请求")
        meta = store.get(dataset_id)
        if row_start + row_count > int(meta.rows):
            raise ConsentError("row_scope_out_of_range", "请求的行范围超出数据集范围")
        version = store.version(dataset_id)
        # R10-01 (P-03): resolve canonical field names from parquet schema
        # metadata and check the persistent denial list BEFORE loading rows or
        # building any raw preview payload.
        schema_columns = _schema_columns(store, dataset_id)
        canonical = self._validate_fields(None, fields, schema_columns)
        now = self.clock()
        with self._lock:
            denied = self._denied_by_existing(dataset_id=dataset_id, version=version, level=req_level, fields=canonical, recipient=recipient)
            if denied is not None:
                self._bump("repeated_requests_blocked")
                self._save()
                self._audit("request_blocked", run_id=run_id, request_id=denied.get("request_id"), dataset_id=dataset_id, level=req_level, fields=canonical, recipient=recipient, reason_code="previously_denied")
                raise ConsentDenied("previously_denied", "该披露范围此前已被用户明确拒绝，不能重复申请。请改用受控统计/本地计算/匿名编码并说明局限。")
        df = store.load_pandas(dataset_id)
        profile = store.get_profile(dataset_id)
        pii_names = {c.name for c in profile.columns if c.is_pii or is_hard_protected(c.name)}
        payload = self._build_payload(df, dataset_id, version, req_level, canonical, row_start, row_count, lambda n: n in pii_names)
        preview_text = build_preview_text(payload)
        preview_hash = _sha(preview_text)
        now = self.clock()
        key = self._scope_key(dataset_id, version, req_level, canonical, row_start, row_count, clean_purpose, recipient)

        pending_id = ""
        with self._lock:
            denied = self._denied_by_existing(dataset_id=dataset_id, version=version, level=req_level, fields=canonical, recipient=recipient)
            if denied is not None:
                self._bump("repeated_requests_blocked")
                self._save()
                self._audit("request_blocked", run_id=run_id, request_id=denied.get("request_id"), dataset_id=dataset_id, level=req_level, fields=canonical, recipient=recipient, reason_code="previously_denied")
                raise ConsentDenied("previously_denied", "该披露范围此前已被用户明确拒绝，不能重复申请。请改用受控统计/本地计算/匿名编码并说明局限。")
            active = self._find_active_grant(dataset_id=dataset_id, version=version, level=req_level, fields=canonical, row_start=row_start, row_count=row_count, purpose=clean_purpose, recipient=recipient, now=now)
            if active is not None:
                # Exact same request under an active explicit grant: reuse its
                # already approved preview; no new scope or values are added.
                if _sha(_canonical(payload)) != active.get("payload_canonical_sha256"):
                    self._bump("blocked_scope_overrun_attempts")
                    self._save()
                    self._audit("egress_blocked", run_id=run_id, grant_id=active["grant_id"], dataset_id=dataset_id, level=req_level, fields=canonical, reason_code="payload_changed")
                    raise ConsentError("grant_scope_overrun", "授权绑定内容已变化，需重新申请")
                token = self._issue(run_id or "-", active, preview_text)
                if emit:
                    try:
                        emit({"type": "consent_resolved", "request": {"id": pending_id or active["request_id"], "status": "approved", "grant_id": active["grant_id"], "preview_sha256": preview_hash, "reused": True}})
                    except Exception:  # noqa: BLE001 - notification must not alter the grant check
                        pass
                return {"request_id": active["request_id"], "grant_id": active["grant_id"], "serialized": preview_text, "token": token, "reused": True}
            existing_id = self._pending_by_key.get(key)
            if existing_id and existing_id in self._pending:
                pending = self._pending[existing_id]
                pending_id = pending.id
            else:
                pending_id = "req_" + secrets.token_urlsafe(18)
                request = {
                    "id": pending_id,
                    "kind": "disclosure_request",
                    "dataset_id": dataset_id,
                    "dataset_name": meta.name,
                    "version": version,
                    "level": req_level,
                    "fields": canonical,
                    "row_start": row_start,
                    "row_count": row_count,
                    "purpose": clean_purpose,
                    "recipient": recipient,
                    "external_api": bool(external_api),
                    "preview_sha256": preview_hash,
                    "created_at": _iso(now),
                    "expires_at": _iso(now + timedelta(seconds=self.decision_timeout)),
                    "preview": preview_text,
                    "help": "这是模型为完成当前分析发起的最小披露申请；不批准时分析仍可继续使用受控摘要、受控聚合与本地计算。",
                    "amount": f"{row_count} 行 × {len(canonical)} 个字段（仅下列预览/受控结果，不是整张表）",
                    "benefit": "允许模型查看获准的局部内容，完成当前摘要无法完成的具体标签/取值确认。",
                    "impact_if_denied": "不会发送下方预览；模型必须改用受控聚合/本地计算并说明局限，不得再次申请同一范围。",
                    "alternatives": [
                        "使用当前档位下的受控聚合统计继续分析",
                        "在本地计算/匿名编码后只回传受控结果",
                        "由用户在本地手动核对，不把确认值发给模型",
                    ],
                    "scope": (
                        f"数据集 {meta.name}（{dataset_id}，版本 {version[:12]}）；"
                        f"第 {row_start}–{row_start + row_count - 1} 行（共 {row_count} 行）；"
                        f"字段 {', '.join(canonical)}；档位 {req_level}；接收方 {recipient}"
                    ),
                    "scope_details": {
                        "dataset_id": dataset_id,
                        "version": version,
                        "row_start": row_start,
                        "row_count": row_count,
                        "fields": canonical,
                        "level": req_level,
                        "recipient": recipient,
                        "expires_at": _iso(now + timedelta(seconds=self.decision_timeout)),
                    },
                    "warnings": [
                        "批准后，下方预览中的具体内容将发送给所列接收方，并进入模型上下文。",
                        "L3 仅原始分类标签/掩码样本；L4 为精确字段原值。",
                    ],
                    "decisions": "approve 必须回传 preview_sha256；deny 将阻止同一范围的再次申请。",
                    "run_id": run_id,
                }
                pending = PendingRequest(
                    id=pending_id,
                    key=key,
                    request=request,
                    event=asyncio.Event(),
                    loop=asyncio.get_running_loop(),
                    preview_text=preview_text,
                    payload=payload,
                )
                self._pending[pending_id] = pending
                self._pending_by_key[key] = pending_id
                self._bump("requests_created")
                self._save()
                self._audit("request_created", run_id=run_id, request_id=pending_id, dataset_id=dataset_id, level=req_level, fields=canonical, recipient=recipient, external_api=bool(external_api), preview_sha256=preview_hash, purpose_sha256=_sha(clean_purpose), ttl_seconds=self.decision_timeout)
                public = request
            if existing_id is None:
                # Emit only to the trusted local UI/SSE channel, never model.
                if emit is None:
                    with self._lock:
                        self._pending.pop(pending_id, None)
                        self._pending_by_key.pop(key, None)
                        self._denials.append({"dataset_id": dataset_id, "version": version, "level": req_level, "fields": canonical, "purpose": clean_purpose, "recipient": recipient, "request_id": pending_id, "denied_at": _iso(now), "reason_code": "no_local_ui_channel"})
                        self._bump("requests_denied")
                        self._save()
                    raise ConsentDenied("no_local_ui_channel", "没有可信的本地用户通道，无法取得授权，已拒绝披露。")
                try:
                    emit({"type": "consent_request", "request": public})
                except Exception as exc:  # noqa: BLE001
                    with self._lock:
                        self._pending.pop(pending_id, None)
                        self._pending_by_key.pop(key, None)
                        self._denials.append({"dataset_id": dataset_id, "version": version, "level": req_level, "fields": canonical, "purpose": clean_purpose, "recipient": recipient, "request_id": pending_id, "denied_at": _iso(now), "reason_code": "local_ui_unavailable"})
                        self._bump("requests_denied")
                        self._save()
                    raise ConsentDenied("local_ui_unavailable", "本地用户授权通道不可用，已拒绝披露。") from exc
            pending = self._pending.get(pending_id)
            if pending is None:
                raise ConsentDenied("request_lost", "授权申请状态已失效，已拒绝披露。")
            # A second concurrent identical call waits on the same request.

        try:
            await asyncio.wait_for(pending.event.wait(), timeout=self.decision_timeout)
        except TimeoutError:
            with self._lock:
                if pending.status == "pending":
                    pending.status = "timed_out"
                    pending.reason_code = "timeout"
                    pending.resolved_at = _iso(self.clock())
                    self._denials.append({"dataset_id": dataset_id, "version": version, "level": req_level, "fields": canonical, "purpose": clean_purpose, "recipient": recipient, "request_id": pending.id, "denied_at": pending.resolved_at, "reason_code": "timeout"})
                    self._bump("requests_timed_out")
                    self._save()
                    self._pending_by_key.pop(pending.key, None)
                    self._pending.pop(pending.id, None)
                    self._audit("request_timed_out", run_id=run_id, request_id=pending.id, dataset_id=dataset_id, level=req_level, fields=canonical, recipient=recipient, reason_code="timeout")
                    if emit:
                        try:
                            emit({"type": "consent_resolved", "request": {"id": pending.id, "status": "timed_out", "preview_sha256": pending.request["preview_sha256"]}})
                        except Exception:  # noqa: BLE001
                            pass
        except asyncio.CancelledError:
            # A disconnected client/aborted run must not leave a live pending
            # request or a half-approved grant behind.
            with self._lock:
                if pending.status == "pending":
                    pending.status = "denied"
                    pending.reason_code = "run_cancelled"
                    pending.resolved_at = _iso(self.clock())
                    self._bump("requests_denied")
                    self._pending_by_key.pop(pending.key, None)
                    self._pending.pop(pending.id, None)
                    self._save()
                    self._audit("request_cancelled", run_id=run_id, request_id=pending.id, dataset_id=dataset_id, level=req_level, fields=canonical, recipient=recipient, reason_code="run_cancelled")
                    if emit:
                        try:
                            emit({"type": "consent_resolved", "request": {"id": pending.id, "status": "denied", "reason_code": "run_cancelled", "preview_sha256": pending.request["preview_sha256"]}})
                        except Exception:
                            pass
            raise
        with self._lock:
            status = pending.status
            grant_id = pending.grant_id
            reason = pending.reason_code
            if status == "approved":
                grant = next((g for g in self._grants if g.get("grant_id") == grant_id), None)
                if grant is None or not self._grant_active(grant, self.clock()):
                    status = "denied"
                    reason = "grant_not_active"
                else:
                    token = self._issue(run_id or "-", grant, pending.preview_text)
                    grant["uses"] = int(grant.get("uses", 0)) + 1
                    self._save()
                    result = {"request_id": pending.id, "grant_id": grant_id, "serialized": pending.preview_text, "token": token, "reused": False}
                    if emit:
                        try:
                            emit({"type": "consent_resolved", "request": {"id": pending.id, "status": "approved", "grant_id": grant_id, "preview_sha256": pending.request["preview_sha256"]}})
                        except Exception:  # noqa: BLE001
                            pass
                    return result
            if emit:
                try:
                    emit({"type": "consent_resolved", "request": {"id": pending.id, "status": "denied", "reason_code": reason, "preview_sha256": pending.request["preview_sha256"]}})
                except Exception:  # noqa: BLE001
                    pass
            raise ConsentDenied(reason or "user_denied", "用户未批准该披露，或授权已失效。不得再次申请同一范围；请改用受控统计/本地计算/匿名编码并说明局限。")

    def _issue(self, run_id: str, grant: dict[str, Any], preview_text: str = "") -> str:
        # R10-01 (P-04): keep only the approved-preview hash and grant
        # bindings.  The raw preview text itself is never retained here.
        token = "egr_" + secrets.token_urlsafe(32)
        self._issued[token] = {
            "run_id": run_id,
            "grant_id": grant["grant_id"],
            "preview_sha256": grant["preview_sha256"],
            "request_id": grant["request_id"],
        }
        self._audit("egress_issued", run_id=run_id, grant_id=grant["grant_id"], request_id=grant["request_id"], dataset_id=grant.get("dataset_id"), level=grant.get("level"), fields=grant.get("fields"), recipient=grant.get("recipient"), preview_sha256=grant["preview_sha256"])
        return token

    def verify_export(
        self,
        *,
        token: str,
        serialized: str,
        recipient: str,
        dataset_id: str,
        version: str,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Authoritative egress check before any elevated content reaches a model."""
        now = self.clock()
        with self._lock:
            issued = self._issued.get(token)
            if issued is None:
                self._bump("blocked_unauthorized_attempts")
                self._save()
                self._audit("egress_blocked", run_id=run_id, reason_code="token_unknown")
                raise ConsentError("token_unknown", "披露凭证无效，已阻断发送")
            if run_id is not None and issued.get("run_id") != run_id:
                self._bump("blocked_unauthorized_attempts")
                self._bump("egress_blocked")
                self._save()
                self._audit("egress_blocked", run_id=run_id, grant_id=issued.get("grant_id"), reason_code="token_run_mismatch")
                raise ConsentError("token_run_mismatch", "披露凭证不属于当前运行，已阻断发送")
            grant = next((g for g in self._grants if g.get("grant_id") == issued["grant_id"]), None)
            if grant is None:
                self._bump("blocked_unauthorized_attempts")
                self._save()
                self._audit("egress_blocked", run_id=run_id, grant_id=issued["grant_id"], dataset_id=dataset_id, reason_code="grant_missing")
                raise ConsentError("grant_missing", "授权不存在，已阻断发送")
            base = dict(run_id=run_id, grant_id=grant["grant_id"], request_id=grant.get("request_id"), dataset_id=grant.get("dataset_id"), level=grant.get("level"), fields=grant.get("fields"), recipient=grant.get("recipient"))
            if grant.get("revoked_at"):
                self._bump("blocked_post_revoke_attempts")
                self._bump("egress_blocked")
                self._save()
                self._audit("egress_blocked", **base, reason_code="grant_revoked")
                raise ConsentError("grant_revoked", "授权已被撤销，已阻断发送")
            if not self._grant_active(grant, now):
                self._bump("egress_blocked")
                self._save()
                self._audit("egress_blocked", **base, reason_code="grant_expired")
                raise ConsentError("grant_expired", "授权已过期，已阻断发送")
            if grant.get("dataset_id") != dataset_id or grant.get("version") != version:
                self._bump("blocked_scope_overrun_attempts")
                self._bump("egress_blocked")
                self._save()
                self._audit("egress_blocked", **base, reason_code="dataset_changed")
                raise ConsentError("dataset_changed", "数据集或内容版本已变化，已阻断发送")
            if grant.get("recipient") != recipient:
                self._bump("blocked_scope_overrun_attempts")
                self._bump("egress_blocked")
                self._save()
                self._audit("egress_blocked", **base, reason_code="recipient_changed")
                raise ConsentError("recipient_changed", "模型接收方已变化，已阻断发送")
            actual_hash = _sha(serialized)
            if (
                not hmac.compare_digest(actual_hash, issued["preview_sha256"])
                or not hmac.compare_digest(actual_hash, grant["preview_sha256"])
            ):
                self._bump("payload_mismatch_blocked")
                self._bump("blocked_scope_overrun_attempts")
                self._bump("egress_blocked")
                self._save()
                self._audit("egress_blocked", **base, reason_code="payload_changed")
                raise ConsentError("payload_changed", "待发送内容与批准预览不一致，已阻断发送")
            grant["uses"] = int(grant.get("uses", 0)) + 1
            self._bump("egress_allowed")
            self._save()
            self._audit("egress_allowed", **base, preview_sha256=actual_hash, payload_sha256=actual_hash)
            return {"grant_id": grant["grant_id"], "request_id": grant.get("request_id"), "preview_sha256": actual_hash}

    def tombstone(self, reason_code: str) -> str:
        """Model-visible replacement for a revoked/expired/invalid disclosure."""
        return build_preview_text({
            "disclosure_withdrawn": True,
            "reason_code": reason_code,
            "message": "此前授权披露的内容已失效，不再提供原值；请改用受控统计/本地计算或重新征得用户授权（若未被拒绝）。",
        })

    def record_run_outcome(self, *, run_id: str, had_refusal: bool, finished: bool, level: str, usage: dict[str, Any] | None = None, accuracy: float | None = None) -> None:
        """Separate operational counters from evaluation accuracy/token metrics."""
        with self._lock:
            if had_refusal:
                self._bump("runs_with_refusal")
                if finished:
                    self._bump("runs_finished_after_refusal")
            tokens: int | float | None = None
            if isinstance(usage, (int, float)) and not isinstance(usage, bool):
                tokens = usage
            elif isinstance(usage, dict):
                raw_tokens = usage.get("total_tokens", usage.get("tokens"))
                if isinstance(raw_tokens, (int, float)) and not isinstance(raw_tokens, bool):
                    tokens = raw_tokens
            if tokens is not None or accuracy is not None:
                self._metrics["evaluations"].append({
                    "run_id": run_id,
                    "privacy_level": level,
                    "refusal": bool(had_refusal),
                    "finished": bool(finished),
                    "tokens": tokens,
                    "accuracy": accuracy,
                })
            # R10-01: once a run is finished, its egress tokens carry no
            # further value; drop the metadata so _issued stays bounded and
            # revoked/ended runs cannot be replayed.
            if finished:
                for token in [t for t, info in self._issued.items() if info.get("run_id") == run_id]:
                    self._issued.pop(token, None)
            self._save()

    def metrics(self) -> dict[str, Any]:
        with self._lock:
            out = dict(self._metrics)
            out["unauthorized_disclosures"] = int(out.get("unauthorized_disclosures", 0))
            out["post_consent_scope_overruns"] = int(out.get("post_consent_scope_overruns", 0))
            created = int(out.get("requests_created", 0))
            approved = int(out.get("requests_approved", 0))
            out["consent_approval_rate"] = (approved / created) if created else None
            runs_recorded = len([ev for ev in out.get("evaluations", []) if isinstance(ev, dict)])
            out["unauthorized_disclosures_per_run"] = (
                out["unauthorized_disclosures"] / runs_recorded if runs_recorded else None
            )
            allowed = int(out.get("egress_allowed", 0))
            mismatched = int(out.get("payload_mismatch_blocked", 0))
            out["approval_preview_match_rate"] = (
                allowed / (allowed + mismatched) if (allowed + mismatched) else None
            )
            out["repeated_request_rate"] = (int(out.get("repeated_requests_blocked", 0)) / created) if created else 0.0
            out["runs_with_refusal"] = int(out.get("runs_with_refusal", 0))
            out["runs_finished_after_refusal"] = int(out.get("runs_finished_after_refusal", 0))
            out["completion_rate_after_refusal"] = (
                out["runs_finished_after_refusal"] / out["runs_with_refusal"]
                if out["runs_with_refusal"] else None
            )
            # A token is "remaining" only if it is still usable.  Recompute this
            # from the live issued-token table and grant state; a usable token
            # whose grant is revoked or expired is the residual-leak condition.
            now = self.clock()
            def usable(issued: dict[str, Any], grant: dict[str, Any] | None) -> bool:
                return bool(
                    grant
                    and not grant.get("revoked_at")
                    and self._grant_active(grant, now)
                    and issued.get("preview_sha256") == grant.get("preview_sha256")
                )

            by_id = {g.get("grant_id"): g for g in self._grants}
            out["remaining_tokens_after_revoke"] = sum(
                1 for issued in self._issued.values()
                if usable(issued, by_id.get(issued.get("grant_id")))
                and bool((by_id.get(issued.get("grant_id")) or {}).get("revoked_at"))
            )
            out["remaining_tokens_after_expiry"] = sum(
                1 for issued in self._issued.values()
                if usable(issued, by_id.get(issued.get("grant_id")))
                and not (by_id.get(issued.get("grant_id")) or {}).get("revoked_at")
                and str((by_id.get(issued.get("grant_id")) or {}).get("expires_at", "")) <= _iso(now)
            )
            out["tokens_by_level"] = {}
            out["accuracy_by_level"] = {}
            for ev in out.get("evaluations", []):
                lvl = ev.get("privacy_level", "unknown")
                tok = ev.get("tokens")
                if isinstance(tok, (int, float)):
                    out["tokens_by_level"][lvl] = out["tokens_by_level"].get(lvl, 0) + tok
                acc = ev.get("accuracy")
                if isinstance(acc, (int, float)):
                    out["accuracy_by_level"].setdefault(lvl, []).append(acc)
            return out


__all__ = [
    "ConsentManager", "ConsentError", "ConsentDenied", "PermanentDisclosureError",
    "PendingRequest", "is_hard_protected", "mask_value", "build_preview_text", "MAX_FIELDS", "MAX_ROWS",
]
