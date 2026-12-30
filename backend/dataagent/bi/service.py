"""Local BI service: schema/spec validation, authorization-bound cache,
persistent dashboards/snapshots, export boundary and audit trail.

Hard boundaries:
* local view/export (L0–L2) are allowed without model disclosure and are NOT
  suppressed for small cells; outbound/cloud/AI narration are not implemented.
* every cache key binds data version, metric semantics, normalised filters,
  user, authorization fingerprint and recipient.
* revoking authorization advances a persisted epoch: old cache entries are
  purged and never reused, old snapshots are rejected as stale, while a fresh
  local re-authorization + recomputation returns 200 with a new snapshot id.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import threading
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from . import engine
from .errors import BIError
from .field_policy import (
    FIELD_POLICY_VERSION,
    PUBLIC,
    assert_export_safe,
    assert_no_restricted_values,
    classify_columns,
)
from .registry import (
    CACHE_KEY_VERSION,
    METRICS,
    METRICS_REGISTRY_SHA256,
    NARRATIVE_VERSION,
    REPORT_TEMPLATE_VERSION,
    ROLES,
    SEMANTICS_VERSION,
    SPEC_SCHEMA_VERSION,
    suggest_roles,
)
from .spec import (
    build_draft,
    canonical_json,
    confirmation_card,
    execution_fingerprint,
    has_bi_intent,
    plan_local,
    plan_with_provider,
    sha256_hex,
    validate_spec,
)
from .usage import (
    AUDIT_USAGE_KEYS,
    attach_usage,
    local_usage,
    make_usage,
    usage_fields,
)

LOCAL_SCOPES = ("local:view", "local:export")
LOCAL_PRIVACY_LEVELS = {"L0", "L1", "L2"}
ALLOWED_RECIPIENTS = {"local_file"}
LOCAL_EXPORT_RECIPIENTS = {"local_file", "local:export", "local:export:pdf", "local:export:html"}
STAGES = (
    "draft_create", "nl_plan", "create", "open", "filter", "layout", "edit", "preview",
    "save", "refresh", "export_preview", "export_confirm", "open_dashboard",
)
_SAFE_ID = re.compile(r"^[a-z0-9_]{3,64}$")
_SNAPSHOT_ID = re.compile(r"^snap_[0-9a-f]{16,64}$")


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _safe_principal(name: str) -> str:
    return hashlib.sha256(name.encode("utf-8")).hexdigest()[:24]


def _new_stat() -> dict[str, int]:
    return {
        "operations": 0,
        "llm_calls": 0,
        "provider_attempts": 0,
        "actual_llm_calls": 0,
        "unknown_usage_calls": 0,
    }


class _State:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.cache: dict[str, dict[str, Any]] = {}
        self.stats: dict[str, dict[str, int]] = {stage: _new_stat() for stage in STAGES}
        self.cache_hits = 0
        self.cache_misses = 0
        self.snapshots_generated = 0
        # Monotonic generation stamp: even a frozen/coarse clock or a revocation
        # within the same second yields a strictly newer generated_at.
        self.last_generated_at: str | None = None
        self.access_path = self.root / "access_state.json"
        self.access = self._load_json(self.access_path) or {}
        if not isinstance(self.access, dict):
            self.access = {}
        for key in ("_global",):
            self.access.setdefault(key, 0)
        self.audit_path = self.root / "audit.jsonl"
        self._audit_lock = threading.Lock()
        self._purge_legacy_artifacts()

    def _purge_legacy_artifacts(self) -> None:
        """Remove caches/snapshots created before the column disclosure policy.

        Legacy files may contain plaintext PII labels from the reported
        field-remap bypass.  They fail the policy marker and are deleted on
        startup instead of being silently reused.  Dashboards are kept so the
        user can still see them, but opening them re-validates the spec.
        """
        folder = self.root / "cache"
        if folder.exists():
            for path in folder.glob("*.json"):
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    legacy = not isinstance(data, dict) or data.get("field_policy_version") != FIELD_POLICY_VERSION
                except (OSError, ValueError):
                    legacy = True
                if legacy:
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:
                        pass
        principals = self.root / "principals"
        if principals.exists():
            for path in principals.glob("*/snapshots/*.json"):
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    legacy = (
                        not isinstance(data, dict)
                        or data.get("field_policy_version") != FIELD_POLICY_VERSION
                        or not isinstance(data.get("snapshot"), dict)
                        or data["snapshot"].get("field_policy_version") != FIELD_POLICY_VERSION
                    )
                except (OSError, ValueError):
                    legacy = True
                if legacy:
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:
                        pass

    @staticmethod
    def _load_json(path: Path) -> Any:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def save_access(self) -> None:
        _write_json(self.access_path, self.access)

    def cache_path(self, cache_key: str) -> Path:
        folder = self.root / "cache"
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{cache_key}.json"

    def append_audit(self, entry: dict[str, Any]) -> None:
        with self._audit_lock:
            prev = ""
            try:
                if self.audit_path.exists():
                    with self.audit_path.open("r", encoding="utf-8") as fh:
                        for line in fh:
                            if line.strip():
                                try:
                                    prev = str(json.loads(line).get("record_hash") or "")
                                except ValueError:
                                    prev = ""
            except OSError:
                prev = ""
            body = {"ts": utc_now(), "prev_hash": prev, **entry}
            body["record_hash"] = sha256_hex(canonical_json(body))
            with self.audit_path.open("a", encoding="utf-8") as fh:
                fh.write(canonical_json(body) + "\n")
                fh.flush()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=False), encoding="utf-8")
    tmp.replace(path)


def resolve_default_principal(root: Path) -> str:
    env = os.environ.get("DATAAGENT_PRINCIPAL", "").strip()
    if env:
        return env
    path = root / "principal.json"
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(saved, dict) and isinstance(saved.get("principal"), str) and saved["principal"].strip():
            return saved["principal"].strip()
    except (OSError, ValueError):
        pass
    name = "local-owner"
    try:
        _write_json(path, {"principal": name})
    except OSError:
        pass
    return name


class BIService:
    def __init__(
        self,
        store: Any,
        audit: Any = None,
        root: Path | str | None = None,
        *,
        principal: str | None = None,
        privacy_provider: Callable[[], str] | None = None,
        clock: Callable[[], str] | None = None,
        _state: _State | None = None,
    ):
        self.store = store
        self.audit = audit
        if _state is None:
            if root is None:
                raise ValueError("root is required")
            root_path = Path(root)
            _state = _State(root_path)
        self._state = _state
        self.root = _state.root
        self.principal = (principal or resolve_default_principal(self.root)).strip()
        self._privacy_provider = privacy_provider or (lambda: "L0")
        self._clock = clock or utc_now

    # -------- principal / shared-state views --------
    def for_principal(self, principal: str, privacy_provider: Callable[[], str] | None = None) -> BIService:
        if not isinstance(principal, str) or not principal.strip():
            raise ValueError("principal is required")
        return BIService(
            self.store, self.audit, principal=principal.strip(),
            privacy_provider=privacy_provider or self._privacy_provider,
            clock=self._clock, _state=self._state,
        )

    def set_privacy_provider(self, provider: Callable[[], str]) -> None:
        self._privacy_provider = provider

    def reset_stats(self) -> None:
        with self._state.lock:
            self._state.stats = {stage: _new_stat() for stage in STAGES}
            self._state.cache_hits = 0
            self._state.cache_misses = 0
            self._state.snapshots_generated = 0

    def _principal_dir(self) -> Path:
        return self.root / "principals" / _safe_principal(self.principal)

    def _dash_dir(self) -> Path:
        return self._principal_dir() / "dashboards"

    def _snap_dir(self) -> Path:
        return self._principal_dir() / "snapshots"

    # -------- stats / audit --------
    def _record(self, stage: str, llm_calls: int = 0) -> None:
        with self._state.lock:
            if stage not in self._state.stats:
                self._state.stats[stage] = _new_stat()
            self._state.stats[stage]["operations"] += 1
            self._state.stats[stage]["llm_calls"] += int(llm_calls or 0)

    def _accumulate_usage(self, stage: str, usage: dict[str, Any]) -> None:
        """Accumulate honest model-call accounting into the stage ledger."""

        with self._state.lock:
            if stage not in self._state.stats:
                self._state.stats[stage] = _new_stat()
            stat = self._state.stats[stage]
            for key in ("provider_attempts", "actual_llm_calls", "unknown_usage_calls"):
                stat.setdefault(key, 0)
            calls = int(usage.get("llm_calls") or 0)
            stat["llm_calls"] += calls
            stat["provider_attempts"] += int(usage.get("provider_attempts") or 0)
            if usage.get("actual"):
                stat["actual_llm_calls"] += calls
            else:
                stat["unknown_usage_calls"] += calls

    def _usage(
        self,
        op: str,
        *,
        data_version: str | None = None,
        cache: dict[str, Any] | None = None,
        recipient: str = "local:view",
        model: str | None = None,
    ) -> dict[str, Any]:
        return local_usage(
            op,
            data_version=data_version,
            cache=cache if cache is not None else {"hit": None},
            recipient=recipient,
            model=model,
        )

    def _audit(self, event: str, **fields: Any) -> None:
        explicit = fields.pop("usage", None)
        legacy_calls = int(fields.get("llm_calls") or 0)
        if isinstance(explicit, dict) and "char_proxy" in explicit:
            usage = copy.deepcopy(explicit)
        else:
            cache_hit = fields.get("cache_hit")
            cache = {"hit": bool(cache_hit)} if cache_hit is not None else {"hit": None}
            if isinstance(fields.get("cache_key"), str):
                cache["cache_key"] = fields["cache_key"]
            usage = self._usage(
                str(fields.get("op") or fields.get("stage") or event),
                data_version=fields.get("data_version"),
                cache=cache,
                recipient=str(fields.get("recipient") or "local:view"),
                model=fields.get("model"),
            )
            if legacy_calls:
                # Legacy unknown-usage calls must never be relabelled as zero
                # or as actual provider-reported tokens.
                usage = make_usage(
                    str(usage["op"]),
                    llm_calls=legacy_calls,
                    provider_attempts=int(fields.get("provider_attempts") or legacy_calls),
                    actual=False,
                    cache=cache,
                    data_version=fields.get("data_version"),
                    recipient=str(fields.get("recipient") or "local:view"),
                    model=fields.get("model"),
                )
            elif fields.get("provider_attempts"):
                usage["provider_attempts"] = int(fields["provider_attempts"] or 0)
        entry: dict[str, Any] = {
            "event": event,
            "principal": self.principal,
            "llm_calls": int(usage.get("llm_calls") or 0),
        }
        for key in AUDIT_USAGE_KEYS:
            entry[key] = copy.deepcopy(usage.get(key))
        for key, value in fields.items():
            if key == "llm_calls":
                continue
            if key == "spec_version":
                key = "dashboard_spec_version"
            if key in entry or key == "principal" or key == "event":
                # Usage facts win over legacy scalar fields with the same name.
                continue
            entry[key] = value
        entry["usage"] = usage
        self._state.append_audit(entry)

    def audit_entries(self, limit: int = 50, *, scope: str = "self") -> list[dict[str, Any]]:
        """Return audit metadata for this server-side principal only.

        Cross-principal audit is available only through an explicit internal
        administrator scope (``scope="admin"``); no HTTP parameter selects it.
        """
        if scope not in ("self", "admin"):
            raise BIError("invalid_request", "不支持的审计查询范围", status=422)
        self.require_local_access()
        limit = max(1, min(int(limit), 500))
        path = self._state.audit_path
        if not path.exists():
            return []
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        out: list[dict[str, Any]] = []
        for line in reversed(lines):
            if len(out) >= limit:
                break
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if isinstance(entry, dict) and (scope == "admin" or entry.get("principal") == self.principal):
                entry.pop("prev_hash", None)
                out.append(entry)
        out.reverse()
        return out

    def metrics(self) -> dict[str, Any]:
        with self._state.lock:
            stages = copy.deepcopy(self._state.stats)
            hits = self._state.cache_hits
            misses = self._state.cache_misses
            generated = self._state.snapshots_generated
        return {
            "stages": stages,
            "llm_calls": {stage: data["llm_calls"] for stage, data in stages.items()},
            "total_llm_calls": sum(data["llm_calls"] for data in stages.values()),
            "provider_attempts": {stage: data.get("provider_attempts", 0) for stage, data in stages.items()},
            "total_provider_attempts": sum(data.get("provider_attempts", 0) for data in stages.values()),
            "actual_llm_calls": {stage: data.get("actual_llm_calls", 0) for stage, data in stages.items()},
            "total_actual_llm_calls": sum(data.get("actual_llm_calls", 0) for data in stages.values()),
            "unknown_usage_calls": {stage: data.get("unknown_usage_calls", 0) for stage, data in stages.items()},
            "total_unknown_usage_calls": sum(data.get("unknown_usage_calls", 0) for data in stages.values()),
            "token_accounting": {
                "actual_provider_usage_available": any(data.get("actual_llm_calls", 0) > 0 for data in stages.values()),
                "unreported_provider_calls": sum(data.get("unknown_usage_calls", 0) for data in stages.values()),
                "estimated": True,
            },
            "cache": {"hits": hits, "misses": misses, "entries": len(self._state.cache)},
            "snapshots_generated": generated,
            "semantics_version": SEMANTICS_VERSION,
            "local_only": True,
            "outbound_supported": False,
            "ai_narration_supported": False,
            "local_suppression": False,
            "local_min_cell": None,
            "outbound_min_cell": 5,
            "policy": "D-01/D-02: local:view and local:export are unsuppressed for n<5; min_cell>=5 would apply only to AI/cloud egress which is not implemented. Revocation changes authz fingerprint and purges old cache.",
        }

    # -------- authorization --------
    def _privacy(self) -> str:
        try:
            level = str(self._privacy_provider())
        except Exception:  # noqa: BLE001 - fail closed
            return "access_unavailable"
        return level

    def _observe_privacy_level(self, level: str) -> None:
        """Advance a monotonic authorization generation on every level change.

        Merely hashing the *current* level makes L0→L1→L0 return to the old
        fingerprint and resurrects pre-downgrade snapshots.  The provider is a
        callback, so we persist the last level observed per principal and
        advance the generation on any change (up, down or to a denied level).
        """
        with self._state.lock:
            observed = self._state.access.setdefault("_observed_privacy_levels", {})
            if not isinstance(observed, dict):
                observed = {}
                self._state.access["_observed_privacy_levels"] = observed
            previous = observed.get(self.principal)
            if previous is None:
                observed[self.principal] = level
                self._state.save_access()
            elif previous != level:
                observed[self.principal] = level
                self._state.access["_authz_generation"] = int(self._state.access.get("_authz_generation", 0)) + 1
                self._state.save_access()
                # Old cache entries are already unaddressable through the new
                # fingerprint; remove their bytes too (D-02).
                self._purge_cache_locked()

    def require_local_access(self) -> str:
        level = self._privacy()
        self._observe_privacy_level(level)
        if level not in LOCAL_PRIVACY_LEVELS:
            raise BIError("local_access_denied", "当前隐私档位不允许本地 BI 查看，请重新鉴权", status=403)
        return level

    def authz_fingerprint(self, dataset_id: str) -> str:
        level = self.require_local_access()
        with self._state.lock:
            epoch = int(self._state.access.get("_global", 0))
            dataset_epoch = int(self._state.access.get(f"dataset:{dataset_id}", 0))
            authz_generation = int(self._state.access.get("_authz_generation", 0))
        return sha256_hex(canonical_json({
            "authz": "bi-authz/2", "principal": self.principal, "dataset_id": dataset_id,
            "scopes": list(LOCAL_SCOPES), "privacy_level": level, "epoch": epoch,
            "dataset_epoch": dataset_epoch, "authz_generation": authz_generation,
            "field_policy_version": FIELD_POLICY_VERSION,
            "outbound": "disabled", "policy": "local-unsuppressed-v1",
        }))

    def note_revocation(self, dataset_id: str | None = None, reason: str = "user_revoked") -> str:
        """Called when consent is revoked; advances epoch and purges old cache."""
        with self._state.lock:
            if dataset_id:
                key = f"dataset:{dataset_id}"
                self._state.access[key] = int(self._state.access.get(key, 0)) + 1
            else:
                self._state.access["_global"] = int(self._state.access.get("_global", 0)) + 1
            self._state.save_access()
            purged = self._purge_cache_locked(dataset_id)
        self._audit("authorization_revoked", dataset_id=dataset_id, purge_scope=("dataset" if dataset_id else "all"), purged_cache_entries=purged, reason=reason)
        return self.authz_fingerprint(dataset_id) if dataset_id else sha256_hex(canonical_json({"global_epoch": self._state.access["_global"], "principal": self.principal}))

    def _purge_cache_locked(self, dataset_id: str | None = None) -> int:
        removed = 0
        for key in list(self._state.cache):
            entry = self._state.cache[key]
            if dataset_id is None or entry.get("dataset_id") == dataset_id:
                self._state.cache.pop(key, None)
                removed += 1
        folder = self.root / "cache"
        if folder.exists():
            for path in folder.glob("*.json"):
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if not isinstance(data, dict):
                    continue
                if dataset_id is None or data.get("dataset_id") == dataset_id:
                    try:
                        path.unlink(missing_ok=True)
                        removed += 1
                    except OSError:
                        pass
        return removed

    def _purge_dataset_locked(self, dataset_id: str) -> None:
        self._purge_cache_locked(dataset_id)
        principals = self.root / "principals"
        if principals.exists():
            for pdir in principals.iterdir():
                for sub in ("dashboards", "snapshots"):
                    folder = pdir / sub
                    if not folder.exists():
                        continue
                    for path in folder.glob("*.json"):
                        try:
                            data = json.loads(path.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            continue
                        did = (data.get("spec") or {}).get("dataset_id") if isinstance(data, dict) else None
                        if did is None and isinstance(data, dict):
                            did = (data.get("snapshot") or {}).get("dataset_id")
                        if did == dataset_id:
                            try:
                                path.unlink(missing_ok=True)
                            except OSError:
                                pass
        self._state.access.pop(f"dataset:{dataset_id}", None)
        self._state.save_access()

    def purge_dataset(self, dataset_id: str) -> None:
        """Cascade deletion when the local dataset is deleted."""
        with self._state.lock:
            self._purge_dataset_locked(dataset_id)
        self._audit("dataset_purged", dataset_id=dataset_id, llm_calls=0)

    # -------- local data loading / schema --------
    def _load_df(self, dataset_id: str) -> tuple[Any, pd.DataFrame, str]:
        if not isinstance(dataset_id, str) or not dataset_id:
            raise BIError("invalid_request", "dataset_id 非法", status=422)
        try:
            meta = self.store.get(dataset_id)
        except (KeyError, Exception):  # noqa: BLE001
            raise BIError("dataset_not_found", "数据集不存在", status=404)
        try:
            df = pd.read_parquet(meta.parquet_path)
        except Exception as exc:  # noqa: BLE001
            raise BIError("dataset_unreadable", f"无法读取本地数据集：{type(exc).__name__}", status=422)
        version = self.store.version(dataset_id)
        return meta, df, version

    @staticmethod
    def _months_for(df: pd.DataFrame, date_column: Any) -> list[str]:
        if not isinstance(date_column, str) or date_column not in df.columns:
            return []
        parsed = pd.to_datetime(df[date_column], errors="coerce")
        return sorted({stamp.strftime("%Y-%m") for stamp in parsed.dropna()})

    def _schema_meta(self, dataset_id: str) -> dict[str, Any]:
        # Every metadata/planning surface fails closed before reading the frame.
        self.require_local_access()
        meta, df, version = self._load_df(dataset_id)
        all_columns = [str(c) for c in df.columns]
        column_policy = classify_columns(df)
        columns = [column for column in all_columns if column_policy.get(column) == PUBLIC]
        aliases = suggest_roles(columns)
        tentative = {role: aliases[role]["mapped"] for role in ROLES}
        domains = self._domains(df, tentative)
        months = self._months_for(df, tentative.get("order_date"))
        missing_required = [role for role in ROLES if ROLES[role]["required"] and not tentative.get(role)]
        issues = [f"缺少必需语义角色的候选字段：{ROLES[role]['label']}（{role}）" for role in missing_required]
        if tentative.get("order_date") and not months:
            issues.append("订单日期字段没有可解析的日期")
        currency_values: list[str] = []
        if tentative.get("currency"):
            currency_values = sorted({str(v).strip().upper() for v in df[tentative["currency"]].dropna().tolist()})
        return {
            "dataset_id": dataset_id, "dataset_name": meta.name, "data_version": version,
            "df": df, "columns": columns, "column_types": {column: str(df[column].dtype) for column in columns},
            "restricted_count": len(all_columns) - len(columns), "field_policy_version": FIELD_POLICY_VERSION,
            "detected_map": tentative, "detected": aliases, "months": months, "domains": domains,
            "currency_values": currency_values, "ready": not missing_required and bool(months), "issues": issues,
        }

    @staticmethod
    def _domains(df: pd.DataFrame, field_map: dict[str, Any]) -> dict[str, Any]:
        needed = ("order_id", "customer_id", "order_date", "region", "channel", "status", "amount", "refund")
        if any(not isinstance(field_map.get(role), str) or field_map[role] not in df.columns for role in needed):
            return {"months": [], "regions": [], "channels": []}
        partial_map: dict[str, str | None] = {role: field_map.get(role) if isinstance(field_map.get(role), str) and field_map[role] in df.columns else None for role in ROLES}
        rows = engine.prepare_rows(df, partial_map)
        return engine.domains_from_rows(rows)

    def get_schema(self, dataset_id: str) -> dict[str, Any]:
        info = self._schema_meta(dataset_id)
        roles = info["detected"]
        usage = self._usage("schema", data_version=info["data_version"])
        self._audit("schema_read", dataset_id=dataset_id, data_version=info["data_version"], usage=usage)
        return attach_usage({
            "dataset_id": dataset_id, "dataset_name": info["dataset_name"], "data_version": info["data_version"],
            "columns": [{"name": name, "dtype": info["column_types"][name]} for name in info["columns"]],
            "roles": roles, "months": info["months"], "domains": info["domains"],
            "currency": {"values": info["currency_values"], "single": len(info["currency_values"]) == 1},
            "ready": info["ready"], "issues": info["issues"], "semantics_version": SEMANTICS_VERSION,
            "field_policy_version": info["field_policy_version"],
            # Only a count/general note is disclosed; restricted column names
            # and values never enter this response.
            "restricted_columns": {"count": info["restricted_count"], "note": "存在已从候选与字段映射中排除的受限字段"},
            "metrics": [
                {"id": mid, "name": meta["name"], "unit": meta["unit"], "formula": meta["formula"], "missing": meta["missing"], "additive": meta["additive"]}
                for mid, meta in METRICS.items()
            ],
        }, usage)

    def _validate(self, dataset_id: str, raw_spec: Any, *, allow_stale_version: bool = False) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame, str, list[engine.Row]]:
        """Validate a spec twice: structural/type checks then data-domain checks."""
        info = self._schema_meta(dataset_id)
        df, version, columns = info["df"], info["data_version"], info["columns"]
        if isinstance(raw_spec, dict):
            date_col = (raw_spec.get("field_map") or {}).get("order_date") if isinstance(raw_spec.get("field_map"), dict) else None
            observed = self._months_for(df, date_col)
            # Calendar coverage is continuous between the first and last observed
            # month.  A month with zero rows inside that span is missing data, not
            # a genuine zero, and must still be selectable for that distinction.
            # D-04: the validated schema's coverage is the set of actually
            # observed months.  Missing calendar months are never inserted.
            months = observed
        else:
            months = info["months"]
        schema = {"dataset_id": dataset_id, "columns": columns, "df": df, "months": months}
        clean = validate_spec(raw_spec, schema=schema, domains=None, expected_dataset=dataset_id)
        if clean["data_version"] != version and not allow_stale_version:
            raise BIError("data_version_changed", "数据集版本已变化，请先确认刷新后再继续", status=409, details={"current_data_version": version, "spec_data_version": clean["data_version"]})
        rows = engine.prepare_rows(df, clean["field_map"])
        domains = engine.domains_from_rows(rows)
        clean = validate_spec(clean, schema=schema, domains=domains, expected_dataset=dataset_id)
        return clean, schema, df, version, rows

    # -------- draft / natural language planning --------
    def draft(self, dataset_id: str, title: str | None = None) -> dict[str, Any]:
        info = self._schema_meta(dataset_id)
        if not info["ready"]:
            raise BIError("schema_not_ready", "数据集缺少创建看板所需的语义角色或日期", status=422, details={"issues": info["issues"], "roles": info["detected"]})
        draft = build_draft(dataset_id=dataset_id, dataset_name=info["dataset_name"], data_version=info["data_version"], schema={"columns": info["columns"], "months": info["months"]}, now=self._clock(), title=title)
        clean, schema, _df, _version, _rows = self._validate(dataset_id, draft)
        self._record("draft_create")
        usage = self._usage("draft_create", data_version=_version)
        self._audit("draft_created", dataset_id=dataset_id, data_version=_version, usage=usage)
        return attach_usage({
            "draft_spec": clean, "confirmation": confirmation_card(clean, {"months": info["months"]}),
            "stage": "draft_create", "llm_calls": 0, "skill_loaded": False,
        }, usage)

    def nl_plan(self, dataset_id: str, message: str, provider: Callable[[dict[str, Any]], Any] | None = None) -> dict[str, Any]:
        if not isinstance(message, str) or not message.strip() or len(message) > 500:
            raise BIError("invalid_request", "请输入 1–500 字的看板需求", status=422)
        stage = "nl_plan"
        info = self._schema_meta(dataset_id)
        if not info["ready"]:
            raise BIError("schema_not_ready", "数据集缺少创建看板所需的语义角色或日期", status=422, details={"issues": info["issues"], "roles": info["detected"]})
        draft = build_draft(dataset_id=dataset_id, dataset_name=info["dataset_name"], data_version=info["data_version"], schema={"columns": info["columns"], "months": info["months"]}, now=self._clock())
        domains = info["domains"]
        self._record(stage, 0)
        provider_boundary: dict[str, Any] = {}
        if not has_bi_intent(message):
            # Ordinary analysis intent: no provider call, skill not imported or loaded.
            usage = self._usage("nl_plan_skipped", data_version=info["data_version"])
            self._audit("nl_plan_skipped", dataset_id=dataset_id, intent=False, skill_loaded=False, stage=stage, usage=usage)
            return attach_usage({"intent": False, "skill_loaded": False, "planner": "local_rules", "llm_calls": 0, "draft_spec": None, "message": "未识别为看板/报表意图；普通分析不加载 Dashboard Report Skill。"}, usage)
        if provider is None:
            from .skill import load_skill

            skill = load_skill()
            planned = plan_local(message, draft, domains)
            calls = 0
            planner = planned["planner"]
            usage = self._usage("nl_plan", data_version=info["data_version"], model="local_rules")
        else:
            from .skill import load_skill

            # On-demand: the skill is materialised only after BI intent was matched.
            skill = load_skill()
            metadata = {
                "columns": info["columns"], "column_types": info["column_types"], "months": info["months"],
                "restricted_column_count": info["restricted_count"],
                "metrics": {mid: {"name": m["name"], "unit": m["unit"], "formula": m["formula"], "additive": m["additive"]} for mid, m in METRICS.items()},
                "chart_types": ["trend", "contribution", "changes"], "windows": ["coverage", "last12"], "dimensions": ["region", "channel", "both"],
                "semantics_version": SEMANTICS_VERSION, "spec_schema_version": SPEC_SCHEMA_VERSION,
            }
            try:
                planned = plan_with_provider(provider, message=message, draft=draft, allowed_metadata=metadata, skill=skill)
            except BIError as exc:
                # The planner boundary owns exact attempts/completed/token facts
                # even when planning fails; propagate them to ledger and audit.
                attempted = int((exc.details or {}).get("llm_calls", 0))
                usage = (exc.details or {}).get("usage")
                if not isinstance(usage, dict):
                    usage = make_usage(
                        "nl_plan_failed",
                        llm_calls=attempted,
                        provider_attempts=int((exc.details or {}).get("provider_attempts") or attempted),
                        actual=False,
                        data_version=info["data_version"],
                        model="injected_provider",
                        recipient="model_provider:injected",
                    )
                self._accumulate_usage(stage, usage)
                self._audit("nl_plan_failed", dataset_id=dataset_id, intent=True, skill_loaded=True, planner="injected_provider", stage=stage, usage=usage, code=exc.code)
                raise
            calls = int(planned["llm_calls"])
            planner = planned["planner"]
            provider_boundary = {
                "bound_tool_names": list(planned.get("bound_tool_names") or []),
                "tool_calls": int(planned.get("tool_calls") or 0),
            }
            usage = planned.get("usage")
            if not isinstance(usage, dict):
                usage = make_usage(
                    "nl_plan",
                    llm_calls=calls,
                    provider_attempts=int(planned.get("provider_attempts") or calls),
                    actual=False,
                    data_version=info["data_version"],
                    model="injected_provider",
                    recipient="model_provider:injected",
                )
        try:
            clean, schema, _df, version, _rows = self._validate(dataset_id, planned["proposed_spec"])
        except BIError:
            self._accumulate_usage(stage, usage)
            self._audit("nl_plan_failed", dataset_id=dataset_id, intent=True, skill_loaded=True, planner=planner, stage=stage, usage=usage)
            raise
        self._accumulate_usage(stage, usage)
        self._audit("nl_plan_completed", dataset_id=dataset_id, intent=True, skill_loaded=True, planner=planner, stage=stage, usage=usage, data_version=version)
        envelope = {
            "intent": True, "skill_loaded": True, "planner": planner, "llm_calls": calls,
            "draft_spec": clean, "confirmation": confirmation_card(clean, {"months": info["months"]}),
            "stage": stage,
        }
        envelope.update(provider_boundary)
        return attach_usage(envelope, usage)

    # -------- cache key / compute --------
    def cache_axes(self, spec: dict[str, Any], *, recipient: str = "local:view", authz_fingerprint: str | None = None, data_version: str | None = None, filters: dict[str, Any] | None = None) -> dict[str, Any]:
        # `local:export*` is the policy-facing name of the same local-only file
        # channel; it never becomes an outbound/cloud recipient.
        if recipient in LOCAL_EXPORT_RECIPIENTS:
            recipient = "local_file"
        if recipient not in ("local:view", "local_file"):
            raise BIError("outbound_disabled", "仅支持本地查看与本地文件导出，未实现云端/外部接收方", status=403)
        dataset_id = spec.get("dataset_id", "")
        normalized_filters = copy.deepcopy(filters if filters is not None else spec.get("filters") or {"month": None, "regions": [], "channels": []})
        normalized_filters = {
            "month": normalized_filters.get("month") or self._default_month(dataset_id),
            "regions": sorted(normalized_filters.get("regions") or []),
            "channels": sorted(normalized_filters.get("channels") or []),
        }
        return {
            "key_version": CACHE_KEY_VERSION,
            "principal": self.principal,
            "dataset_id": dataset_id,
            "data_version": data_version or spec.get("data_version"),
            "semantics_version": spec.get("semantics_version"),
            "metrics_registry_sha256": METRICS_REGISTRY_SHA256,
            "execution_fingerprint": execution_fingerprint(spec),
            "filters": normalized_filters,
            "filters_hash": sha256_hex(canonical_json(normalized_filters)),
            "authz_fingerprint": authz_fingerprint or self.authz_fingerprint(dataset_id),
            "recipient": recipient,
            "locale": "zh-CN",
            "narrative_version": NARRATIVE_VERSION,
            "report_template_version": REPORT_TEMPLATE_VERSION,
        }

    def _default_month(self, dataset_id: str) -> str | None:
        try:
            meta, df, _version = self._load_df(dataset_id)
        except BIError:
            return None
        for role in ("order_date",):
            column = suggest_roles([str(c) for c in df.columns])[role]["mapped"]
            months = self._months_for(df, column)
            if months:
                return months[-1]
        return None

    @staticmethod
    def _cache_key(axes: dict[str, Any]) -> str:
        return sha256_hex(canonical_json(axes))

    def _cache_lookup(self, key: str, axes: dict[str, Any]) -> dict[str, Any] | None:
        entry = self._state.cache.get(key)
        if entry is None:
            path = self._state.cache_path(key)
            if path.exists():
                try:
                    loaded = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        entry = loaded
                        self._state.cache[key] = loaded
                except (OSError, ValueError):
                    entry = None
        if not entry:
            return None
        if (
            entry.get("cache_key") != key
            or entry.get("principal") != self.principal
            or entry.get("authz_fingerprint") != axes["authz_fingerprint"]
            or entry.get("data_version") != axes["data_version"]
            or entry.get("dataset_id") != axes["dataset_id"]
            or entry.get("field_policy_version") != FIELD_POLICY_VERSION
        ):
            return None
        record = entry.get("record")
        if not isinstance(record, dict) or not isinstance(record.get("snapshot"), dict):
            return None
        if record["snapshot"].get("field_policy_version") != FIELD_POLICY_VERSION:
            return None
        return record

    def _compute(self, spec: dict[str, Any], rows: list[engine.Row], *, version: str, stage: str, audit_event: str = "compute") -> dict[str, Any]:
        effective = copy.deepcopy(spec)
        domains = engine.domains_from_rows(rows)
        if effective["filters"].get("month") is None:
            effective["filters"]["month"] = domains["months"][-1] if domains["months"] else None
        axes = self.cache_axes(effective, recipient="local:view")
        key = self._cache_key(axes)
        with self._state.lock:
            record = self._cache_lookup(key, axes)
            if record is not None:
                self._state.cache_hits += 1
                snapshot = copy.deepcopy(record["snapshot"])
                snapshot["cache"] = {"hit": True, "cache_key": key}
                # Layout is a presentation-only declaration: reuse the computed
                # result while honouring the caller's new tile order.
                snapshot["layout"] = list(effective["layout"])
                snapshot["field_map"] = dict(effective["field_map"])
                self._record(stage)
                self._audit(audit_event, dataset_id=spec["dataset_id"], snapshot_id=snapshot["snapshot_id"], cache_hit=True, cache_key=key, filters_hash=axes["filters_hash"], data_version=version, semantics_version=SEMANTICS_VERSION, authz_fingerprint=axes["authz_fingerprint"], recipient="local:view", stage=stage, llm_calls=0)
                return snapshot
            self._state.cache_misses += 1
            generated_at = self._clock()
            with self._state.lock:
                last = self._state.last_generated_at
                if last:
                    try:
                        previous = datetime.fromisoformat(last.replace("Z", "+00:00"))
                        current = datetime.fromisoformat(generated_at.replace("Z", "+00:00"))
                        if current <= previous:
                            generated_at = (previous + timedelta(seconds=1)).astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
                    except ValueError:
                        generated_at = last
                self._state.last_generated_at = generated_at
            snapshot_id = "snap_" + sha256_hex(canonical_json({"key": key, "generated_at": generated_at, "data_version": version}))[:24]
            result = engine.compute_result(effective, rows)
            snapshot = {
                "snapshot_id": snapshot_id,
                "generated_at": generated_at,
                "frozen": True,
                "dataset_id": spec["dataset_id"],
                "data_version": version,
                "spec_schema_version": SPEC_SCHEMA_VERSION,
                "semantics_version": SEMANTICS_VERSION,
                "report_template_version": REPORT_TEMPLATE_VERSION,
                "field_policy_version": FIELD_POLICY_VERSION,
                "cache_key": key,
                "authz_fingerprint": axes["authz_fingerprint"],
                "owner": self.principal,
                "filters_hash": axes["filters_hash"],
                **result,
                "field_map": dict(effective["field_map"]),
            }
            for trace_row in snapshot["trace"]:
                trace_row["snapshot_id"] = snapshot_id
            snapshot["cache"] = {"hit": False, "cache_key": key}
            record = {"snapshot": snapshot, "spec": effective}
            entry = {
                "cache_key": key, "principal": self.principal, "dataset_id": spec["dataset_id"],
                "data_version": version, "semantics_version": SEMANTICS_VERSION,
                "authz_fingerprint": axes["authz_fingerprint"], "recipient": "local:view",
                "execution_fingerprint": axes["execution_fingerprint"], "filters_hash": axes["filters_hash"],
                "key_version": CACHE_KEY_VERSION, "narrative_version": NARRATIVE_VERSION,
                "field_policy_version": FIELD_POLICY_VERSION,
                "snapshot_id": snapshot_id, "generated_at": generated_at, "record": record,
            }
            self._state.cache[key] = entry
            _write_json(self._state.cache_path(key), entry)
            _write_json(self._snap_dir() / f"{snapshot_id}.json", {"principal": self.principal, "dataset_id": spec["dataset_id"], "authz_fingerprint": axes["authz_fingerprint"], "field_policy_version": FIELD_POLICY_VERSION, "snapshot": snapshot, "spec": effective})
            self._state.snapshots_generated += 1
            self._record(stage)
            self._audit(audit_event, dataset_id=spec["dataset_id"], snapshot_id=snapshot_id, cache_hit=False, cache_key=key, filters_hash=axes["filters_hash"], data_version=version, semantics_version=SEMANTICS_VERSION, authz_fingerprint=axes["authz_fingerprint"], recipient="local:view", stage=stage, llm_calls=0)
            return copy.deepcopy(snapshot)

    # -------- dashboard persistence --------
    def _public_dashboard(self, record: dict[str, Any]) -> dict[str, Any]:
        out = copy.deepcopy(record["spec"])
        out["last_snapshot_id"] = record.get("last_snapshot_id")
        return out

    def _record_path(self, dashboard_id: str) -> Path:
        if not isinstance(dashboard_id, str) or not _SAFE_ID.match(dashboard_id):
            raise BIError("dashboard_not_found", "看板不存在", status=404)
        return self._dash_dir() / f"{dashboard_id}.json"

    def _load_record(self, dashboard_id: str) -> dict[str, Any]:
        path = self._record_path(dashboard_id)
        if not path.exists():
            raise BIError("dashboard_not_found", "看板不存在", status=404)
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise BIError("dashboard_unreadable", "看板保存记录损坏", status=422)
        if not isinstance(record, dict) or record.get("principal") != self.principal:
            # Owner isolation: do not reveal whether another principal's id exists.
            raise BIError("dashboard_not_found", "看板不存在", status=404)
        return record

    def create_dashboard(self, raw_spec: Any, *, stage: str = "create") -> dict[str, Any]:
        self.require_local_access()
        if not isinstance(raw_spec, dict):
            raise BIError("invalid_spec", "规格必须是 JSON 对象")
        dataset_id = raw_spec.get("dataset_id")
        clean, _schema, _df, version, rows = self._validate(dataset_id, raw_spec)
        self._record(stage)
        now = self._clock()
        dashboard_id = "dash_" + uuid.uuid4().hex[:12]
        clean["dashboard_id"] = dashboard_id
        clean["spec_version"] = 1
        clean["created_at"] = now
        clean["updated_at"] = now
        snapshot = self._compute(clean, rows, version=version, stage=stage, audit_event="create_dashboard")
        record = {"dashboard_id": dashboard_id, "principal": self.principal, "spec": clean, "last_snapshot_id": snapshot["snapshot_id"], "created_at": now, "updated_at": now}
        _write_json(self._record_path(dashboard_id), record)
        usage = self._usage(stage, data_version=version, cache=snapshot["cache"])
        self._audit("dashboard_saved", dataset_id=dataset_id, dashboard_id=dashboard_id, spec_version=1, snapshot_id=snapshot["snapshot_id"], data_version=version, usage=usage)
        return attach_usage({"dashboard": self._public_dashboard(record), "snapshot": snapshot, "llm_calls": 0}, usage)

    def list_dashboards(self, dataset_id: str | None = None) -> list[dict[str, Any]]:
        self.require_local_access()
        folder = self._dash_dir()
        if not folder.exists():
            return []
        out: list[dict[str, Any]] = []
        for path in folder.glob("dash_*.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(record, dict) or record.get("principal") != self.principal:
                continue
            spec = record.get("spec") or {}
            if dataset_id and spec.get("dataset_id") != dataset_id:
                continue
            out.append({
                "dashboard_id": record.get("dashboard_id"), "name": spec.get("name"),
                "dataset_id": spec.get("dataset_id"), "data_version": spec.get("data_version"),
                "spec_version": spec.get("spec_version"), "updated_at": record.get("updated_at"),
                "report_title": (spec.get("report") or {}).get("title"),
                "last_snapshot_id": record.get("last_snapshot_id"),
                "grain": spec.get("grain"), "period": (spec.get("filters") or {}).get("month"),
            })
        out.sort(key=lambda item: (item.get("updated_at") or "", item.get("dashboard_id") or ""), reverse=True)
        return out

    def _validated_record_spec(self, record: dict[str, Any]) -> tuple[dict[str, Any], BIError | None]:
        spec = record.get("spec")
        try:
            clean, _schema, _df, _version, _rows = self._validate(spec.get("dataset_id") if isinstance(spec, dict) else None, spec, allow_stale_version=True)
        except BIError as exc:
            if exc.code == "field_forbidden":
                # A pre-policy saved dashboard may contain a restricted column
                # name in its caller-supplied field_map.  It is blocked, and
                # the blocked DTO echoes only non-sensitive identity metadata
                # (never the restricted mapping or values).
                safe = {
                    key: copy.deepcopy(spec[key])
                    for key in ("dataset_id", "name", "semantics_version", "schema_version", "data_version", "spec_version")
                    if isinstance(spec, dict) and key in spec
                }
                safe["field_map"] = {}
                return safe, exc
            if exc.code in ("needs_remap", "field_type_invalid", "multi_currency", "month_unavailable", "unknown_field"):
                return copy.deepcopy(spec) if isinstance(spec, dict) else {}, exc
            raise
        return clean, None

    def open_dashboard(self, dashboard_id: str, *, stage: str = "open_dashboard") -> dict[str, Any]:
        self.require_local_access()
        record = self._load_record(dashboard_id)
        self._record(stage)
        spec, error = self._validated_record_spec(record)
        dashboard = copy.deepcopy(spec) if isinstance(spec, dict) else {}
        dashboard["dashboard_id"] = dashboard_id
        dashboard["last_snapshot_id"] = record.get("last_snapshot_id")
        current_version = self.store.version(spec.get("dataset_id")) if isinstance(spec, dict) and self._dataset_exists(spec.get("dataset_id")) else None
        update_available = bool(error is None and current_version is not None and spec.get("data_version") != current_version)
        validation: dict[str, Any] = {"ok": error is None}
        if error is not None:
            validation.update({"code": error.code, "message": error.message, **error.details})
            usage = self._usage(stage, data_version=current_version or (spec.get("data_version") if isinstance(spec, dict) else None))
            self._audit("dashboard_open_blocked", dataset_id=spec.get("dataset_id") if isinstance(spec, dict) else None, dashboard_id=dashboard_id, code=error.code, usage=usage, stage=stage)
            return attach_usage({"dashboard": dashboard, "current_data_version": current_version, "update_available": False, "validation": validation, "snapshot": None, "snapshot_state": {"valid": False, "reason": error.code}, "llm_calls": 0}, usage)
        snapshot = None
        state: dict[str, Any] = {"valid": False, "reason": "no_snapshot"}
        last_id = record.get("last_snapshot_id")
        # A version change makes every stored result stale: never present the
        # previous snapshot as the current result.  The UI shows a refresh
        # banner and recomputes only after the user explicitly refreshes.
        if update_available:
            state = {"valid": False, "reason": "data_version_changed"}
        elif last_id:
            try:
                stored = self._load_snapshot_verified(last_id)
                # Reopening a verified, persisted snapshot is a cache hit: the
                # frozen result is re-validated (principal/auth/data version)
                # and returned without recomputation.
                snapshot = copy.deepcopy(stored["snapshot"])
                snapshot.setdefault("cache", {})["hit"] = True
                with self._state.lock:
                    self._state.cache_hits += 1
                state = {"valid": True, "reason": None}
            except BIError as exc:
                state = {"valid": False, "reason": exc.code}
        cache = (
            {"hit": True, "kind": "persisted_snapshot", "cache_key": snapshot.get("cache_key")}
            if snapshot is not None
            else {"hit": False, "reason": state.get("reason")}
        )
        usage = self._usage(stage, data_version=current_version, cache=cache)
        self._audit("dashboard_opened", dataset_id=spec.get("dataset_id"), dashboard_id=dashboard_id, snapshot_id=last_id, data_version=current_version, update_available=update_available, snapshot_usable=bool(snapshot), usage=usage, stage=stage)
        return attach_usage({"dashboard": dashboard, "current_data_version": current_version, "update_available": update_available, "validation": validation, "snapshot": snapshot, "snapshot_state": state, "llm_calls": 0}, usage)

    def _dataset_exists(self, dataset_id: Any) -> bool:
        if not isinstance(dataset_id, str):
            return False
        try:
            self.store.get(dataset_id)
            return True
        except Exception:  # noqa: BLE001
            return False

    def preview_dashboard(self, dashboard_id: str, raw_spec: Any, *, stage: str = "filter") -> dict[str, Any]:
        if stage not in ("filter", "layout", "edit", "preview"):
            raise BIError("invalid_request", "不支持的预览阶段", status=422)
        self.require_local_access()
        record = self._load_record(dashboard_id)
        saved = record["spec"]
        if not isinstance(raw_spec, dict):
            raise BIError("invalid_spec", "规格必须是 JSON 对象")
        if raw_spec.get("dashboard_id") not in (None, dashboard_id):
            raise BIError("dashboard_mismatch", "规格与看板 ID 不一致", status=422)
        if raw_spec.get("dataset_id") != saved.get("dataset_id"):
            raise BIError("dataset_mismatch", "不允许在预览时切换数据集", status=422)
        # A caller may explicitly remap to the current data_version while
        # editing after a rename; a stale data_version is still rejected by
        # _validate below with data_version_changed.  No silent upgrade here.
        candidate = copy.deepcopy(raw_spec)
        candidate.pop("last_snapshot_id", None)
        candidate["dashboard_id"] = dashboard_id
        candidate["spec_version"] = saved.get("spec_version", 1)
        candidate["created_at"] = saved.get("created_at")
        candidate["updated_at"] = saved.get("updated_at") or self._clock()
        clean, _schema, _df, version, rows = self._validate(saved["dataset_id"], candidate)
        snapshot = self._compute(clean, rows, version=version, stage=stage)
        usage = self._usage(stage, data_version=version, cache=snapshot["cache"])
        self._audit("dashboard_previewed", dataset_id=saved["dataset_id"], dashboard_id=dashboard_id, snapshot_id=snapshot["snapshot_id"], cache_hit=snapshot["cache"]["hit"], cache_key=snapshot["cache_key"], usage=usage, stage=stage)
        return attach_usage({"spec": clean, "snapshot": snapshot, "llm_calls": 0}, usage)

    def update_dashboard(self, dashboard_id: str, raw_spec: Any, *, stage: str = "save") -> dict[str, Any]:
        if stage not in ("save", "refresh"):
            raise BIError("invalid_request", "不支持的更新阶段", status=422)
        self.require_local_access()
        record = self._load_record(dashboard_id)
        old = record["spec"]
        if not isinstance(raw_spec, dict):
            raise BIError("invalid_spec", "规格必须是 JSON 对象")
        if raw_spec.get("dataset_id") != old.get("dataset_id"):
            raise BIError("dataset_mismatch", "不允许把已保存看板切换到其他数据集", status=422)
        candidate = copy.deepcopy(raw_spec)
        candidate.pop("last_snapshot_id", None)
        candidate["dashboard_id"] = dashboard_id
        candidate["spec_version"] = int(old.get("spec_version", 1)) + 1
        candidate["created_at"] = old.get("created_at") or self._clock()
        candidate["updated_at"] = self._clock()
        clean, _schema, _df, version, rows = self._validate(old["dataset_id"], candidate)
        self._record(stage)
        snapshot = self._compute(clean, rows, version=version, stage=stage, audit_event="refresh_dashboard" if stage == "refresh" else "save_dashboard")
        new_record = {"dashboard_id": dashboard_id, "principal": self.principal, "spec": clean, "last_snapshot_id": snapshot["snapshot_id"], "created_at": record.get("created_at"), "updated_at": clean["updated_at"]}
        _write_json(self._record_path(dashboard_id), new_record)
        usage = self._usage(stage, data_version=version, cache=snapshot["cache"])
        self._audit("dashboard_updated", dataset_id=old["dataset_id"], dashboard_id=dashboard_id, spec_version=clean["spec_version"], old_snapshot_id=record.get("last_snapshot_id"), snapshot_id=snapshot["snapshot_id"], data_version=version, cache_hit=snapshot["cache"]["hit"], cache_key=snapshot["cache_key"], usage=usage, stage=stage)
        return attach_usage({"dashboard": self._public_dashboard(new_record), "snapshot": snapshot, "llm_calls": 0}, usage)

    def delete_dashboard(self, dashboard_id: str) -> None:
        self.require_local_access()
        record = self._load_record(dashboard_id)
        self._record_path(dashboard_id).unlink(missing_ok=True)
        self._audit("dashboard_deleted", dataset_id=(record.get("spec") or {}).get("dataset_id"), dashboard_id=dashboard_id, llm_calls=0)

    # -------- snapshots / export --------
    def _load_snapshot_verified(self, snapshot_id: str) -> dict[str, Any]:
        if not isinstance(snapshot_id, str) or not _SNAPSHOT_ID.match(snapshot_id):
            raise BIError("snapshot_not_found", "结果快照不存在", status=404)
        path = self._snap_dir() / f"{snapshot_id}.json"
        if not path.exists():
            raise BIError("snapshot_not_found", "结果快照不存在", status=404)
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise BIError("snapshot_not_found", "结果快照不存在", status=404)
        if not isinstance(stored, dict) or stored.get("principal") != self.principal:
            raise BIError("snapshot_not_found", "结果快照不存在", status=404)
        snapshot = stored.get("snapshot") or {}
        dataset_id = snapshot.get("dataset_id") or stored.get("dataset_id")
        if (
            stored.get("field_policy_version") != FIELD_POLICY_VERSION
            or not isinstance(snapshot, dict)
            or snapshot.get("field_policy_version") != FIELD_POLICY_VERSION
        ):
            raise BIError("stale_authorization", "字段披露策略已更新，旧快照已失效，请刷新后重新导出", status=410, details={"snapshot_id": snapshot_id, "reason": "field_policy_changed"})
        current = self.authz_fingerprint(dataset_id)
        if snapshot.get("authz_fingerprint") != current or stored.get("authz_fingerprint") != current:
            raise BIError("stale_authorization", "授权已变化，旧快照已失效，请重新鉴权并刷新看板", status=410, details={"snapshot_id": snapshot_id})
        if not dataset_id:
            raise BIError("stale_authorization", "旧快照缺少数据源，已失效", status=410, details={"snapshot_id": snapshot_id, "reason": "dataset_unavailable"})
        try:
            _meta, df, current_version = self._load_df(dataset_id)
        except BIError:
            raise BIError("stale_authorization", "数据源已不可用，旧快照已失效", status=410, details={"snapshot_id": snapshot_id, "reason": "dataset_unavailable"})
        if snapshot.get("data_version") != current_version:
            raise BIError("stale_authorization", "数据集版本已变化，旧快照已失效，请刷新后重新导出", status=410, details={"snapshot_id": snapshot_id, "reason": "data_version_changed"})
        # Snapshot bytes are not trusted merely because they are on disk: the
        # spec's field map and the rendered payload must still comply with the
        # current column policy.  A legacy/tampered snapshot cannot be read
        # back into a response or exported, even if its authz hash is current.
        assert_export_safe(df, stored.get("spec") if isinstance(stored.get("spec"), dict) else {}, snapshot)
        return stored

    def get_snapshot(self, snapshot_id: str) -> dict[str, Any]:
        stored = self._load_snapshot_verified(snapshot_id)
        self._record("open")
        snapshot = stored["snapshot"]
        usage = self._usage("open", data_version=snapshot.get("data_version"), cache={"hit": True, "kind": "persisted_snapshot", "cache_key": snapshot.get("cache_key")})
        self._audit("snapshot_read", dataset_id=snapshot.get("dataset_id"), snapshot_id=snapshot_id, data_version=snapshot.get("data_version"), cache_hit=True, cache_key=snapshot.get("cache_key"), usage=usage)
        return snapshot

    def report(self, snapshot_id: str, *, recipient: Any = "local_file", confirmed: Any = False) -> dict[str, Any]:
        """Preview or confirm a local-only PDF export from a frozen snapshot."""
        if recipient not in LOCAL_EXPORT_RECIPIENTS:
            usage = self._usage("export_rejected", cache={"hit": False, "reason": "outbound_disabled"}, recipient=str(recipient)[:80] or "unknown")
            self._audit("outbound_rejected", snapshot_id=snapshot_id, recipient=str(recipient)[:80], reason="outbound_disabled", usage=usage)
            details = {"usage": usage}
            details.update(usage_fields(usage))
            raise BIError("outbound_disabled", "仅支持本地查看和本地文件导出；云端发送或 AI 披露出口未实现，已拒绝", status=403, details=details)
        if not isinstance(confirmed, bool):
            raise BIError("invalid_request", "confirmed 必须为布尔值", status=422)
        stored = self._load_snapshot_verified(snapshot_id)
        snapshot = stored["snapshot"]
        spec = stored["spec"]
        from .report import build_report_html, management_summary, report_filename

        html = build_report_html(spec, snapshot)
        summary = management_summary(snapshot)
        # Defence in depth at the disclosure boundary: the generated local
        # export may contain aggregates and labels, never sensitive values.
        _meta, df, _version = self._load_df(snapshot["dataset_id"])
        assert_export_safe(df, spec, snapshot)
        assert_no_restricted_values(df, {"html": html, "scope_summary": self._scope_summary(snapshot)})
        filename = report_filename(snapshot)
        scope_summary = self._scope_summary(snapshot)
        policy = {
            "recipient": "local_file", "channel": "local_export", "includes_raw_rows": False,
            "includes_hidden_fields": False, "includes_secrets": False, "includes_chat_history": False,
            "includes": ["汇总指标", "对比与变化", "图表", "本地模板叙述与限制", "口径注释", "追溯表"],
            "auto_share": False, "remote_revoke_supported": False, "outbound_supported": False,
            "llm_calls": 0, "local_only": True, "snapshot_id": snapshot_id,
        }
        risk_notice = "即将导出仅含汇总结果、不含原始记录/隐藏字段/密钥/聊天历史的本地 PDF。另存后文件由您本地保管，应用无法远程撤回；本操作不会自动分享或上传。"
        filters_hash = snapshot.get("filters_hash")
        if confirmed:
            stage = "export_confirm"
            self._record(stage)
            export_id = "exp_" + uuid.uuid4().hex[:12]
            usage = self._usage(stage, data_version=snapshot["data_version"], cache={"hit": True, "kind": "frozen_snapshot", "cache_key": snapshot["cache_key"]}, recipient="local_file")
            self._audit("export_local_confirmed", dataset_id=snapshot["dataset_id"], snapshot_id=snapshot_id, export_id=export_id, recipient="local_file", data_version=snapshot["data_version"], cache_key=snapshot["cache_key"], filters_hash=filters_hash, stage=stage, html_sha256=sha256_hex(html), usage=usage)
            return attach_usage({"preview": False, "export_id": export_id, "recipient": "local_file", "filename": filename, "html": html, "scope_summary": scope_summary, "management_summary": summary, "policy": policy, "risk_notice": risk_notice, "snapshot_id": snapshot_id, "llm_calls": 0, "stage": stage}, usage)
        stage = "export_preview"
        self._record(stage)
        usage = self._usage(stage, data_version=snapshot["data_version"], cache={"hit": True, "kind": "frozen_snapshot", "cache_key": snapshot["cache_key"]}, recipient="local_file")
        self._audit("export_previewed", dataset_id=snapshot["dataset_id"], snapshot_id=snapshot_id, recipient="local_file", data_version=snapshot["data_version"], cache_key=snapshot["cache_key"], filters_hash=filters_hash, stage=stage, html_sha256=sha256_hex(html), usage=usage)
        return attach_usage({"preview": True, "recipient": "local_file", "filename": filename, "html": html, "scope_summary": scope_summary, "management_summary": summary, "policy": policy, "risk_notice": risk_notice, "snapshot_id": snapshot_id, "llm_calls": 0, "stage": stage}, usage)

    @staticmethod
    def _scope_summary(snapshot: dict[str, Any]) -> dict[str, Any]:
        scope = snapshot.get("scope") or {}
        return {
            "title": snapshot.get("report_title"), "dashboard": snapshot.get("title"),
            "period": scope.get("month"), "regions": "全部区域" if not scope.get("regions") else "、".join(scope.get("regions") or []),
            "channels": "全部渠道" if not scope.get("channels") else "、".join(scope.get("channels") or []),
            "metrics": [snapshot["metrics"][m]["name"] for m in snapshot.get("kpis", [])],
            "data_version": snapshot.get("data_version"), "data_coverage": scope.get("data_coverage"),
            "snapshot_id": snapshot.get("snapshot_id"), "generated_at": snapshot.get("generated_at"),
        }
