from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


ROLES = frozenset({"feature", "target", "time", "id", "ignore"})
STATUSES = frozenset({"confirmed", "inferred", "unknown"})


class ProfileError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _now() -> str:
    return datetime.now(UTC).astimezone().isoformat(timespec="seconds")


def _hash(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _dtype_role_conflict(dtype: str, role: str) -> bool:
    """Physical dtype is immutable; reject obvious semantic type conflicts."""
    if role == "time" and dtype != "datetime":
        return True
    if role == "target" and dtype not in ("numeric", "categorical", "boolean"):
        return True
    return False


class SemanticProfileStore:
    """Local versioned semantic profile.

    Only metadata/evidence references and explicit user wording are stored.
    Dataset cell values are never accepted by this store.  Model proposals can
    only produce ``inferred``/``unknown`` fields and never overwrite a
    ``confirmed`` user meaning.
    """

    def __init__(self, root: Path):
        self.root = Path(root) / "profiles"
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _path(self, dataset_id: str) -> Path:
        return self.root / (hashlib.sha256(dataset_id.encode("utf-8")).hexdigest()[:32] + ".json")

    def _read(self, dataset_id: str) -> dict[str, Any] | None:
        path = self._path(dataset_id)
        if not path.exists():
            return None
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ProfileError("profile_corrupt", "语义档案损坏，未自动覆盖") from exc
        if not isinstance(obj, dict) or obj.get("dataset_id") != dataset_id:
            raise ProfileError("profile_corrupt", "语义档案不一致，未自动覆盖")
        return obj

    def _write(self, obj: dict[str, Any]) -> None:
        path = self._path(obj["dataset_id"])
        tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
        tmp.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    @staticmethod
    def _schema(fields: list[dict[str, Any]]) -> tuple[list[dict[str, str]], str]:
        out: list[dict[str, str]] = []
        seen: set[str] = set()
        for item in fields:
            name = str(item.get("name") or "")
            dtype = str(item.get("dtype") or "unknown")
            if not name or name in seen:
                continue
            seen.add(name)
            out.append({"name": name[:200], "dtype": dtype[:30]})
        return out, _hash(out)

    def ensure(
        self, dataset_id: str, fields: list[dict[str, Any]], schema_version: str
    ) -> dict[str, Any]:
        schema, schema_hash = self._schema(fields)
        with self._lock:
            existing = self._read(dataset_id)
            if existing is not None and existing.get("schema_hash") == schema_hash:
                return existing
            old = {}
            seq = 1
            if existing is not None:
                old = {f["name"]: f for f in existing.get("fields", []) if isinstance(f, dict) and f.get("name")}
                seq = int(existing.get("revision_seq") or 0) + 1
            rows: list[dict[str, Any]] = []
            for col in schema:
                prev = old.get(col["name"])
                if prev is not None and prev.get("dtype") == col["dtype"]:
                    row = dict(prev)
                    if row.get("status") not in STATUSES:
                        row["status"] = "unknown"
                else:
                    row = {
                        "name": col["name"],
                        "dtype": col["dtype"],
                        "meaning": "",
                        "role": "feature",
                        "status": "unknown",
                        "origin": "schema_metadata",
                        "evidence": [{"kind": "schema", "ref": f"schema:{schema_version}"}],
                    }
                rows.append(row)
            obj = {
                "schema": "dataagent.semantic-profile/1",
                "dataset_id": dataset_id,
                "version": int(existing.get("version") or 0) + 1 if existing is not None else 1,
                "schema_version": str(schema_version),
                "schema_hash": schema_hash,
                "revision_seq": seq,
                "updated_at": _now(),
                "fields": rows,
            }
            if existing is not None or rows:
                self._write(obj)
            return obj

    def get(self, dataset_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._read(dataset_id)

    def propose(
        self,
        dataset_id: str,
        candidates: list[dict[str, Any]],
        *,
        run_id: str,
        wire_to_real: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Record model proposals as inferred only.  Unknown columns are dropped."""
        with self._lock:
            obj = self._read(dataset_id)
            if obj is None:
                raise ProfileError("profile_missing", "语义档案尚未建立")
            by_name = {f["name"]: f for f in obj["fields"]}
            reverse = wire_to_real or {}
            accepted: list[str] = []
            rejected: list[dict[str, str]] = []
            changed = False
            for raw in (candidates or [])[:40]:
                if not isinstance(raw, dict):
                    rejected.append({"name": "", "reason": "invalid_item"})
                    continue
                name = str(raw.get("name") or "")
                name = reverse.get(name, name)
                field = by_name.get(name)
                if field is None:
                    rejected.append({"name": name[:80], "reason": "unknown_column"})
                    continue
                # Confidence percentages and caller-supplied status/origin are
                # deliberately not accepted from a model.
                meaning = " ".join(str(raw.get("meaning") or "").split())[:160]
                role = str(raw.get("role") or "").strip()
                if role and role not in ROLES:
                    rejected.append({"name": name[:80], "reason": "invalid_role"})
                    continue
                if role and _dtype_role_conflict(field["dtype"], role):
                    rejected.append({"name": name[:80], "reason": "dtype_role_conflict"})
                    continue
                if field.get("origin") == "user_denied":
                    # A human denial is sticky.  Only an explicit new human
                    # revision may change it; a model proposal cannot turn a
                    # rejected field back into an inferred candidate.
                    rejected.append({"name": name[:80], "reason": "user_denied_sticky"})
                    continue
                if field.get("status") == "confirmed":
                    accepted.append(name)
                    continue
                if not meaning and not role:
                    continue
                next_field = dict(field)
                next_field["meaning"] = meaning
                next_field["role"] = role or field.get("role") or "feature"
                next_field["status"] = "inferred"
                next_field["origin"] = "model_candidate"
                next_field["evidence"] = [
                    {"kind": "model_candidate", "ref": f"run:{run_id}"},
                    {"kind": "schema", "ref": f"schema:{obj.get('schema_version', '')}"},
                ]
                if next_field != field:
                    by_name[name] = next_field
                    changed = True
                accepted.append(name)
            if changed:
                obj["fields"] = [by_name[f] for f in by_name]
                obj["version"] = int(obj.get("version") or 0) + 1
                obj["updated_at"] = _now()
                self._write(obj)
            return {
                "profile_version": obj["version"],
                "accepted": sorted(set(accepted)),
                "rejected": rejected,
                "changed": changed,
            }

    def revise(
        self,
        dataset_id: str,
        expected_version: int,
        operations: list[dict[str, Any]],
        *,
        reason: str = "",
    ) -> dict[str, Any]:
        """Atomic user revision.  Stale versions and conflicts change nothing."""
        with self._lock:
            obj = self._read(dataset_id)
            if obj is None:
                raise ProfileError("profile_missing", "语义档案尚未建立")
            if not isinstance(expected_version, int) or expected_version != int(obj.get("version") or 0):
                raise ProfileError("profile_version_conflict", "语义档案已被更新，请刷新后重试")
            if not isinstance(operations, list) or not operations or len(operations) > 20:
                raise ProfileError("invalid_operations", "需要 1–20 个语义修订操作")
            rows = [dict(f) for f in obj["fields"]]
            by_name = {f["name"]: f for f in rows}
            seq = int(obj.get("revision_seq") or 0)
            for raw in operations:
                if not isinstance(raw, dict):
                    raise ProfileError("invalid_operation", "非法修订项")
                name = str(raw.get("name") or "")
                field = by_name.get(name)
                if field is None:
                    raise ProfileError("unknown_column", f"字段不存在：{name[:80]}")
                action = str(raw.get("action") or "")
                if action not in ("confirm", "edit", "deny", "set_unknown"):
                    raise ProfileError("invalid_action", "action 只能为 confirm/edit/deny/set_unknown")
                if "dtype" in raw and str(raw.get("dtype")) != field.get("dtype"):
                    raise ProfileError("dtype_conflict", "物理类型不可通过语义修订更改")
                seq += 1
                evidence = [{"kind": "user", "ref": f"revision:{seq}"}]
                if action in ("confirm", "edit"):
                    meaning = " ".join(str(raw.get("meaning") if raw.get("meaning") is not None else field.get("meaning", "")).split())
                    if not meaning:
                        raise ProfileError("meaning_required", "确认或编辑语义时必须填写业务含义")
                    if len(meaning) > 160:
                        raise ProfileError("meaning_too_long", "业务含义不能超过 160 个字符")
                    role = str(raw.get("role") if raw.get("role") is not None else field.get("role", "feature"))
                    if role not in ROLES:
                        raise ProfileError("invalid_role", "角色不合法")
                    if _dtype_role_conflict(str(field.get("dtype")), role):
                        raise ProfileError(
                            "dtype_role_conflict",
                            f"字段 {name[:80]} 的物理类型 {field.get('dtype')} 与角色 {role} 冲突",
                        )
                    field["meaning"] = meaning
                    field["role"] = role
                elif action == "deny":
                    # A rejected model guess must not act as a known definition.
                    field["meaning"] = ""
                    field["status"] = "unknown"
                    field["origin"] = "user_denied"
                    field["evidence"] = evidence
                    field["role"] = raw.get("role") if raw.get("role") in ROLES else "feature"
                    if _dtype_role_conflict(str(field.get("dtype")), field["role"]):
                        field["role"] = "feature"
                    continue
                else:
                    field["meaning"] = ""
                    field["status"] = "unknown"
                    field["origin"] = "user"
                    field["evidence"] = evidence
                    field["role"] = "feature"
                    continue
                field["status"] = "confirmed"
                field["origin"] = "user"
                field["evidence"] = evidence
                if isinstance(reason, str) and reason.strip():
                    field["evidence"][0]["note"] = reason.strip()[:120]
            obj["fields"] = rows
            obj["version"] = int(obj.get("version") or 0) + 1
            obj["revision_seq"] = seq
            obj["updated_at"] = _now()
            self._write(obj)
            return obj

    @staticmethod
    def wire(profile: dict[str, Any], alias_map: Any = None, scrub: Any = None) -> dict[str, Any]:
        """Model-facing projection: wire names and broker-scrubbed semantics only."""
        fields: list[dict[str, Any]] = []
        for f in profile.get("fields", []):
            name = str(f.get("name") or "")
            meaning = str(f.get("meaning") or "")
            if alias_map is not None:
                name = alias_map.to_wire_name(name)
            if scrub is not None:
                meaning = scrub(meaning)
            fields.append(
                {
                    "name": name[:80],
                    "dtype": str(f.get("dtype") or "unknown"),
                    "meaning": meaning[:160],
                    "role": str(f.get("role") or "feature"),
                    "status": str(f.get("status") or "unknown"),
                    "origin": str(f.get("origin") or "schema_metadata"),
                    "evidence": [
                        {"kind": str(e.get("kind") or "")[:40], "ref": str(e.get("ref") or "")[:120]}
                        for e in (f.get("evidence") or [])[:4]
                        if isinstance(e, dict)
                    ],
                }
            )
        return {
            "version": profile.get("version"),
            "schema_hash": profile.get("schema_hash"),
            "schema_version": profile.get("schema_version"),
            "fields": fields,
        }


__all__ = ["ProfileError", "ROLES", "STATUSES", "SemanticProfileStore"]
