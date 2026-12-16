from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from .models import DatasetProfile, ToolResult, now_iso
from .profiling import round_sig

# Keys that should never reach a remote model.
BLOCKED_KEYS = {
    "raw",
    "raw_rows",
    "rows_full",
    "sample_rows",
    "full_data",
    "head_raw",
    "values",
    "dataframe",
}
STAT_KEYS = {"mean", "median", "std", "min", "max", "p", "stat", "value", "r", "count", "sum"}
# Keys whose subtrees carry observation-level / group-level values rather than
# aggregate statistics. Used to estimate how many data values reach the model.
VALUE_CONTAINER_KEYS = {
    "rows",
    "top",
    "top_values",
    "groups",
    "categories",
    "labels",
    "selected",
    "top_flows",
    "cell_means",
    "forecast_preview",
    "terms",
    "loadings",
    "importances",
    "coefficients",
    "features",
    "tables",
}
PLACEHOLDER_RE = re.compile(r"^(\[.*\]|c\d+|group_\d+)$")

PHONE_RE = re.compile(r"\b1[3-9]\d{9}\b")
IDCARD_RE = re.compile(r"\b\d{17}[\dXx]\b")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
BANK_RE = re.compile(r"\b\d{16,19}\b")
AVATAR_URL_RE = re.compile(r"https?://\S*(?:avatar|head|face|portrait|photo|头像)\S*", re.I)


class AliasMap:
    """Maps real column names to wire-safe aliases and back."""

    def __init__(self) -> None:
        self.forward: dict[str, str] = {}
        self.backward: dict[str, str] = {}

    def add(self, real: str, alias: str) -> None:
        if not real or real == alias:
            return
        self.forward[real] = alias
        self.backward[alias] = real

    def to_wire_name(self, name: str | None) -> str:
        if name is None:
            return ""
        return self.forward.get(name, name)

    def to_real_name(self, name: str) -> str:
        return self.backward.get(name, name)

    @property
    def empty(self) -> bool:
        return not self.forward

    def scrub_text(self, text: str) -> str:
        if not text:
            return text
        out = text
        for real in sorted(self.forward, key=len, reverse=True):
            if real and real in out:
                out = out.replace(real, self.forward[real])
        return out

    def restore_text(self, text: str) -> str:
        if not text or not self.backward:
            return text
        out = text
        for alias in sorted(self.backward, key=len, reverse=True):
            out = re.sub(rf"(?<![\w]){re.escape(alias)}(?![\w])", self.backward[alias], out)
        return out


def build_alias_map(profile: DatasetProfile, level: str = "aggregate") -> AliasMap:
    """Alias PII columns at every level and all columns under ``strict``.

    Round-5 fix (P-1/P-2): the previous version silently promoted ``schema``
    to ``aggregate`` and therefore leaked PII column names in schema mode.
    """
    am = AliasMap()
    for i, col in enumerate(profile.columns):
        if level == "strict" or col.is_pii:
            am.add(col.name, f"f{i + 1}")
    return am


def _safe_scalar(value: Any) -> Any:
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return round_sig(value, 4)
    return value


def audit_payload_metrics(payload: Any) -> dict[str, Any]:
    """Estimate which data values are present in a sanitised tool payload.

    ``value_cell_count`` counts scalar leaves inside value-bearing containers
    (rows/top/groups/...).  ``data_value_touched`` is true when at least one
    of those leaves is a real (non-placeholder, non-anonymised) value rather
    than an aggregate statistic or a withheld marker.
    """
    cells = 0
    touched = False

    def walk(node: Any, in_value: bool) -> None:
        nonlocal cells, touched
        if isinstance(node, dict):
            for key, item in node.items():
                walk(item, in_value or (str(key) in VALUE_CONTAINER_KEYS))
        elif isinstance(node, (list, tuple)):
            for item in node:
                walk(item, in_value)
        elif isinstance(node, bool) or node is None:
            return
        elif isinstance(node, (int, float)):
            if in_value:
                cells += 1
        elif isinstance(node, str):
            if in_value:
                cells += 1
                if not PLACEHOLDER_RE.match(node.strip()):
                    touched = True

    walk(payload, False)
    return {"value_cell_count": cells, "data_value_touched": touched}


class PrivacyBroker:
    """Sanitizes every payload before it leaves the machine."""

    def __init__(self, level: str = "aggregate", min_cell: int = 5, alias_map: AliasMap | None = None):
        self.level = level if level in ("schema", "aggregate", "strict") else "aggregate"
        # Round-5 fix (P-5): hard floor of 5 even if settings are misconfigured.
        try:
            self.min_cell = max(5, int(min_cell or 5))
        except (TypeError, ValueError):
            self.min_cell = 5
        self.alias_map = alias_map or AliasMap()
        self.sent_chars = 0
        self.sent_payloads = 0

    # ---------- outbound ----------
    def wire_payload(self, result: ToolResult) -> dict[str, Any]:
        payload: dict[str, Any] = {"summary": result.summary}
        if result.ok:
            payload.update(result.wire)
        else:
            payload = {"error": result.error or "tool failed"}
        cleaned = self.sanitize(payload)
        self.send(cleaned)
        return cleaned

    def sanitize(self, value: Any, depth: int = 0) -> Any:
        if depth > 8:
            return None
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, (int,)):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                return None
            return round_sig(value, 2 if self.level == "strict" else 4)
        if isinstance(value, str):
            return self._scrub_string(value)
        if isinstance(value, dict):
            if self._looks_small_sample(value):
                return {"suppressed": True, "reason": "small_sample"}
            out: dict[str, Any] = {}
            for key, item in value.items():
                if key in BLOCKED_KEYS:
                    continue
                out[self.alias_map.to_wire_name(str(key))] = self.sanitize(item, depth + 1)
            return out
        if isinstance(value, (list, tuple)):
            items = [self.sanitize(v, depth + 1) for v in list(value)[:12]]
            if len(value) > 12:
                return {"items": items, "truncated": len(value)}
            return items
        if hasattr(value, "item"):
            try:
                return self.sanitize(value.item(), depth + 1)
            except (TypeError, ValueError):
                return None
        return self._scrub_string(str(value))

    def _looks_small_sample(self, value: dict) -> bool:
        """Suppress small-sample cells/entries.

        Round-5 fix (P-6): any dict whose ``n`` is an int below ``min_cell`` is
        suppressed; entry-level dicts using ``count`` (top values, grouped rows)
        are also suppressed when they look like value entries.
        """
        n = value.get("n")
        if isinstance(n, int) and not isinstance(n, bool) and n < self.min_cell:
            return True
        count = value.get("count")
        if isinstance(count, int) and not isinstance(count, bool) and count < self.min_cell:
            if any(k in value for k in ("value", "v", "cat", "group", "label", "top", "items")):
                return True
        return False

    def _scrub_string(self, text: str, max_len: int = 400) -> str:
        text = self.alias_map.scrub_text(text)
        if self.level == "strict":
            text = re.sub(r"-?\d+\.\d+", "#", text)
        text = AVATAR_URL_RE.sub("[avatar-url]", text)
        text = PHONE_RE.sub("[phone]", text)
        text = IDCARD_RE.sub("[id]", text)
        text = EMAIL_RE.sub("[email]", text)
        text = BANK_RE.sub("[account]", text)
        return text[:max_len]

    def scrub_user_text(self, text: str) -> str:
        return self._scrub_string(text or "", max_len=8000)

    def send(self, payload: Any) -> None:
        try:
            text = json.dumps(payload, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = str(payload)
        self.sent_chars += len(text)
        self.sent_payloads += 1

    @staticmethod
    def estimate_tokens(text: str) -> int:
        if not text:
            return 0
        cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
        other = max(len(text) - cjk, 0)
        return int(cjk / 1.6 + other / 4) + 1

    def usage(self) -> dict[str, int]:
        return {
            "calls": self.sent_payloads,
            "chars": self.sent_chars,
            "estimated_tokens": self.estimate_tokens("x" * self.sent_chars),
        }


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class AuditLog:
    """Append-only, hash-chained local record of everything that left the machine."""

    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._cached_hash: tuple[str, str] | None = None  # (path, last record_hash)

    def _path(self) -> Path:
        return self.root / f"audit-{datetime.now().strftime('%Y%m%d')}.jsonl"

    def _prev_hash(self, path: Path) -> str:
        if self._cached_hash and self._cached_hash[0] == str(path):
            return self._cached_hash[1]
        last = ""
        if path.exists():
            try:
                for line in reversed(path.read_text(encoding="utf-8").splitlines()):
                    if not line.strip():
                        continue
                    try:
                        last = str(json.loads(line).get("record_hash") or "")
                    except json.JSONDecodeError:
                        last = ""
                    break
            except OSError:
                last = ""
        self._cached_hash = (str(path), last)
        return last

    def record(
        self,
        *,
        run_id: str,
        kind: str,
        tool: str | None = None,
        payload: Any = None,
        tokens: int = 0,
        level: str = "aggregate",
        extra: dict[str, Any] | None = None,
        payload_text: str | None = None,
    ) -> None:
        """Append an audit record.

        ``payload`` is the sanitised outbound object; ``payload_text`` may be
        passed instead when the outbound text is not a JSON object (system
        prompt / user message).  ``extra`` carries reproducibility fields such
        as ``digest_sha256``, ``sql_hash`` or ``data_value_touched``.
        """
        if payload_text is None and payload is not None:
            try:
                payload_text = json.dumps(payload, ensure_ascii=False, default=str)
            except (TypeError, ValueError):
                payload_text = str(payload)
        payload_text = payload_text or ""
        keys: list[str] = []
        if isinstance(payload, dict):
            keys = list(payload.keys())[:40]
        path = self._path()
        prev = self._prev_hash(path)
        entry: dict[str, Any] = {
            "ts": now_iso(),
            "run_id": run_id,
            "kind": kind,
            "tool": tool,
            "keys": keys,
            "chars": len(payload_text),
            "tokens": tokens,
            "privacy_level": level,
            "payload_sha256": _sha256(payload_text) if payload_text else None,
            "prev_hash": prev,
        }
        if extra:
            entry.update(extra)
        body = {k: v for k, v in entry.items() if k != "record_hash"}
        entry["record_hash"] = _sha256(json.dumps(body, ensure_ascii=False, sort_keys=True, default=str))
        try:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
            self._cached_hash = (str(path), entry["record_hash"])
        except OSError:
            pass

    def recent(self, limit: int = 100) -> list[dict]:
        if not self._path().exists():
            return []
        lines = self._path().read_text(encoding="utf-8").splitlines()[-limit:]
        out: list[dict] = []
        for line in lines:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out


def verify_audit_file(path: Path) -> tuple[bool, int, str]:
    """Verify the hash chain of an audit JSONL file.

    Returns ``(ok, record_count, first_error)``.  Records written before the
    round-5 hash-chain change have no ``record_hash`` and are reported as a
    broken chain (honest: they cannot be verified).
    """
    if not path.exists():
        return False, 0, "audit file missing"
    prev = ""
    count = 0
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            return False, count, f"line {i}: invalid json ({exc})"
        count += 1
        if entry.get("prev_hash") != prev:
            return False, count, f"line {i}: prev_hash mismatch"
        stored = entry.get("record_hash")
        body = {k: v for k, v in entry.items() if k != "record_hash"}
        expected = _sha256(json.dumps(body, ensure_ascii=False, sort_keys=True, default=str))
        if stored != expected:
            return False, count, f"line {i}: record_hash mismatch"
        prev = stored or ""
    return True, count, ""
