from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any

from .models import now_iso


class TraceStore:
    """Append-only local record of tool calls, used to generate reproducible notebooks."""

    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, dataset_id: str) -> Path:
        return self.root / f"{dataset_id}.jsonl"

    def append(
        self,
        dataset_id: str,
        *,
        tool: str,
        args: dict[str, Any],
        ok: bool,
        summary: str,
        run_id: str = "",
        result_sha256: str = "",
        rows_returned: int | None = None,
        row_count: int | None = None,
        error_code: str = "",
    ) -> None:
        # Round-5 (BP0-6): trace entries carry the exact result hash and row
        # counts so a reviewer can reproduce the replay.  ``args`` is kept
        # replayable for notebook export; a hash of the args is stored so
        # tampering/truncation is detectable.
        entry = {
            "ts": now_iso(),
            "dataset_id": dataset_id,
            "run_id": run_id,
            "tool": tool,
            "args": args,
            "args_sha256": hashlib.sha256(
                json.dumps(args, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest(),
            "ok": ok,
            "summary": summary[:300],
            "result_sha256": result_sha256,
            "rows_returned": rows_returned,
            "row_count": row_count,
            "error_code": error_code,
        }
        try:
            with self._path(dataset_id).open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        except OSError:
            pass

    def read(self, dataset_id: str, limit: int = 200) -> list[dict[str, Any]]:
        path = self._path(dataset_id)
        if not path.exists():
            return []
        try:
            lines = path.read_text(encoding="utf-8").splitlines()[-limit:]
        except OSError:
            return []
        entries: list[dict[str, Any]] = []
        for line in lines:
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return entries
