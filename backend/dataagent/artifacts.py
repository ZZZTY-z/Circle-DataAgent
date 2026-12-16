from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path

import plotly.graph_objects as go

from .models import Artifact, I18nText, tr


class ArtifactStore:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        # Charts are temporary during analysis. They are written to disk only
        # when the user explicitly saves/downloads them from the UI.
        self._memory: dict[str, Artifact] = {}
        self._lock = threading.RLock()

    def _path(self, artifact_id: str) -> Path:
        return self.root / f"{artifact_id}.json"

    def _write(self, artifact: Artifact) -> None:
        self._path(artifact.id).write_text(
            artifact.model_dump_json(indent=None), encoding="utf-8"
        )

    def save(
        self,
        *,
        dataset_id: str,
        kind: str,
        title: I18nText,
        caption: I18nText | None = None,
        fig: go.Figure | None = None,
        table: dict | None = None,
        stats: dict | None = None,
    ) -> Artifact:
        artifact = Artifact(
            id=uuid.uuid4().hex[:10],
            dataset_id=dataset_id,
            kind=kind,  # type: ignore[arg-type]
            title=title,
            caption=caption or {},
            plotly=json.loads(fig.to_json()) if fig is not None else None,
            table=table,
            stats=stats or {},
        )
        if kind == "chart":
            with self._lock:
                self._memory[artifact.id] = artifact
        else:
            self._write(artifact)
        return artifact

    def persist(self, artifact_id: str) -> Artifact | None:
        """Explicitly save a chart artifact to disk."""
        artifact = self.get(artifact_id)
        if artifact is None:
            return None
        with self._lock:
            self._write(artifact)
            self._memory.pop(artifact_id, None)
        return artifact

    def get(self, artifact_id: str) -> Artifact | None:
        with self._lock:
            cached = self._memory.get(artifact_id)
        if cached is not None:
            return cached
        path = self._path(artifact_id)
        if not path.exists():
            return None
        try:
            return Artifact.model_validate_json(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return None

    def delete_for_dataset(self, dataset_id: str) -> int:
        removed = 0
        with self._lock:
            memory_ids = [
                artifact_id
                for artifact_id, artifact in self._memory.items()
                if artifact.dataset_id == dataset_id
            ]
            for artifact_id in memory_ids:
                self._memory.pop(artifact_id, None)
                removed += 1
        for path in self.root.glob("*.json"):
            try:
                artifact = Artifact.model_validate_json(path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                continue
            if artifact.dataset_id == dataset_id:
                try:
                    path.unlink()
                    removed += 1
                except OSError:
                    pass
        return removed

    def list(self, dataset_id: str | None = None) -> list[Artifact]:
        items: list[Artifact] = []
        seen: set[str] = set()
        with self._lock:
            memory_items = list(self._memory.values())
        for artifact in memory_items:
            if dataset_id is None or artifact.dataset_id == dataset_id:
                items.append(artifact)
            seen.add(artifact.id)
        for path in self.root.glob("*.json"):
            if path.stem in seen:
                continue
            try:
                artifact = Artifact.model_validate_json(path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                continue
            if dataset_id is None or artifact.dataset_id == dataset_id:
                items.append(artifact)
        return sorted(items, key=lambda a: a.created_at, reverse=True)

    def title(self, artifact_id: str, locale: str = "zh") -> str:
        artifact = self.get(artifact_id)
        return tr(artifact.title, locale) if artifact else ""
