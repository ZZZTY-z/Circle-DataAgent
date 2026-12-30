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
        # R12-R4/A-02: fitted in-memory model states are never written to disk
        # or returned as artifacts.  They let evaluation charts reuse exactly
        # the estimator/split/preprocessing produced by the trainer.
        self._model_states: dict[str, dict] = {}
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
            stale_models = [
                model_id
                for model_id, state in self._model_states.items()
                if state.get("dataset_id") == dataset_id
            ]
            for model_id in stale_models:
                self._model_states.pop(model_id, None)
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

    # ------------------------------------------------------------------
    # R12-R4/A-02 in-memory fitted model states
    # ------------------------------------------------------------------
    def save_model_state(self, *, dataset_id: str, run_id: str, kind: str, **state) -> str:
        model_id = uuid.uuid4().hex[:12]
        payload = {
            **state,
            "model_id": model_id,
            "dataset_id": dataset_id,
            "run_id": run_id,
            "kind": kind,
        }
        with self._lock:
            # Keep memory bounded: drop old states for the same (run,dataset,kind).
            for old_id, old in list(self._model_states.items()):
                if (
                    old.get("run_id") == run_id
                    and old.get("dataset_id") == dataset_id
                    and old.get("kind") == kind
                    and len(self._model_states) >= 12
                ):
                    self._model_states.pop(old_id, None)
            self._model_states[model_id] = payload
        return model_id

    def get_model_state(self, model_id: str) -> dict | None:
        with self._lock:
            state = self._model_states.get(str(model_id or ""))
            return dict(state) if state is not None else None

    def latest_model_state(
        self,
        *,
        dataset_id: str,
        run_id: str,
        kind: str,
        target: str,
        dataset_version: str | None = None,
    ) -> dict | None:
        """Most recent fitted state for this run/dataset/target (or None)."""
        with self._lock:
            states = list(self._model_states.values())
        for item in reversed(states):
            if (
                item.get("kind") == kind
                and item.get("dataset_id") == dataset_id
                and item.get("run_id") == run_id
                and item.get("target") == target
                and (
                    dataset_version is None
                    or item.get("dataset_version") == dataset_version
                )
            ):
                return dict(item)
        return None

    def find_model_state(
        self,
        *,
        dataset_id: str,
        run_id: str,
        kind: str,
        target: str,
        positive: str | None = None,
        max_depth: int | None = None,
        requested_features: list[str] | None = None,
        dataset_version: str | None = None,
        model_id: str | None = None,
    ) -> dict | None:
        """Return the most recent strictly compatible fitted state.

        Only the same run/dataset/version and the same target/features/depth
        are eligible.  ``positive`` is the resolved positive class label.
        """
        with self._lock:
            states = list(self._model_states.values())
        if model_id:
            state = next((s for s in states if s.get("model_id") == model_id), None)
            if state is None:
                return None
        else:
            state = None
            for item in reversed(states):
                if (
                    item.get("kind") == kind
                    and item.get("dataset_id") == dataset_id
                    and item.get("run_id") == run_id
                    and item.get("target") == target
                ):
                    state = item
                    break
            if state is None:
                return None
        if (
            state.get("kind") != kind
            or state.get("dataset_id") != dataset_id
            or state.get("run_id") != run_id
            or state.get("target") != target
        ):
            return None
        if dataset_version is not None and state.get("dataset_version") != dataset_version:
            return None
        if max_depth is not None and int(state.get("max_depth") or 0) != int(max_depth):
            return None
        stored_features = state.get("requested_features")
        if list(stored_features or []) != list(requested_features or []):
            return None
        if positive is not None and str(state.get("positive_label")) != str(positive):
            return None
        return dict(state)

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
