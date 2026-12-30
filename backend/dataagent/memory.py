"""Local, privacy-safe analysis-project memory.

Memory records project goals, completed tasks, result references and explicit
user decisions together with the dataset version they applied to.  It never
stores raw cell values or raw user messages; callers pass already-scrubbed
summaries, and API edits are scrubbed by the sidecar before reaching here.
"""
from __future__ import annotations

import json
import os
import re
import threading
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_KINDS = ("goals", "tasks", "results", "decisions")
_LIMITS = {"goals": 20, "tasks": 40, "results": 40, "decisions": 30}
_DONE_TASK_KINDS = {
    "health_check", "clean", "drop_columns", "filter", "sort", "derive",
    "select_columns", "rename_columns", "type_cast", "compute_column", "bin_column", "split",
    "join", "pivot", "export",
}
_TASK_LABELS = {
    "health_check": "数据体检",
    "clean": "数据清洗",
    "drop_columns": "删除列",
    "filter": "筛选子集",
    "sort": "排序",
    "derive": "派生数据",
    "select_columns": "选择列",
    "rename_columns": "列重命名",
    "type_cast": "类型转换",
    "compute_column": "计算字段",
    "bin_column": "分箱",
    "split": "拆分数据",
    "join": "多表关联",
    "pivot": "透视表",
    "export": "本地导出",
}
_META_TOOLS = {
    "discover_tools", "load_skill", "unload_skill", "propose_profile_semantics",
    "offer_choices", "request_data_access", "quality_report?", "ask_user",
}
_HEALTH_TOOLS = {"quality_report", "describe_dataset"}
_MODIFY_TOOL_KINDS = {
    "clean_data": "clean",
    "drop_columns": "drop_columns",
    "select_columns": "select_columns",
    "filter_rows": "filter",
    "filter_dataset": "filter",
    "save_subset": "filter",
    "sort_rows": "sort",
    "sort_dataset": "sort",
    "rename_columns": "rename_columns",
    "cast_types": "type_cast",
    "type_cast": "type_cast",
    "compute_column": "compute_column",
    "add_computed_column": "compute_column",
    "bin_column": "bin_column",
    "split_dataset": "split",
    "join_datasets": "join",
    "pivot_table": "pivot",
    "export_dataset": "export",
}
_DECISION_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "keep_outliers",
        re.compile(
            r"(?:保留|不要(?:删除|剔除|去掉|清理)|不(?:删除|剔除|去掉|清理)|别(?:删除|剔除|清理)|无需(?:删除|剔除|清理))"
            r"[^。；;，,\n]{0,12}(?:异常|离群|长尾|极端|极值)|"
            r"(?:异常|离群|长尾|极端)(?:值|记录|数据)?[^。；;，,\n]{0,10}(?:保留|不删|不要删|别删|不动)|"
            r"(?i:\bkeep\s+(?:the\s+)?(?:outliers?|long[- ]tail))",
        ),
        "保留异常/长尾记录，不自动删除",
    ),
    (
        "keep_missing",
        re.compile(
            r"(?:保留|不要(?:删除|剔除|去掉|清理)|不(?:删除|剔除|去掉)|别(?:删除|剔除|去掉))"
            r"[^。；;，,\n]{0,12}缺失|"
            r"(?i:\bkeep\s+(?:the\s+)?missing\b)",
        ),
        "保留缺失记录，不自动删除",
    ),
    (
        "skip_cleaning",
        re.compile(r"(?:跳过|不做|无需|不要)[^。；;，,\n]{0,6}(?:数据)?清洗|不清洗|(?i:\bskip\s+clean(?:ing)?)"),
        "跳过默认清洗",
    ),
    (
        "keep_all_rows",
        re.compile(
            r"保留全部[^。；;，,\n]{0,8}(?:记录|行|数据)?|不要删除任何(?:记录|行)|不删任何(?:记录|行)|"
            r"一行都不删|(?i:\bkeep\s+all\s+rows)",
        ),
        "保留全部记录，不删除行",
    ),
    (
        "skip_health_check",
        re.compile(
            r"(?:无需|不用|不要|跳过)[^。；;，,\n]{0,8}(?:重复)?体检|不要再体检|"
            r"(?i:\bskip\s+(?:the\s+)?(?:repeat\s+)?health\s+check)",
        ),
        "无需重复体检",
    ),
]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def _empty(dataset_id: str, version: str = "") -> dict[str, Any]:
    return {
        "schema": "dataagent.memory/1",
        "dataset_id": dataset_id,
        "dataset_version": version,
        "goals": [],
        "tasks": [],
        "results": [],
        "decisions": [],
        "created_at": _now(),
        "updated_at": _now(),
    }


class ProjectMemoryStore:
    """One JSON document per dataset; no raw values, no network."""

    def __init__(self, root: Path, store: Any = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.store = store
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ files
    def _path(self, dataset_id: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(dataset_id))[:80]
        return self.root / f"{safe}.json"

    def _load(self, dataset_id: str) -> dict[str, Any]:
        path = self._path(dataset_id)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return _empty(dataset_id)
        if not isinstance(data, dict) or data.get("dataset_id") != dataset_id:
            return _empty(dataset_id)
        for kind in _KINDS:
            if not isinstance(data.get(kind), list):
                data[kind] = []
        return data

    def _write(self, dataset_id: str, data: dict[str, Any]) -> None:
        data["dataset_id"] = dataset_id
        data["updated_at"] = _now()
        for kind in _KINDS:
            data[kind] = list(data.get(kind) or [])[-_LIMITS[kind]:]
        path = self._path(dataset_id)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    def delete(self, dataset_id: str) -> None:
        with self._lock:
            self._path(dataset_id).unlink(missing_ok=True)

    # ----------------------------------------------------------------- public
    def get(self, dataset_id: str, version: str | None = None) -> dict[str, Any]:
        with self._lock:
            data = self._load(dataset_id)
            current = str(version or data.get("dataset_version") or "")
            for result in data["results"]:
                if result.get("stale"):
                    continue
                old = str(result.get("dataset_version") or "")
                if current and old and old != current:
                    result["stale"] = True
                    result["stale_reason"] = "数据集版本已变化，结果需基于当前版本重算"
            data["current_version"] = current
            data["lineage"] = self._lineage(dataset_id)
            return data

    def _lineage(self, dataset_id: str) -> list[dict[str, str]]:
        if self.store is None:
            return [{"id": dataset_id}]
        chain: list[dict[str, str]] = []
        seen: set[str] = set()
        current = dataset_id
        while current and current not in seen:
            seen.add(current)
            try:
                meta = self.store.get(current)
            except Exception:  # noqa: BLE001
                break
            chain.append({"id": meta.id, "name": getattr(meta, "name", ""), "parent_id": getattr(meta, "parent_id", "") or ""})
            current = getattr(meta, "parent_id", "") or ""
        chain.reverse()
        return chain

    def add_goal(
        self, dataset_id: str, version: str, text: str, *, source: str = "user",
    ) -> dict[str, Any] | None:
        clean = re.sub(r"\s+", " ", str(text or "")).strip()[:200]
        if not clean:
            return None
        with self._lock:
            data = self._load(dataset_id)
            data["dataset_version"] = str(version or data.get("dataset_version") or "")
            for goal in data["goals"]:
                if str(goal.get("text")) == clean and goal.get("status", "active") == "active":
                    goal["updated_at"] = _now()
                    self._write(dataset_id, data)
                    return goal
            item = {
                "id": _new_id("goal"), "text": clean, "status": "active",
                "source": source if source in {"user", "auto"} else "user",
                "dataset_version": data["dataset_version"], "created_at": _now(), "updated_at": _now(),
            }
            data["goals"].append(item)
            self._write(dataset_id, data)
            return item

    def add_decision(
        self, dataset_id: str, version: str, key: str, value: Any, text: str,
    ) -> dict[str, Any] | None:
        clean_key = re.sub(r"[^a-z0-9_]", "", str(key or "").lower())[:48]
        clean = re.sub(r"\s+", " ", str(text or "")).strip()[:200]
        if not clean_key or not clean:
            return None
        with self._lock:
            data = self._load(dataset_id)
            data["dataset_version"] = str(version or data.get("dataset_version") or "")
            existing = next((d for d in data["decisions"] if d.get("key") == clean_key), None)
            if existing is not None:
                existing.update({"value": value, "text": clean, "dataset_version": data["dataset_version"], "updated_at": _now()})
                item = existing
            else:
                item = {
                    "id": _new_id("dec"), "key": clean_key, "value": value, "text": clean,
                    "dataset_version": data["dataset_version"], "created_at": _now(), "updated_at": _now(),
                }
                data["decisions"].append(item)
            self._write(dataset_id, data)
            return item

    def decision(self, dataset_id: str, key: str) -> dict[str, Any] | None:
        with self._lock:
            data = self._load(dataset_id)
            return next((d for d in data["decisions"] if d.get("key") == key), None)

    def capture_decisions(
        self, dataset_id: str, version: str, message: str,
        scrub: Callable[[str], str] | None = None,
    ) -> list[dict[str, Any]]:
        text = str(message or "")
        added: list[dict[str, Any]] = []
        if not text:
            return added
        # "不要保留异常值" is the opposite of a keep decision.
        negated_keep = bool(re.search(r"(?:不要|不|别|无需|不必|不能)\s*(?:保留|留下)", text))
        for key, pattern, canonical in _DECISION_PATTERNS:
            if not pattern.search(text):
                continue
            if key.startswith("keep_") and negated_keep:
                continue
            label = scrub(canonical) if scrub else canonical
            item = self.add_decision(dataset_id, version, key, True, label[:200])
            if item is not None:
                added.append(item)
        return added

    def record_task(
        self, dataset_id: str, version: str, kind: str, summary: str, *,
        run_id: str = "", result_ref: dict[str, Any] | None = None,
        inherited: bool = False,
    ) -> dict[str, Any] | None:
        if kind not in _DONE_TASK_KINDS:
            return None
        clean = re.sub(r"\s+", " ", str(summary or "")).strip()[:240]
        with self._lock:
            data = self._load(dataset_id)
            data["dataset_version"] = str(version or data.get("dataset_version") or "")
            existing = next(
                (t for t in data["tasks"] if t.get("kind") == kind and t.get("dataset_version") == data["dataset_version"]),
                None,
            )
            if existing is not None:
                existing.update({
                    "status": "done", "summary": clean or existing.get("summary", ""),
                    "run_id": run_id or existing.get("run_id", ""),
                    "result_ref": result_ref or existing.get("result_ref") or {},
                    "updated_at": _now(), "inherited": bool(existing.get("inherited") or inherited),
                })
                item = existing
            else:
                item = {
                    "id": _new_id("task"), "kind": kind, "label": _TASK_LABELS.get(kind, kind),
                    "status": "done", "summary": clean, "run_id": run_id,
                    "result_ref": result_ref or {}, "dataset_version": data["dataset_version"],
                    "inherited": inherited, "created_at": _now(), "updated_at": _now(),
                }
                data["tasks"].append(item)
            self._write(dataset_id, data)
            return item

    def record_result(
        self, dataset_id: str, version: str, tool: str, summary: str, *,
        run_id: str = "", evidence_id: str = "", artifact_ids: list[str] | None = None,
        kind: str = "analysis",
    ) -> dict[str, Any] | None:
        clean = re.sub(r"\s+", " ", str(summary or "")).strip()[:260]
        if not clean and not artifact_ids:
            return None
        with self._lock:
            data = self._load(dataset_id)
            data["dataset_version"] = str(version or data.get("dataset_version") or "")
            duplicate = next(
                (
                    r for r in data["results"]
                    if r.get("run_id") == run_id and r.get("evidence_id") == evidence_id
                    and r.get("tool") == tool and r.get("dataset_version") == data["dataset_version"]
                ),
                None,
            )
            if duplicate is not None:
                duplicate.update({"summary": clean or duplicate.get("summary", ""), "updated_at": _now()})
                item = duplicate
            else:
                item = {
                    "id": _new_id("res"), "kind": kind, "tool": tool, "summary": clean,
                    "run_id": run_id, "evidence_id": evidence_id,
                    "artifact_ids": list(artifact_ids or [])[:12],
                    "dataset_version": data["dataset_version"], "stale": False,
                    "created_at": _now(), "updated_at": _now(),
                }
                data["results"].append(item)
            self._write(dataset_id, data)
            return item

    def record_tool(
        self, *, dataset_id: str, dataset_version: str, tool: str, summary: str,
        run_id: str = "", evidence_id: str = "", artifact_ids: list[str] | None = None,
        ui: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Classify a successful, already-scrubbed local tool result."""
        if not dataset_id or not tool or tool in _META_TOOLS:
            return None
        ui = ui if isinstance(ui, dict) else {}
        new_ds = ui.get("new_dataset") if isinstance(ui.get("new_dataset"), dict) else None
        child_id = str(new_ds.get("id") or ui.get("new_dataset_id") or "") if new_ds else ""
        child_version = ""
        if child_id and child_id != dataset_id:
            if self.store is not None:
                try:
                    child_version = str(self.store.version(child_id))
                except Exception:  # noqa: BLE001
                    child_version = ""
            reason = f"由 {tool} 从上一数据版本派生；旧结果需基于新版本重算"
            self.inherit(dataset_id, child_id, child_version, reason=reason)
        if tool in _HEALTH_TOOLS:
            return self.record_task(dataset_id, dataset_version, "health_check", summary or "已完成数据体检", run_id=run_id)
        if tool in _MODIFY_TOOL_KINDS:
            kind = _MODIFY_TOOL_KINDS[tool]
            if child_id and child_id != dataset_id:
                self.record_task(
                    dataset_id, dataset_version, kind, summary, run_id=run_id,
                    result_ref={"dataset_id": child_id},
                )
                return self.record_task(
                    child_id, child_version or dataset_version, kind,
                    summary or f"已{_TASK_LABELS.get(kind, kind)}",
                    run_id=run_id, result_ref={"dataset_id": child_id},
                )
            return self.record_task(dataset_id, dataset_version, kind, summary, run_id=run_id)
        if tool.startswith("plot_") or tool.startswith("chart_") or artifact_ids:
            kind = "chart" if tool.startswith("plot_") or tool.startswith("chart_") else "analysis"
        else:
            kind = "analysis"
        return self.record_result(
            dataset_id, dataset_version, tool, summary, run_id=run_id,
            evidence_id=evidence_id, artifact_ids=artifact_ids, kind=kind,
        )

    def inherit(
        self, parent_id: str, child_id: str, child_version: str = "", *, reason: str = "",
    ) -> dict[str, Any]:
        """Copy still-applicable context to a derived dataset; stale results stay visible but marked."""
        with self._lock:
            parent = self._load(parent_id)
            child = _empty(child_id, child_version)
            for goal in parent.get("goals") or []:
                if goal.get("status", "active") == "active":
                    copy = dict(goal)
                    copy.update({"id": _new_id("goal"), "dataset_version": child_version, "created_at": _now(), "updated_at": _now(), "inherited_from": parent_id})
                    child["goals"].append(copy)
            for decision in parent.get("decisions") or []:
                copy = dict(decision)
                copy.update({"id": _new_id("dec"), "dataset_version": child_version, "created_at": _now(), "updated_at": _now(), "inherited_from": parent_id})
                child["decisions"].append(copy)
            for task in parent.get("tasks") or []:
                copy = dict(task)
                copy.update({"id": _new_id("task"), "dataset_version": child_version, "created_at": _now(), "updated_at": _now(), "inherited": True, "inherited_from": parent_id})
                child["tasks"].append(copy)
            for result in parent.get("results") or []:
                copy = dict(result)
                copy.update({
                    "id": _new_id("res"), "dataset_version": str(result.get("dataset_version") or ""),
                    "stale": True, "stale_reason": reason or "数据集版本已变化，结果需重算",
                    "created_at": _now(), "updated_at": _now(), "inherited_from": parent_id,
                })
                child["results"].append(copy)
            self._write(child_id, child)
            return child

    # ------------------------------------------------------------- manual edits
    def update_item(self, dataset_id: str, kind: str, item_id: str, changes: dict[str, Any]) -> dict[str, Any] | None:
        if kind not in _KINDS:
            return None
        with self._lock:
            data = self._load(dataset_id)
            item = next((x for x in data[kind] if x.get("id") == item_id), None)
            if item is None:
                return None
            if kind == "goals":
                if isinstance(changes.get("text"), str) and changes["text"].strip():
                    item["text"] = re.sub(r"\s+", " ", changes["text"].strip())[:200]
                if changes.get("status") in {"active", "done", "archived"}:
                    item["status"] = changes["status"]
            elif kind == "decisions":
                if isinstance(changes.get("text"), str) and changes["text"].strip():
                    item["text"] = re.sub(r"\s+", " ", changes["text"].strip())[:200]
                if "value" in changes:
                    item["value"] = changes["value"]
            elif kind == "tasks":
                if isinstance(changes.get("summary"), str):
                    item["summary"] = re.sub(r"\s+", " ", changes["summary"].strip())[:240]
                if changes.get("status") in {"done", "pending", "dismissed"}:
                    item["status"] = changes["status"]
            elif kind == "results":
                if isinstance(changes.get("summary"), str):
                    item["summary"] = re.sub(r"\s+", " ", changes["summary"].strip())[:260]
                if "stale" in changes:
                    item["stale"] = bool(changes["stale"])
            item["updated_at"] = _now()
            item["edited_by_user"] = True
            self._write(dataset_id, data)
            return item

    def delete_item(self, dataset_id: str, kind: str, item_id: str) -> bool:
        if kind not in _KINDS:
            return False
        with self._lock:
            data = self._load(dataset_id)
            before = len(data[kind])
            data[kind] = [x for x in data[kind] if x.get("id") != item_id]
            if len(data[kind]) == before:
                return False
            self._write(dataset_id, data)
            return True

    def clear(self, dataset_id: str) -> None:
        with self._lock:
            self._path(dataset_id).unlink(missing_ok=True)

    # --------------------------------------------------------- model/UI helpers
    def completed_kinds(self, dataset_id: str) -> set[str]:
        with self._lock:
            data = self._load(dataset_id)
        return {
            str(t.get("kind")) for t in data.get("tasks") or []
            if t.get("status", "done") == "done"
        }

    def filter_suggestions(self, dataset_id: str, proposals: list[dict[str, Any]]) -> list[dict[str, Any]]:
        with self._lock:
            data = self._load(dataset_id)
        done = {
            str(t.get("kind")) for t in data.get("tasks") or []
            if t.get("status", "done") == "done"
        }
        decision_keys = {str(d.get("key")) for d in data.get("decisions") or []}
        out: list[dict[str, Any]] = []
        for proposal in proposals:
            pid = str(proposal.get("id") or "")
            if pid == "health_check" and "health_check" in done:
                continue
            if pid == "clean" and (
                "clean" in done or "keep_outliers" in decision_keys
                or "skip_cleaning" in decision_keys or "keep_all_rows" in decision_keys
            ):
                continue
            out.append(proposal)
        return out

    def filter_choice_options(
        self, dataset_id: str, options: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Drop AI-offered next steps that contradict completed work/decisions.

        Returns the surviving options and a list of suppression reasons (for
        audit/diagnostics).  The same memory that filters automatic fallback
        suggestions is also applied to model-authored ``offer_choices``.
        """
        with self._lock:
            data = self._load(dataset_id)
        done = {
            str(t.get("kind")) for t in data.get("tasks") or []
            if t.get("status", "done") == "done"
        }
        decisions = {
            str(d.get("key")) for d in data.get("decisions") or []
            if d.get("value") is not False
        }
        health_re = re.compile(r"体检|health\s*check|quality_report|数据质量报告", re.I)
        clean_re = re.compile(
            r"清洗|clean_data|删除异常|剔除异常|去掉异常|清理异常|剔除离群|删除离群|"
            r"outlier\s*(removal|cleaning)|remove\s+outliers?",
            re.I,
        )
        keep_clean_suppressed = bool(
            decisions & {"keep_outliers", "keep_all_rows", "skip_cleaning"}
        ) or "clean" in done
        kept: list[dict[str, Any]] = []
        suppressed: list[str] = []
        for option in options:
            if not isinstance(option, dict):
                continue
            haystack = " ".join(
                str(option.get(key) or "") for key in ("title", "description", "prompt")
            )
            if "health_check" in done and health_re.search(haystack):
                suppressed.append(f"health_check_done:{option.get('title', '')}")
                continue
            if keep_clean_suppressed and clean_re.search(haystack):
                suppressed.append(f"clean_or_keep_decision:{option.get('title', '')}")
                continue
            kept.append(option)
        return kept, suppressed

    def prompt_summary(self, dataset_id: str, version: str) -> str:
        if not dataset_id:
            return ""
        with self._lock:
            data = self.get(dataset_id, version)
        goals = [g.get("text", "") for g in data.get("goals") or [] if g.get("status", "active") == "active"][-3:]
        done_labels = []
        for task in data.get("tasks") or []:
            if task.get("status", "done") == "done":
                label = str(task.get("label") or _TASK_LABELS.get(str(task.get("kind")), task.get("kind")))
                if label and label not in done_labels:
                    done_labels.append(label)
        decisions = [str(d.get("text", "")) for d in data.get("decisions") or [] if d.get("text")]
        current = [
            r for r in data.get("results") or []
            if not r.get("stale") and str(r.get("dataset_version") or "") == str(version or r.get("dataset_version") or "")
        ]
        stale = [r for r in data.get("results") or [] if r.get("stale")]
        lines: list[str] = []
        if goals:
            lines.append("项目目标：" + "；".join(str(g) for g in goals)[:240])
        if done_labels:
            lines.append("已完成（不要重复建议或无条件重复执行）：" + "、".join(done_labels)[:200])
        if decisions:
            lines.append("用户决定（必须遵守，除非用户明确更改）：" + "；".join(decisions)[:300])
        if current:
            lines.append("可复用当前结果：" + "；".join(
                f"[{r.get('evidence_id') or r.get('run_id') or 'local'}] {r.get('tool')}: {r.get('summary', '')[:80]}"
                for r in current[-3:]
            )[:300])
        if stale:
            lines.append(
                f"过期结果：{len(stale)} 项基于旧数据版本；引用或复算前必须说明数据/版本变化与重算原因，不得当作当前结论。"
            )
        if not lines:
            return ""
        return "## 项目记忆（本地脱敏；不是授权）\n" + "\n".join(lines)[:1100]
