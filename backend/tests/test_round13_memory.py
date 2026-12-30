"""R13 analysis-memory unit and API regressions (synthetic, local only)."""
from __future__ import annotations

import pandas as pd
from fastapi.testclient import TestClient

from dataagent import sidecar
from dataagent.memory import ProjectMemoryStore
from dataagent.store import DatasetStore


def test_r13_memory_decisions_inheritance_and_stale_results(tmp_path):
    memory = ProjectMemoryStore(tmp_path / "memory")
    captured = memory.capture_decisions(
        "d1", "v1", "异常值请保留，不要删除长尾记录", scrub=lambda s: s,
    )
    assert [d["key"] for d in captured] == ["keep_outliers"]
    # The opposite instruction must not become a keep decision.
    assert memory.capture_decisions("d2", "v1", "不要保留异常值，请删除", scrub=lambda s: s) == []
    assert memory.decision("d2", "keep_outliers") is None

    memory.add_goal("d1", "v1", "按地区比较销售额", source="user")
    memory.record_task("d1", "v1", "health_check", "体检完成", run_id="r1")
    memory.record_result("d1", "v1", "aggregate", "按地区汇总销售额", run_id="r1", evidence_id="E1")
    memory.inherit("d1", "d2", "v2", reason="清洗派生，旧结果需重算")
    child = memory.get("d2", "v2")
    assert child["goals"] and child["goals"][0]["text"] == "按地区比较销售额"
    assert child["decisions"] and child["decisions"][0]["key"] == "keep_outliers"
    assert any(t["kind"] == "health_check" and t["inherited"] for t in child["tasks"])
    assert all(r["stale"] for r in child["results"])
    prompt = memory.prompt_summary("d2", "v2")
    assert "保留异常" in prompt and "过期结果" in prompt and "数据体检" in prompt
    # Completed health check + keep-outliers decision suppress repeated proposals.
    proposals = [{"id": "health_check"}, {"id": "clean"}, {"id": "group_a"}]
    assert [p["id"] for p in memory.filter_suggestions("d2", proposals)] == ["group_a"]

    # A version change marks existing results stale instead of silently reusing them.
    memory.record_result("d2", "v2", "compare_groups", "组间比较", run_id="r2", evidence_id="E2")
    visible = memory.get("d2", "v2")["results"]
    assert any(r["evidence_id"] == "E2" and not r["stale"] for r in visible)
    assert any(r["stale"] for r in visible)
    assert all(r["stale"] for r in memory.get("d2", "v3")["results"])

    # User editing and deletion.
    goal = memory.add_goal("d1", "v1", "旧目标", source="user")
    assert goal is not None
    updated = memory.update_item("d1", "goals", goal["id"], {"text": "新目标", "status": "done"})
    assert updated and updated["text"] == "新目标" and updated["status"] == "done"
    assert memory.delete_item("d1", "goals", goal["id"]) is True
    assert memory.delete_item("d1", "goals", goal["id"]) is False


def test_r13_memory_record_tool_inherits_derived_dataset(tmp_path):
    store = DatasetStore(tmp_path / "datasets")
    meta = store.ingest_frame(pd.DataFrame({"a": [1, 2], "b": [3, 4]}), "源数据")
    child = store.derive(meta.id, pd.DataFrame({"a": [1]}), "筛选副本", "filter", "保留 a>0")
    memory = ProjectMemoryStore(tmp_path / "memory", store=store)
    memory.capture_decisions(meta.id, store.version(meta.id), "保留异常记录", scrub=lambda s: s)
    memory.record_tool(
        dataset_id=meta.id, dataset_version=store.version(meta.id), tool="filter_rows",
        summary="筛选保存副本", run_id="r1", evidence_id="E1",
        ui={"new_dataset": {"id": child.id, "name": child.name}},
    )
    child_memory = memory.get(child.id, store.version(child.id))
    assert any(t["kind"] == "filter" and t["status"] == "done" for t in child_memory["tasks"])
    assert any(d["key"] == "keep_outliers" for d in child_memory["decisions"])
    parent_memory = memory.get(meta.id, store.version(meta.id))
    assert any(t["kind"] == "filter" for t in parent_memory["tasks"])


def test_r13_memory_api_view_edit_delete(tmp_path, monkeypatch):
    store = DatasetStore(tmp_path / "datasets")
    memory = ProjectMemoryStore(tmp_path / "memory", store=store)
    monkeypatch.setattr(sidecar, "STORE", store)
    monkeypatch.setattr(sidecar, "MEMORY", memory)
    monkeypatch.setattr(sidecar, "TOKEN", "")
    client = TestClient(sidecar.app)
    created = client.post(
        "/api/datasets", files={"file": ("商家.csv", "地区,销售额\n甲,10\n乙,20\n".encode())},
    )
    assert created.status_code == 200, created.text
    did = created.json()["dataset"]["id"]

    initial = client.get(f"/api/datasets/{did}/memory").json()["memory"]
    assert initial["goals"] == [] and initial["decisions"] == []
    goal = client.post(f"/api/datasets/{did}/memory/goals", json={"text": "比较各地区销售额"})
    assert goal.status_code == 200, goal.text
    gid = goal.json()["item"]["id"]
    decision = client.post(
        f"/api/datasets/{did}/memory/decisions",
        json={"key": "keep_outliers", "value": True, "text": "保留异常记录，不自动删除"},
    )
    assert decision.status_code == 200, decision.text
    did_item = decision.json()["item"]["id"]
    patched = client.patch(
        f"/api/datasets/{did}/memory/items/goals/{gid}", json={"text": "比较各地区平均销售额"},
    )
    assert patched.status_code == 200 and patched.json()["item"]["text"] == "比较各地区平均销售额"
    # Tasks/results can be deleted too.
    task = memory.record_task(did, store.version(did), "health_check", "体检完成")
    assert task is not None
    removed = client.delete(f"/api/datasets/{did}/memory/items/tasks/{task['id']}")
    assert removed.status_code == 200
    assert client.delete(f"/api/datasets/{did}/memory/items/goals/{gid}").status_code == 200
    remaining = client.get(f"/api/datasets/{did}/memory").json()["memory"]
    assert [d["id"] for d in remaining["decisions"]] == [did_item]
    assert remaining["goals"] == []
    assert client.delete(f"/api/datasets/{did}/memory").json()["ok"] is True
    assert client.get(f"/api/datasets/{did}/memory").json()["memory"]["decisions"] == []
