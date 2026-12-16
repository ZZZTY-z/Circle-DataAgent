from fastapi.testclient import TestClient
from openpyxl import Workbook

from dataagent import sidecar
from dataagent.store import DatasetStore


def test_workbooks(tmp_path, monkeypatch):
    path = tmp_path / "销售.xlsx"
    book = Workbook()
    book.active.append(["说明"])
    book.active.append(["首页"])
    sheet = book.create_sheet("明细 & #2")
    sheet.append(["金额", "备注"])
    for i in range(110):
        sheet.append([i, "正常" if i else None])
    book.create_sheet("空白")
    book.save(path)

    store = DatasetStore(tmp_path / "datasets")
    monkeypatch.setattr(sidecar, "STORE", store)
    monkeypatch.setattr(sidecar, "TOKEN", "")
    client = TestClient(sidecar.app)
    body = {"path": str(path)}
    files = {"file": (path.name, path.read_bytes())}
    expected = {"sheets": book.sheetnames}
    assert client.post("/api/workbooks/from-path", json=body).json() == expected
    assert client.post("/api/workbooks/upload", files=files).json() == expected
    for invalid in ["已删除", "空白"]:
        result = client.post("/api/datasets/from-path", json={**body, "sheet": invalid})
        assert result.status_code == 400
    assert store.list() == []

    for result in [
        client.post("/api/datasets/from-path", json={**body, "sheet": sheet.title}),
        client.post("/api/datasets", files=files, params={"sheet": sheet.title}),
    ]:
        assert result.status_code == 200, result.text
        meta = result.json()["dataset"]
        assert meta["name"] == "销售 · 明细 & #2"
        preview = client.get(f"/api/datasets/{meta['id']}/preview?limit=999").json()
        assert preview["columns"] == ["金额", "备注"]
        assert preview["total"] == 110 and len(preview["rows"]) == 100
        assert preview["rows"][0] == [0, None]
    assert store.preview(store.ingest(path).id)["rows"] == [["首页"]]
