from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .agent.graph import run_agent
from .artifacts import ArtifactStore
from .config import settings
from .demo import make_demo_csv
from .models import (
    ChatRequest,
    DatasetMeta,
    DbImportRequest,
    PathImportRequest,
    RunToolRequest,
    SettingsTestRequest,
    SettingsUpdate,
)
from .notebook import build_notebook
from .privacy import AuditLog, PrivacyBroker, build_alias_map
from .profiling import build_digest
from .store import DatasetStore, excel_sheets
from .suggestions import build_insights, build_suggestions
from .tools.registry import ToolContext, catalog, execute
from .trace import TraceStore

TOKEN = os.environ.get("DATAAGENT_TOKEN", "")
MAX_UPLOAD = 300 * 1024 * 1024
_ALLOWED_IMPORT = {
    ".csv",
    ".tsv",
    ".txt",
    ".xlsx",
    ".xls",
    ".xlsm",
    ".parquet",
    ".json",
    ".jsonl",
    ".ndjson",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.ensure_dirs()
    settings.load_persisted()
    yield


app = FastAPI(title="DataAgent", version="0.1.1", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

STORE = DatasetStore(settings.datasets_dir)
ARTIFACTS = ArtifactStore(settings.artifacts_dir)
AUDIT = AuditLog(settings.audit_dir)
TRACE = TraceStore(settings.storage_dir / "traces")
BACKEND_DIR = Path(__file__).resolve().parents[1]


@app.middleware("http")
async def local_auth(request: Request, call_next):
    if TOKEN and request.url.path.startswith("/api") and request.url.path != "/api/health":
        if request.headers.get("x-dataagent-token") != TOKEN:
            return JSONResponse({"detail": "unauthorized"}, status_code=401)
    return await call_next(request)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": "0.1.1",
        "model_configured": bool(settings.llm_api_key),
        "model": settings.llm_model,
        "privacy_level": settings.privacy_level,
        "storage": str(settings.storage_dir),
    }


# --------------------------------------------------------------------------- settings
@app.get("/api/settings")
def get_settings() -> dict[str, Any]:
    return settings.public_dict()


@app.put("/api/settings")
def update_settings(payload: SettingsUpdate) -> dict[str, Any]:
    if payload.base_url is not None:
        settings.llm_base_url = payload.base_url.strip()
    if payload.api_key is not None and payload.api_key not in ("", "****"):
        settings.llm_api_key = payload.api_key.strip()
    if payload.model:
        settings.llm_model = payload.model.strip()
    if payload.temperature is not None:
        settings.llm_temperature = max(0.0, min(1.5, payload.temperature))
    if payload.privacy_level in ("schema", "aggregate", "strict"):
        settings.privacy_level = payload.privacy_level
    if payload.locale in ("zh", "en"):
        settings.locale = payload.locale
    settings.persist()
    return settings.public_dict()


@app.post("/api/settings/test")
async def test_settings(payload: SettingsTestRequest) -> dict[str, Any]:
    base_url = (payload.base_url or settings.llm_base_url).strip()
    model = (payload.model or settings.llm_model).strip()
    api_key = (payload.api_key or settings.llm_api_key).strip()
    if not api_key:
        return {"ok": False, "error": "missing api key"}

    from langchain_core.messages import HumanMessage
    from langchain_openai import ChatOpenAI

    try:
        llm = ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=0,
            max_tokens=8,
            timeout=20,
            max_retries=0,
        )
        response = await asyncio.wait_for(
            llm.ainvoke([HumanMessage(content="Reply with the single word OK.")]), timeout=25
        )
        return {"ok": True, "reply": str(response.content)[:120], "model": model}
    except Exception as exc:  # noqa: BLE001 - surfaced to the settings dialog
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:400]}


# --------------------------------------------------------------------------- datasets
def _meta_dict(meta: DatasetMeta) -> dict[str, Any]:
    payload = meta.model_dump()
    payload["has_profile"] = STORE.profile_path(meta.id).exists()
    return payload


@app.get("/api/datasets")
def list_datasets() -> dict[str, Any]:
    return {"datasets": [_meta_dict(m) for m in STORE.list()]}


def _sheet_names(source, filename: str) -> dict[str, list[str]]:
    if Path(filename).suffix.lower() not in {".xlsx", ".xlsm"}:
        raise HTTPException(400, "请选择 xlsx 或 xlsm 工作簿")
    try:
        return {"sheets": excel_sheets(source)}
    except Exception as exc:
        raise HTTPException(400, f"无法读取工作簿：{exc}") from exc


@app.post("/api/workbooks/from-path")
def workbook_path(req: PathImportRequest) -> dict[str, list[str]]:
    path = Path(req.path).expanduser()
    if not path.is_file():
        raise HTTPException(404, "文件不存在")
    return _sheet_names(path, path.name)


@app.post("/api/workbooks/upload")
def workbook_upload(file: UploadFile = File(...)) -> dict[str, list[str]]:
    if file.size and file.size > MAX_UPLOAD:
        raise HTTPException(413, "文件超过 300MB 限制")
    return _sheet_names(file.file, file.filename or "")


@app.post("/api/datasets")
async def upload_dataset(file: UploadFile = File(...), sheet: str | None = None) -> dict[str, Any]:
    data = await file.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "文件超过 300MB 限制")
    if not data:
        raise HTTPException(400, "空文件")
    try:
        meta = await asyncio.to_thread(STORE.save_upload, file.filename or "dataset.csv", data, sheet)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"无法读取文件：{exc}") from exc
    profile = await asyncio.to_thread(STORE.get_profile, meta.id, True)
    return {"dataset": _meta_dict(meta), "profile": profile.model_dump()}


@app.post("/api/datasets/from-path")
async def import_path(req: PathImportRequest) -> dict[str, Any]:
    path = Path(req.path).expanduser()
    if not path.exists() or not path.is_file():
        raise HTTPException(404, "文件不存在")
    if path.suffix.lower() not in _ALLOWED_IMPORT:
        raise HTTPException(400, "不支持的文件类型")
    try:
        meta = await asyncio.to_thread(STORE.ingest, path, req.name, sheet=req.sheet)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"无法读取文件：{exc}") from exc
    profile = await asyncio.to_thread(STORE.get_profile, meta.id, True)
    return {"dataset": _meta_dict(meta), "profile": profile.model_dump()}


@app.post("/api/datasets/demo")
async def create_demo() -> dict[str, Any]:
    path = settings.uploads_dir / f"demo_{uuid.uuid4().hex[:6]}.csv"
    await asyncio.to_thread(make_demo_csv, path)
    meta = await asyncio.to_thread(STORE.ingest, path, "示例销售数据（合成）")
    profile = await asyncio.to_thread(STORE.get_profile, meta.id, True)
    return {"dataset": _meta_dict(meta), "profile": profile.model_dump()}


def _redact_error(message: str, url: str) -> str:
    try:
        from sqlalchemy.engine import make_url

        password = make_url(url).password
    except Exception:  # noqa: BLE001 - invalid URL, nothing to redact
        password = None
    if password:
        message = message.replace(str(password), "***")
    return message[:400]


def _read_sql(url: str, query: str) -> tuple[pd.DataFrame, str]:
    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import make_url

    engine = create_engine(url, pool_pre_ping=True)
    chunks: list[pd.DataFrame] = []
    total = 0
    try:
        with engine.connect() as connection:
            for chunk in pd.read_sql(text(query), connection, chunksize=100_000):
                chunks.append(chunk)
                total += len(chunk)
                if total >= 1_000_000:
                    break
    finally:
        engine.dispose()
    frame = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    safe_url = make_url(url).render_as_string(hide_password=True)
    return frame, safe_url


@app.post("/api/datasets/from-db")
async def import_database(req: DbImportRequest) -> dict[str, Any]:
    query = req.query.strip().rstrip(";")
    if not re.match(r"^(select|with)\b", query, re.I):
        raise HTTPException(400, "只允许 SELECT / WITH 查询")
    try:
        frame, safe_url = await asyncio.to_thread(_read_sql, req.url.strip(), query)
    except Exception as exc:  # noqa: BLE001 - connection errors are shown to the user
        raise HTTPException(400, _redact_error(f"{type(exc).__name__}: {exc}", req.url)) from exc
    if frame.empty:
        raise HTTPException(400, "查询没有返回任何数据")
    meta = await asyncio.to_thread(
        STORE.ingest_frame, frame, req.name or "数据库查询", safe_url
    )
    profile = await asyncio.to_thread(STORE.get_profile, meta.id, True)
    return {"dataset": _meta_dict(meta), "profile": profile.model_dump()}


@app.get("/api/datasets/{dataset_id}")
def get_dataset(dataset_id: str) -> dict[str, Any]:
    try:
        meta = STORE.get(dataset_id)
    except KeyError as exc:
        raise HTTPException(404, "数据集不存在") from exc
    return {"dataset": _meta_dict(meta)}


@app.delete("/api/datasets/{dataset_id}")
def delete_dataset(dataset_id: str) -> dict[str, Any]:
    STORE.delete(dataset_id)
    STORE.profile_path(dataset_id).unlink(missing_ok=True)
    return {"ok": True}


@app.get("/api/datasets/{dataset_id}/preview")
def preview_dataset(dataset_id: str, limit: int = 30) -> dict[str, Any]:
    try:
        return STORE.preview(dataset_id, limit=min(max(limit, 1), 100))
    except KeyError as exc:
        raise HTTPException(404, "数据集不存在") from exc


@app.get("/api/datasets/{dataset_id}/profile")
async def get_profile(dataset_id: str, refresh: bool = False) -> dict[str, Any]:
    try:
        profile = await asyncio.to_thread(STORE.get_profile, dataset_id, refresh)
    except KeyError as exc:
        raise HTTPException(404, "数据集不存在") from exc
    return {
        "profile": profile.model_dump(),
        "digest": build_digest(profile),
        "insights": build_insights(profile),
    }


@app.get("/api/datasets/{dataset_id}/suggestions")
async def get_suggestions(dataset_id: str, locale: str = "zh") -> dict[str, Any]:
    try:
        profile = await asyncio.to_thread(STORE.get_profile, dataset_id)
    except KeyError as exc:
        raise HTTPException(404, "数据集不存在") from exc
    return {
        "proposals": [p.model_dump() for p in build_suggestions(profile, locale=locale)],
        "insights": build_insights(profile),
    }


# --------------------------------------------------------------------------- chat
@app.post("/api/chat")
async def chat(req: ChatRequest) -> StreamingResponse:
    try:
        profile = await asyncio.to_thread(STORE.get_profile, req.dataset_id)
    except KeyError as exc:
        raise HTTPException(404, "数据集不存在") from exc

    level = settings.privacy_level
    broker = PrivacyBroker(
        level=level,
        min_cell=settings.min_cell,
        alias_map=build_alias_map(profile, level),
    )
    run_id = uuid.uuid4().hex[:12]
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def emit(event: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, event)

    task = asyncio.create_task(
        run_agent(
            run_id=run_id,
            dataset_id=req.dataset_id,
            message=req.message,
            history=req.history,
            store=STORE,
            artifacts=ARTIFACTS,
            broker=broker,
            audit=AUDIT,
            locale=req.locale,
            emit=emit,
        )
    )

    async def stream():
        yield f"event: meta\ndata: {json.dumps({'run_id': run_id, 'privacy_level': level}, ensure_ascii=False)}\n\n"
        try:
            while True:
                event = await queue.get()
                event_type = event.get("type", "message")
                yield f"event: {event_type}\ndata: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"
                if event_type in ("done", "error"):
                    break
        finally:
            try:
                await asyncio.wait_for(task, timeout=3)
            except (TimeoutError, asyncio.CancelledError):
                task.cancel()

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# --------------------------------------------------------------------------- artifacts / meta
@app.get("/api/artifacts/{artifact_id}")
def get_artifact(artifact_id: str) -> dict[str, Any]:
    artifact = ARTIFACTS.get(artifact_id)
    if artifact is None:
        raise HTTPException(404, "图表/产物不存在")
    return artifact.model_dump()


@app.post("/api/artifacts/{artifact_id}/save")
def save_artifact(artifact_id: str) -> dict[str, Any]:
    artifact = ARTIFACTS.persist(artifact_id)
    if artifact is None:
        raise HTTPException(404, "图表/产物不存在")
    return {"ok": True, "artifact": artifact.model_dump()}


@app.get("/api/datasets/{dataset_id}/artifacts")
def list_artifacts(dataset_id: str) -> dict[str, Any]:
    return {"artifacts": [a.model_dump() for a in ARTIFACTS.list(dataset_id)]}


@app.post("/api/datasets/{dataset_id}/run-tool")
async def run_tool(dataset_id: str, req: RunToolRequest) -> dict[str, Any]:
    try:
        profile = await asyncio.to_thread(STORE.get_profile, dataset_id)
    except KeyError as exc:
        raise HTTPException(404, "数据集不存在") from exc

    level = settings.privacy_level
    broker = PrivacyBroker(
        level=level,
        min_cell=settings.min_cell,
        alias_map=build_alias_map(profile, level),
    )
    context = ToolContext(
        dataset_id=dataset_id,
        store=STORE,
        artifacts=ARTIFACTS,
        broker=broker,
        locale=settings.locale,
        run_id="direct",
    )
    result = await execute(req.tool, req.args, context)
    if result.ok:
        TRACE.append(
            dataset_id,
            tool=req.tool,
            args=req.args,
            ok=True,
            summary=result.summary,
            run_id="direct",
        )
    AUDIT.record(
        run_id="direct",
        kind="tool",
        tool=req.tool,
        payload=result.wire if result.ok else {"error": result.error},
        tokens=0,
        level=level,
    )
    artifacts = [
        artifact.model_dump()
        for artifact in (ARTIFACTS.get(artifact_id) for artifact_id in result.artifacts)
        if artifact is not None
    ]
    return {
        "ok": result.ok,
        "summary": broker.alias_map.scrub_text(result.summary) if result.ok else result.error,
        "wire": result.wire,
        "ui": result.ui,
        "artifacts": artifacts,
    }


@app.get("/api/datasets/{dataset_id}/notebook")
def export_notebook(dataset_id: str) -> Response:
    try:
        meta = STORE.get(dataset_id)
    except KeyError as exc:
        raise HTTPException(404, "数据集不存在") from exc
    notebook = build_notebook(
        dataset_id=dataset_id,
        dataset_name=meta.name,
        storage_dir=settings.storage_dir,
        backend_dir=BACKEND_DIR,
        traces=TRACE.read(dataset_id),
    )
    return Response(
        content=json.dumps(notebook, ensure_ascii=False, indent=1),
        media_type="application/x-ipynb+json",
        headers={"Content-Disposition": 'attachment; filename="analysis.ipynb"'},
    )


@app.get("/api/tools")
def list_tools(locale: str = "zh") -> dict[str, Any]:
    tools = catalog(locale)
    categories: dict[str, int] = {}
    for tool in tools:
        categories[tool["category"]] = categories.get(tool["category"], 0) + 1
    return {"tools": tools, "count": len(tools), "categories": categories}


@app.get("/api/audit")
def recent_audit(limit: int = 100) -> dict[str, Any]:
    return {"entries": AUDIT.recent(min(max(limit, 1), 500))}


@app.get("/")
def root() -> dict[str, str]:
    return {"app": "DataAgent", "docs": "/docs", "health": "/api/health"}


def main() -> None:
    import uvicorn

    settings.ensure_dirs()
    if getattr(sys, "frozen", False):
        # Windowed PyInstaller builds have no stdio; uvicorn's logging calls isatty().
        log_dir = settings.storage_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        stream = (log_dir / "sidecar.log").open("a", encoding="utf-8", buffering=1)
        sys.stdout = stream
        sys.stderr = stream
    port = int(os.environ.get("DATAAGENT_PORT", "8787"))
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")


if __name__ == "__main__":
    main()
