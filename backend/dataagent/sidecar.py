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
from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .agent.graph import run_agent
from .agent.llm import is_external_endpoint, llm_recipient
from .agent.r12 import R12Runtime, get_hub
from .artifacts import ArtifactStore
from .bi.routes import router as bi_router
from .bi.service import BIService
from .build_info import APP_VERSION, build_info
from .config import settings
from .consent import ConsentError, ConsentManager
from .demo import make_demo_csv
from .levels import BASE_LEVELS, LEVEL_LABELS, normalize_base_level
from .memory import ProjectMemoryStore
from .models import (
    ChatRequest,
    ConsentApproveRequest,
    ConsentDenyRequest,
    ConsentRevokeRequest,
    DatasetMeta,
    DbImportRequest,
    PathImportRequest,
    RunToolRequest,
    SemanticProfileRevision,
    SettingsTestRequest,
    SettingsUpdate,
)
from .notebook import build_notebook
from .privacy import AuditLog, PrivacyBroker, build_alias_map
from .profiling import build_digest
from .semantic_profile import ProfileError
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


app = FastAPI(title="DataAgent", version=APP_VERSION, lifespan=lifespan)
app.include_router(bi_router)

app.add_middleware(
    CORSMiddleware,
    # The local API exposes raw consent previews and approval endpoints.  A
    # wildcard CORS policy lets arbitrary browser pages read/approve them when
    # the sidecar runs in development without a token.  Only the packaged
    # Electron renderer (opaque file origin) and local dev servers are allowed.
    allow_origins=["null", "file://"],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-DataAgent-Token"],
)

STORE = DatasetStore(settings.datasets_dir)
ARTIFACTS = ArtifactStore(settings.artifacts_dir)
AUDIT = AuditLog(settings.audit_dir)
CONSENT = ConsentManager(
    settings.storage_dir / "consent",
    audit=AUDIT,
    decision_timeout=float(os.environ.get("DATAAGENT_CONSENT_TIMEOUT", "120")),
    lineage=lambda did: STORE.get(did).parent_id,
)
TRACE = TraceStore(settings.storage_dir / "traces")
MEMORY = ProjectMemoryStore(settings.storage_dir / "memory", store=STORE)
BISVC = BIService(
    STORE,
    AUDIT,
    root=settings.storage_dir / "bi",
    privacy_provider=lambda: settings.privacy_level,
)
BACKEND_DIR = Path(__file__).resolve().parents[1]


@app.middleware("http")
async def local_auth(request: Request, call_next):
    if TOKEN and request.url.path.startswith("/api") and request.url.path != "/api/health":
        if request.headers.get("x-dataagent-token") != TOKEN:
            return JSONResponse({"detail": "unauthorized"}, status_code=401)
    return await call_next(request)


@app.get("/api/health")
def health() -> dict[str, Any]:
    info = build_info()
    return {
        "status": "ok",
        "version": info["version"],
        "build_id": info["build_id"],
        "built_at": info["built_at"],
        "source_fingerprint": info["source_fingerprint"],
        "packaged": info["packaged"],
        "model_configured": bool(settings.llm_api_key),
        "model": settings.llm_model,
        "privacy_level": settings.privacy_level,
        "privacy_levels": [{"id": k, "label": LEVEL_LABELS[k]} for k in BASE_LEVELS],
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
    if payload.privacy_level is not None:
        # L3/L4 are never standing settings. Anything outside L0-L2 is
        # rejected explicitly rather than silently persisted.
        if payload.privacy_level not in BASE_LEVELS and payload.privacy_level not in ("schema", "aggregate", "strict"):
            raise HTTPException(422, "全局档位只能是 L0/L1/L2；L3/L4 必须逐次申请并由用户批准")
        settings.privacy_level = normalize_base_level(payload.privacy_level)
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
    MEMORY.delete(dataset_id)
    BISVC.purge_dataset(dataset_id)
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
    proposals = [p.model_dump() for p in build_suggestions(profile, locale=locale)]
    return {
        "proposals": MEMORY.filter_suggestions(dataset_id, proposals),
        "insights": build_insights(profile),
    }


# --------------------------------------------------------------------------- analysis memory
def _memory_version(dataset_id: str) -> str:
    try:
        return str(STORE.version(dataset_id))
    except KeyError as exc:
        raise HTTPException(404, "数据集不存在") from exc


def _scrub_memory_text(dataset_id: str, text: Any, limit: int = 300) -> str:
    """Memory text is scrubbed through the same broker policy as profile wording."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    try:
        profile = STORE.get_profile(dataset_id)
        level = settings.privacy_level
        broker = PrivacyBroker(
            level=level, min_cell=settings.min_cell, alias_map=build_alias_map(profile, level)
        )
        try:
            broker.install_label_aliases(STORE.load_pandas(dataset_id))
        except Exception:  # noqa: BLE001
            pass
        cleaned = broker.alias_map.scrub_value_text(broker.scrub_user_text(raw))
    except Exception:  # noqa: BLE001 - fail closed rather than persisting raw text
        return ""
    return cleaned.strip()[:limit]


@app.get("/api/datasets/{dataset_id}/memory")
def get_memory(dataset_id: str) -> dict[str, Any]:
    return {"memory": MEMORY.get(dataset_id, _memory_version(dataset_id))}


@app.post("/api/datasets/{dataset_id}/memory/goals")
def add_memory_goal(dataset_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    version = _memory_version(dataset_id)
    text = _scrub_memory_text(dataset_id, payload.get("text"), 200)
    if not text:
        raise HTTPException(422, "目标内容为空或无法安全保存")
    item = MEMORY.add_goal(dataset_id, version, text, source="user")
    return {"ok": True, "item": item}


@app.post("/api/datasets/{dataset_id}/memory/decisions")
def add_memory_decision(dataset_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    version = _memory_version(dataset_id)
    text = _scrub_memory_text(dataset_id, payload.get("text"), 200)
    key = str(payload.get("key") or "").strip().lower()
    if not text or not key:
        raise HTTPException(422, "决定内容或标识为空")
    item = MEMORY.add_decision(dataset_id, version, key, payload.get("value", True), text)
    return {"ok": True, "item": item}


@app.patch("/api/datasets/{dataset_id}/memory/items/{kind}/{item_id}")
def update_memory_item(
    dataset_id: str, kind: str, item_id: str, payload: dict[str, Any] = Body(...)
) -> dict[str, Any]:
    if kind not in {"goals", "decisions", "tasks", "results"}:
        raise HTTPException(404, "未知的记忆类型")
    _memory_version(dataset_id)
    changes: dict[str, Any] = {}
    for field in ("text", "summary"):
        if isinstance(payload.get(field), str):
            scrubbed = _scrub_memory_text(dataset_id, payload[field], 260)
            if not scrubbed:
                raise HTTPException(422, "内容为空或无法安全保存")
            changes[field] = scrubbed
    for field in ("status", "value", "stale"):
        if field in payload:
            changes[field] = payload[field]
    item = MEMORY.update_item(dataset_id, kind, item_id, changes)
    if item is None:
        raise HTTPException(404, "记忆条目不存在")
    return {"ok": True, "item": item}


@app.delete("/api/datasets/{dataset_id}/memory/items/{kind}/{item_id}")
def delete_memory_item(dataset_id: str, kind: str, item_id: str) -> dict[str, Any]:
    if kind not in {"goals", "decisions", "tasks", "results"}:
        raise HTTPException(404, "未知的记忆类型")
    _memory_version(dataset_id)
    if not MEMORY.delete_item(dataset_id, kind, item_id):
        raise HTTPException(404, "记忆条目不存在")
    return {"ok": True}


@app.delete("/api/datasets/{dataset_id}/memory")
def clear_memory(dataset_id: str) -> dict[str, Any]:
    _memory_version(dataset_id)
    MEMORY.clear(dataset_id)
    return {"ok": True}


# --------------------------------------------------------------------------- R12 semantic profile
def _r12_profile(dataset_id: str) -> dict[str, Any]:
    """Ensure/read the local semantic profile without touching cell values."""
    try:
        profile = STORE.get_profile(dataset_id)
    except KeyError as exc:
        raise HTTPException(404, "数据集不存在") from exc
    hub = get_hub(settings.storage_dir / "r12")
    try:
        return hub.profiles.ensure(
            dataset_id,
            [{"name": c.name, "dtype": c.dtype} for c in profile.columns],
            str(STORE.version(dataset_id)),
        )
    except ProfileError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/api/datasets/{dataset_id}/semantic-profile")
def get_semantic_profile(dataset_id: str) -> dict[str, Any]:
    return _r12_profile(dataset_id)


@app.patch("/api/datasets/{dataset_id}/semantic-profile")
def revise_semantic_profile(dataset_id: str, req: SemanticProfileRevision) -> dict[str, Any]:
    _r12_profile(dataset_id)
    try:
        physical = STORE.get_profile(dataset_id)
        level = settings.privacy_level
        broker = PrivacyBroker(
            level=level, min_cell=settings.min_cell, alias_map=build_alias_map(physical, level)
        )
        # Sanitize user-entered semantic wording before it becomes persistent
        # model-facing metadata. Value labels are aliased locally only.
        try:
            broker.install_label_aliases(STORE.load_pandas(dataset_id))
        except Exception:
            pass
        operations = []
        for op in req.operations:
            item = op.model_dump(exclude_none=True)
            if item.get("meaning") is not None:
                item["meaning"] = broker.scrub_user_text(str(item["meaning"]))[:160]
            operations.append(item)
        reason = broker.scrub_user_text(req.reason or "")[:120]
    except KeyError as exc:
        raise HTTPException(404, "数据集不存在") from exc
    hub = get_hub(settings.storage_dir / "r12")
    try:
        return hub.profiles.revise(
            dataset_id,
            req.expected_version,
            operations,
            reason=reason,
        )
    except ProfileError as exc:
        raise HTTPException(409 if exc.code in ("profile_version_conflict", "dtype_role_conflict") else 422, str(exc)) from exc


# --------------------------------------------------------------------------- R12 observability
@app.get("/api/r12/skills")
def r12_skills() -> dict[str, Any]:
    """Static code catalog.  Loading is per-run/model tool and never persistent."""
    hub = get_hub(settings.storage_dir / "r12")
    return {"skills": hub.skills.catalog(), "grants_authority": False}


@app.get("/api/r12/runs/{run_id}/{section}")
def r12_run_section(run_id: str, section: str) -> dict[str, Any]:
    """Whitelisted, value-free R12 run records (ledger/plan/quality/summary)."""
    if section not in {"summary", "ledger", "plan", "quality"}:
        raise HTTPException(404, "未知的 R12 记录类型")
    hub = get_hub(settings.storage_dir / "r12")
    record = hub.get_run(run_id)
    if record is None:
        raise HTTPException(404, "运行记录不存在")
    if section == "summary":
        return {
            "run_id": record.get("run_id"),
            "dataset_id": record.get("dataset_id"),
            "profile_version": record.get("profile_version"),
            "level": record.get("level"),
            "plan_version": (record.get("plan") or {}).get("version"),
            "plan_status": (record.get("plan") or {}).get("status"),
            "quality_status": (record.get("quality") or {}).get("final_status"),
            "counters": record.get("cache"),
            "skills": record.get("skills"),
        }
    return {"run_id": run_id, section: record.get(section)}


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
    recipient = llm_recipient()
    external_api = is_external_endpoint()
    runtime = R12Runtime(
        get_hub(settings.storage_dir / "r12"),
        principal=recipient or "local-ui",
        conversation_id=req.conversation_id or "",
    )
    runtime.memory = MEMORY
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
            consent=CONSENT,
            recipient=recipient,
            external_api=external_api,
            runtime=runtime,
            clarification=req.clarification.model_dump(exclude_none=True) if req.clarification else None,
        )
    )

    async def stream():
        yield f"event: meta\ndata: {json.dumps({'run_id': run_id, 'privacy_level': level, 'recipient': recipient, 'external_api': external_api}, ensure_ascii=False)}\n\n"
        try:
            while True:
                event = await queue.get()
                event_type = event.get("type", "message")
                yield f"event: {event_type}\ndata: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"
                if event_type in ("done", "error"):
                    break
        finally:
            await queue.put({"type": "_stream_closed"})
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
    tool_args = dict(req.args)
    # Direct panel runs honour stored user decisions too (same rule as chat).
    if req.tool == "clean_data":
        try:
            keep_outliers = MEMORY.decision(dataset_id, "keep_outliers")
            keep_all = MEMORY.decision(dataset_id, "keep_all_rows")
            if isinstance(keep_outliers, dict) and keep_outliers.get("value"):
                if tool_args.get("outlier", "remove") in ("remove", "clip", None):
                    tool_args["outlier"] = "none"
            if isinstance(keep_all, dict) and keep_all.get("value"):
                tool_args["outlier"] = "none"
                tool_args["duplicates"] = False
        except Exception:  # noqa: BLE001 - advisory only
            pass
    result = await execute(req.tool, tool_args, context)
    if result.ok and not result.disclosure:
        try:
            MEMORY.record_tool(
                dataset_id=dataset_id,
                dataset_version=str(STORE.version(dataset_id)),
                tool=req.tool,
                summary=broker._scrub_string(str(result.summary or ""))[:240],
                run_id="direct",
                artifact_ids=list(result.artifacts or []),
                ui=result.ui if isinstance(result.ui, dict) else {},
            )
        except Exception:  # noqa: BLE001 - memory is advisory, never blocks the tool
            pass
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


# --------------------------------------------------------------------------- progressive disclosure
def _consent_http_error(exc: ConsentError) -> HTTPException:
    status = 404 if exc.code in {"request_not_pending", "grant_not_found", "grant_unknown"} else 409
    if exc.code in {"invalid_decision", "invalid_ttl", "preview_mismatch", "invalid_request_id"}:
        status = 422
    return HTTPException(status_code=status, detail={"code": exc.code, "message": exc.message})


@app.get("/api/consent/requests")
@app.get("/api/consent/pending")
def consent_pending() -> dict[str, Any]:
    return {
        "requests": CONSENT.pending_requests(),
        "privacy_level": settings.privacy_level,
        "privacy_levels": [{"id": k, "label": LEVEL_LABELS[k]} for k in BASE_LEVELS],
        "recipient": llm_recipient(),
        "external_api": is_external_endpoint(),
    }


@app.post("/api/consent/requests/{request_id}/approve")
def consent_approve(request_id: str, req: ConsentApproveRequest) -> dict[str, Any]:
    try:
        decided = CONSENT.decide(
            request_id,
            decision="approve",
            preview_sha256=req.preview_sha256,
            ttl_seconds=req.ttl_seconds,
        )
    except ConsentError as exc:
        raise _consent_http_error(exc) from exc
    grant = next((g for g in CONSENT.list_grants(include_inactive=True) if g.get("request_id") == request_id), None)
    return {
        "ok": True,
        "request_id": request_id,
        "approved": True,
        "reason": "approved",
        "request": decided,
        "grant": grant,
    }


@app.post("/api/consent/requests/{request_id}/deny")
def consent_deny(request_id: str, req: ConsentDenyRequest | None = None) -> dict[str, Any]:
    try:
        decided = CONSENT.decide(request_id, decision="deny")
    except ConsentError as exc:
        raise _consent_http_error(exc) from exc
    return {
        "ok": True,
        "request_id": request_id,
        "approved": False,
        "reason": "user_denied",
        "request": decided,
    }


@app.get("/api/consent/grants")
def consent_grants(include_inactive: bool = False) -> dict[str, Any]:
    grants = []
    for grant in CONSENT.list_grants(include_inactive=include_inactive):
        # Never expose issued bearer tokens or cached preview contents here.
        public_grant = {
            k: v for k, v in grant.items()
            if k in {
                "grant_id", "grant_type", "request_id", "dataset_id", "version", "level",
                "fields", "row_start", "row_count", "purpose", "recipient", "external_api",
                "created_at", "expires_at", "preview_sha256", "revoked_at", "revoke_reason_code", "uses",
            }
        }
        public_grant["id"] = grant.get("grant_id")
        public_grant["scope"] = (
            f"数据集 {grant.get('dataset_id')}（版本 {str(grant.get('version', ''))[:12]}）；"
            f"第 {grant.get('row_start')}–{int(grant.get('row_start', 0)) + int(grant.get('row_count', 1)) - 1} 行；"
            f"字段 {', '.join(grant.get('fields', []))}；档位 {grant.get('level')}；接收方 {grant.get('recipient')}"
        )
        grants.append(public_grant)
    return {"grants": grants}


@app.post("/api/consent/grants/{grant_id}/revoke")
def consent_revoke(grant_id: str, req: ConsentRevokeRequest | None = None) -> dict[str, Any]:
    existing = CONSENT.grant(grant_id)
    try:
        grant = CONSENT.revoke(grant_id, reason_code="user_revoked")
    except ConsentError as exc:
        raise _consent_http_error(exc) from exc
    BISVC.note_revocation(dataset_id=(existing or grant).get("dataset_id"), reason="user_revoked")
    return {"ok": True, "grant_id": grant.get("grant_id"), "revoked_at": grant.get("revoked_at"), "revoke_reason_code": grant.get("revoke_reason_code")}


@app.post("/api/consent/revoke-all")
def consent_revoke_all(dataset_id: str | None = None) -> dict[str, Any]:
    try:
        count = CONSENT.revoke_all(dataset_id=dataset_id, reason_code="user_revoked")
    except ConsentError as exc:
        raise _consent_http_error(exc) from exc
    BISVC.note_revocation(dataset_id=dataset_id, reason="user_revoked")
    return {"ok": True, "revoked": count}


@app.get("/api/consent/metrics")
def consent_metrics() -> dict[str, Any]:
    metrics = CONSENT.metrics()
    return {"metrics": metrics, **metrics}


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
