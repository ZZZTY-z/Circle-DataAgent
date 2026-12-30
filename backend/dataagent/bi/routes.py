"""Local-only BI HTTP routes, mounted by the sidecar at /api/bi."""
from __future__ import annotations

from typing import Any, Callable

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, StrictBool

from .errors import BIError
from .registry import (
    CACHE_KEY_VERSION,
    METRICS,
    METRICS_REGISTRY_SHA256,
    NARRATIVE_VERSION,
    REPORT_TEMPLATE_VERSION,
    SEMANTICS_VERSION,
    SPEC_SCHEMA_VERSION,
)
from .skill import skill_catalog
from .usage import attach_usage, local_usage, usage_fields

router = APIRouter(prefix="/api/bi", tags=["bi"])


class DraftRequest(BaseModel):
    dataset_id: str
    title: str | None = None


class NLPlanRequest(BaseModel):
    message: str


class SpecRequest(BaseModel):
    spec: Any


class PreviewRequest(BaseModel):
    spec: Any
    stage: str = "filter"


class SaveRequest(BaseModel):
    spec: Any
    stage: str = "save"


class ReportPreviewRequest(BaseModel):
    snapshot_id: str


class ReportExportRequest(BaseModel):
    snapshot_id: str
    # StrictBool avoids the classic bool("false") / bool(1) coercion trap.
    confirmed: StrictBool = False
    recipient: str = Field(default="local_file")


def _svc(request: Request) -> Any:
    # C-03: the principal is server-side state only.  A client-supplied header can
    # never select, impersonate or switch user identity for BI reads/exports.
    # Imported lazily so the BI router can be used with a test-mounted sidecar.
    from .. import sidecar

    return sidecar.BISVC


def _call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    try:
        return fn(*args, **kwargs)
    except BIError as exc:
        details = dict(exc.details or {})
        usage = details.get("usage")
        if not isinstance(usage, dict) or "char_proxy" not in usage:
            cache_hit = details.get("cache_hit")
            usage = local_usage(
                str(details.get("op") or details.get("stage") or "error"),
                data_version=details.get("data_version"),
                cache={"hit": bool(cache_hit)} if cache_hit is not None else {"hit": None},
                recipient=str(details.get("recipient") or "local:view"),
            )
        details["usage"] = usage
        for key, value in usage_fields(usage).items():
            details.setdefault(key, value)
        details["llm_calls"] = int(usage.get("llm_calls") or 0)
        raise HTTPException(
            status_code=exc.status,
            detail={"code": exc.code, "message": exc.message, **details},
        ) from exc


def _local_envelope(payload: dict[str, Any], op: str, **kwargs: Any) -> dict[str, Any]:
    return attach_usage(payload, local_usage(op, **kwargs))


def _metric_registry() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for mid, meta in METRICS.items():
        out.append({
            "id": mid,
            "name": meta.get("name"),
            "formula": meta.get("formula"),
            "unit": meta.get("unit"),
            "missing": meta.get("missing") or meta.get("missing_policy") or meta.get("missing_text"),
            "additive": bool(meta.get("additive")),
        })
    return out


@router.get("/meta")
def bi_meta(request: Request) -> dict[str, Any]:
    svc = _svc(request)
    metrics = _call(svc.metrics)
    registry = _metric_registry()
    return _local_envelope({
        "semantics_version": SEMANTICS_VERSION,
        "spec_schema_version": SPEC_SCHEMA_VERSION,
        "narrative_version": NARRATIVE_VERSION,
        "report_template_version": REPORT_TEMPLATE_VERSION,
        "cache_key_version": CACHE_KEY_VERSION,
        "metrics_registry_sha256": METRICS_REGISTRY_SHA256,
        "metrics": registry,
        "policies": metrics,
        "skills": skill_catalog(),
        "channels": [
            {"id": "local:view", "label": "本地查看", "description": "本地 L0–L2 计算与展示，不向模型或云端披露"},
            {"id": "local_file", "label": "导出文件", "description": "导出仅含汇总的本地 PDF，文件另存后无法远程撤回"},
            {"id": "cloud", "label": "发送云端", "description": "未实现，默认拒绝"},
            {"id": "ai", "label": "向 AI 披露聚合结果", "description": "未实现；如未来出站，仅受控汇总并适用 n≥5 抑制"},
        ],
    }, "meta")


@router.get("/audit")
def bi_audit(request: Request, limit: int = 100) -> dict[str, Any]:
    svc = _svc(request)
    return _local_envelope({"entries": _call(svc.audit_entries, limit=limit), "metrics": _call(svc.metrics)}, "audit")


@router.get("/schema/{dataset_id}")
def bi_schema(dataset_id: str, request: Request) -> dict[str, Any]:
    svc = _svc(request)
    return _call(svc.get_schema, dataset_id)


@router.post("/draft")
def bi_draft(payload: DraftRequest, request: Request) -> dict[str, Any]:
    svc = _svc(request)
    return _call(svc.draft, payload.dataset_id, payload.title)


@router.post("/datasets/{dataset_id}/nl-plan")
def bi_nl_plan(dataset_id: str, payload: NLPlanRequest, request: Request) -> dict[str, Any]:
    svc = _svc(request)
    # Local rules only. No provider is configured here, so no paid/real LLM is called.
    return _call(svc.nl_plan, dataset_id, payload.message, None)


@router.post("/dashboards")
def bi_create(payload: SpecRequest, request: Request) -> dict[str, Any]:
    svc = _svc(request)
    return _call(svc.create_dashboard, payload.spec, stage="create")


@router.get("/dashboards")
def bi_list(request: Request, dataset_id: str | None = None) -> dict[str, Any]:
    svc = _svc(request)
    return _local_envelope({"dashboards": _call(svc.list_dashboards, dataset_id)}, "list")


@router.get("/dashboards/{dashboard_id}")
def bi_open(dashboard_id: str, request: Request) -> dict[str, Any]:
    svc = _svc(request)
    return _call(svc.open_dashboard, dashboard_id)


@router.post("/dashboards/{dashboard_id}/preview")
def bi_preview(dashboard_id: str, payload: PreviewRequest, request: Request) -> dict[str, Any]:
    svc = _svc(request)
    return _call(svc.preview_dashboard, dashboard_id, payload.spec, stage=payload.stage)


@router.put("/dashboards/{dashboard_id}")
def bi_save(dashboard_id: str, payload: SaveRequest, request: Request) -> dict[str, Any]:
    svc = _svc(request)
    return _call(svc.update_dashboard, dashboard_id, payload.spec, stage=payload.stage)


@router.post("/dashboards/{dashboard_id}/refresh")
def bi_refresh(dashboard_id: str, payload: SaveRequest, request: Request) -> dict[str, Any]:
    svc = _svc(request)
    return _call(svc.update_dashboard, dashboard_id, payload.spec, stage="refresh")


@router.delete("/dashboards/{dashboard_id}")
def bi_delete(dashboard_id: str, request: Request) -> dict[str, Any]:
    svc = _svc(request)
    _call(svc.delete_dashboard, dashboard_id)
    return _local_envelope({"ok": True}, "delete")


@router.get("/snapshots/{snapshot_id}")
def bi_snapshot(snapshot_id: str, request: Request) -> dict[str, Any]:
    svc = _svc(request)
    snapshot = _call(svc.get_snapshot, snapshot_id)
    usage = local_usage(
        "open",
        data_version=snapshot.get("data_version"),
        cache={"hit": True, "kind": "persisted_snapshot", "cache_key": snapshot.get("cache_key")},
    )
    return attach_usage({"snapshot": snapshot}, usage)


@router.post("/reports/preview")
def bi_report_preview(payload: ReportPreviewRequest, request: Request) -> dict[str, Any]:
    svc = _svc(request)
    return _call(svc.report, payload.snapshot_id, recipient="local_file", confirmed=False)


@router.post("/reports/export")
def bi_report_export(payload: ReportExportRequest, request: Request) -> dict[str, Any]:
    svc = _svc(request)
    if payload.confirmed is not True:
        usage = local_usage("export_confirm_required", recipient="local_file", cache={"hit": None})
        raise HTTPException(
            status_code=422,
            detail={
                "code": "confirmation_required",
                "message": "本地导出前必须确认导出范围与接收风险提示（confirmed=true）",
                "usage": usage,
                **usage_fields(usage),
            },
        )
    recipient = "local_file" if payload.recipient in ("local:export", "local_file") else payload.recipient
    return _call(svc.report, payload.snapshot_id, recipient=recipient, confirmed=True)
