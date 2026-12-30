"""Model-facing disclosure application.  It can ask; it cannot approve."""
from __future__ import annotations

from pydantic import BaseModel, Field

from ..consent import ConsentError
from ..models import ToolResult
from .registry import ToolContext, tool


class RequestDataAccessParams(BaseModel):
    level: str = Field(description="申请档位，仅可为 L3（原始分类标签+掩码样本）或 L4（精确字段原值）")
    fields: list[str] = Field(min_length=1, max_length=10, description="真实字段名（受控别名也可），只列完成任务所需的最小字段集")
    purpose: str = Field(min_length=1, max_length=500, description="具体、可向用户解释的用途；不要包含样本值")
    row_start: int = Field(default=0, ge=0, description="样本起始行（0 基）；L4 只返回此范围内的行")
    row_count: int = Field(default=5, ge=1, le=20, description="样本行数，最大 20；仅申请必要的最小范围")


@tool(
    "request_data_access",
    category="privacy",
    title_zh="申请用户授权披露",
    title_en="Request consented disclosure",
    description=(
        "当且仅当受控摘要/本地分析不足以完成用户当前任务时，申请 L3 或 L4。"
        "调用只生成待审批预览，不会立即得到数据；必须由本地用户在界面上明确批准。"
        "L3：原始分类标签（非 PII）+ 掩码样本；L4：指定字段、指定行范围的精确原值。"
        "用户拒绝后不得用其他工具、字段组合、编码或重复申请绕过；请改用聚合/本地计算并说明局限。"
    ),
    params=RequestDataAccessParams,
    column_fields=("fields",),
)
async def request_data_access(ctx: ToolContext, p: RequestDataAccessParams) -> ToolResult:
    if ctx.consent is None:
        return ToolResult(
            ok=False,
            error_code="consent_unavailable",
            error="当前运行未启用用户授权通道，不能申请 L3/L4；请使用受控摘要/聚合统计并说明局限。",
        )
    try:
        result = await ctx.consent.request_access(
            store=ctx.store,
            dataset_id=ctx.dataset_id,
            fields=p.fields,
            level=p.level,
            purpose=p.purpose,
            row_start=p.row_start,
            row_count=p.row_count,
            recipient=ctx.recipient,
            external_api=ctx.external_api,
            run_id=ctx.run_id,
            emit=ctx.emit,
        )
    except ConsentError as exc:
        return ToolResult(ok=False, error_code=exc.code, error=f"{exc.code}: {exc.message}")
    except Exception:  # noqa: BLE001 - never surface raw data in an error
        return ToolResult(
            ok=False,
            error_code="consent_internal_error",
            error="授权申请未能安全完成，已拒绝披露；请改用受控统计/本地计算并说明局限。",
        )
    return ToolResult(
        ok=True,
        summary=(
            "受控披露已获用户明确批准并发送。"
            "该内容仅在当前授权范围/有效期内可用；请完成原任务并说明口径。"
        ),
        disclosure=result,
    )


__all__ = ["request_data_access", "RequestDataAccessParams"]
