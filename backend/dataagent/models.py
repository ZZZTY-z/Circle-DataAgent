from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

DType = Literal["numeric", "categorical", "datetime", "text", "boolean", "unknown"]
Role = Literal["feature", "target", "time", "id", "ignore"]
Severity = Literal["info", "warn", "error"]

I18nText = dict[str, str]


def now_iso() -> str:
    return datetime.now(UTC).astimezone().isoformat(timespec="seconds")


def tr(text: I18nText | str | None, locale: str = "zh") -> str:
    if text is None:
        return ""
    if isinstance(text, str):
        return text
    return text.get(locale) or text.get("zh") or text.get("en") or ""


class QualityIssue(BaseModel):
    code: str
    column: str | None = None
    value: float | None = None
    severity: Severity = "warn"


class ColumnProfile(BaseModel):
    name: str
    dtype: DType
    role: Role = "feature"
    missing: float = 0.0
    unique: int = 0
    n: int = 0
    mean: float | None = None
    std: float | None = None
    min: float | None = None
    q1: float | None = None
    median: float | None = None
    q3: float | None = None
    max: float | None = None
    skew: float | None = None
    kurtosis: float | None = None
    # Round-7 robust distribution summary (outlier- and heavy-tail-aware).
    iqr: float | None = None
    p5: float | None = None
    p95: float | None = None
    mad: float | None = None
    top_values: list[dict[str, Any]] = Field(default_factory=list)
    date_min: str | None = None
    date_max: str | None = None
    is_pii: bool = False
    sensitive: bool = False
    flags: list[str] = Field(default_factory=list)


class Correlation(BaseModel):
    a: str
    b: str
    value: float
    n: int = 0
    method: str = "pearson"


class Interaction(BaseModel):
    value: str
    a: str
    b: str
    p_value: float
    partial_eta2: float
    top_cells: list[dict[str, Any]] = Field(default_factory=list)


class DatasetProfile(BaseModel):
    dataset_id: str
    name: str
    rows: int
    cols: int
    memory_mb: float
    duplicate_rows: int
    columns: list[ColumnProfile] = Field(default_factory=list)
    correlations: list[Correlation] = Field(default_factory=list)
    associations: list[Correlation] = Field(default_factory=list)
    interactions: list[Interaction] = Field(default_factory=list)
    time_column: str | None = None
    target_candidates: list[str] = Field(default_factory=list)
    quality_score: int = 100
    issues: list[QualityIssue] = Field(default_factory=list)
    created_at: str = Field(default_factory=now_iso)
    # R12-R4/P-05: a cached profile is valid only for the exact data snapshot
    # and profile algorithm format that produced it.  Missing values in old
    # cache files fail closed (cache miss -> recompute).
    dataset_version: str = ""
    profile_format_version: int = 0


class DatasetMeta(BaseModel):
    id: str
    name: str
    source_path: str
    parquet_path: str
    rows: int
    cols: int
    size_mb: float
    created_at: str = Field(default_factory=now_iso)
    parent_id: str | None = None
    derived_kind: str | None = None
    derivation_rule: str | None = None


class Artifact(BaseModel):
    id: str
    dataset_id: str
    kind: Literal["chart", "table", "model", "text"]
    title: I18nText = Field(default_factory=dict)
    caption: I18nText = Field(default_factory=dict)
    plotly: dict[str, Any] | None = None
    table: dict[str, Any] | None = None
    stats: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=now_iso)


class Proposal(BaseModel):
    id: str
    category: str
    title: I18nText
    rationale: I18nText
    steps: list[str] = Field(default_factory=list)
    charts: list[str] = Field(default_factory=list)
    priority: float = 0.5
    seconds: int = 10
    columns: list[str] = Field(default_factory=list)


class ToolResult(BaseModel):
    ok: bool = True
    summary: str = ""
    wire: dict[str, Any] = Field(default_factory=dict)
    ui: dict[str, Any] = Field(default_factory=dict)
    artifacts: list[str] = Field(default_factory=list)
    error: str | None = None
    error_code: str | None = None
    # Internal-only capability for the graph's single model-egress gateway.
    # Never serialized to API/UI/logs; it carries the exact approved preview.
    disclosure: dict[str, Any] | None = Field(default=None, exclude=True)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    # Client-side provenance marker for a reply produced after an approved
    # elevated disclosure.  Such turns are never replayed across runs.
    contains_disclosure: bool = False


class ClarificationResponse(BaseModel):
    """Structured answer to a clarification.  It cannot carry any authority."""

    model_config = ConfigDict(extra="forbid")
    action: Literal["option", "custom", "skip", "reject"]
    option_id: Literal["refund_rate_orders", "refund_rate_amount", "both"] | None = None
    text: str | None = Field(default=None, max_length=200)
    question_id: str | None = Field(default=None, max_length=80)

    @model_validator(mode="after")
    def _shape(self) -> ClarificationResponse:
        if self.action == "option" and self.option_id is None:
            raise ValueError("option action requires a known option_id")
        if self.action == "custom" and not (self.text or "").strip():
            raise ValueError("custom action requires non-empty text")
        if self.action in ("option", "skip", "reject") and self.text not in (None, ""):
            raise ValueError("text is only accepted for the custom action")
        return self


class ChatRequest(BaseModel):
    # New model-facing parameters are closed: privacy_level / approve / grant_id
    # / token / enabled_groups and every other authority-looking field are
    # rejected by validation instead of being silently ignored or forwarded.
    model_config = ConfigDict(extra="forbid")
    dataset_id: str
    message: str
    history: list[ChatTurn] = Field(default_factory=list)
    locale: str = "zh"
    conversation_id: str | None = Field(default=None, max_length=80, pattern=r"^[A-Za-z0-9_.:-]*$")
    clarification: ClarificationResponse | None = None


class SemanticProfileOperation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["confirm", "edit", "deny", "set_unknown"]
    name: str = Field(min_length=1, max_length=200)
    meaning: str | None = Field(default=None, max_length=160)
    role: Literal["feature", "target", "time", "id", "ignore"] | None = None
    # Accepted only so a mismatching dtype can be rejected explicitly; the
    # semantic API can never mutate the physical schema type.
    dtype: str | None = Field(default=None, max_length=30)


class SemanticProfileRevision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_version: int = Field(ge=1)
    operations: list[SemanticProfileOperation] = Field(min_length=1, max_length=20)
    reason: str = Field(default="", max_length=120)


class SuggestRequest(BaseModel):
    locale: str = "zh"
    use_llm: bool = False


class SqlRequest(BaseModel):
    sql: str
    limit: int = 100


class SettingsUpdate(BaseModel):
    base_url: str | None = None
    api_key: str | None = None
    model: str | None = None
    temperature: float | None = None
    privacy_level: str | None = None
    locale: str | None = None


class SettingsTestRequest(BaseModel):
    base_url: str | None = None
    api_key: str | None = None
    model: str | None = None


class DbImportRequest(BaseModel):
    url: str
    query: str
    name: str | None = None


class PathImportRequest(BaseModel):
    path: str
    name: str | None = None
    sheet: str | None = None


class RunToolRequest(BaseModel):
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)


class ConsentApproveRequest(BaseModel):
    preview_sha256: str
    ttl_seconds: int = 300


class ConsentDenyRequest(BaseModel):
    reason: str = "user_denied"


class ConsentRevokeRequest(BaseModel):
    reason_code: str = "user_revoked"
