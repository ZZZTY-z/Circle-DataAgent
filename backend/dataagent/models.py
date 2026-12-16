from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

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


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    dataset_id: str
    message: str
    history: list[ChatTurn] = Field(default_factory=list)
    locale: str = "zh"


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
