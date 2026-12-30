export type DType = 'numeric' | 'categorical' | 'datetime' | 'text' | 'boolean' | 'unknown'
export type Role = 'feature' | 'target' | 'time' | 'id' | 'ignore'

export interface Dataset {
  id: string
  name: string
  rows: number
  cols: number
  size_mb: number
  created_at: string
  has_profile: boolean
  source_path?: string
  parent_id?: string
}

export interface ColumnProfile {
  name: string
  dtype: DType
  role: Role
  missing: number
  unique: number
  n: number
  mean?: number
  std?: number
  min?: number
  q1?: number
  median?: number
  q3?: number
  max?: number
  skew?: number
  kurtosis?: number
  top_values: { value: string; count: number; pct: number }[]
  date_min?: string
  date_max?: string
  is_pii: boolean
  sensitive: boolean
  flags: string[]
}

export interface Issue {
  code: string
  column?: string
  value?: number
  severity: 'info' | 'warn' | 'error'
}

export interface Profile {
  dataset_id: string
  name: string
  rows: number
  cols: number
  memory_mb: number
  duplicate_rows: number
  columns: ColumnProfile[]
  correlations: { a: string; b: string; value: number; n: number }[]
  associations: { a: string; b: string; value: number; n: number }[]
  time_column?: string
  target_candidates: string[]
  quality_score: number
  issues: Issue[]
  created_at: string
}

export interface I18nText {
  zh?: string
  en?: string
}

export interface Proposal {
  id: string
  category: string
  title: I18nText
  rationale: I18nText
  steps: string[]
  charts: string[]
  priority: number
  seconds: number
  columns: string[]
}

export interface Artifact {
  id: string
  dataset_id: string
  kind: 'chart' | 'table' | 'model' | 'text'
  title: I18nText
  caption: I18nText
  plotly?: { data: any[]; layout: any }
  table?: { columns: string[]; rows: any[][]; total_rows: number; truncated: boolean }
  stats: Record<string, any>
  created_at: string
}

export interface Health {
  status: string
  version?: string
  build_id?: string
  built_at?: string
  packaged?: boolean
  model_configured: boolean
  model: string
  privacy_level: string
  storage: string
}

export interface MemoryItem {
  id: string
  text?: string
  summary?: string
  status?: string
  kind?: string
  label?: string
  key?: string
  value?: unknown
  stale?: boolean
  stale_reason?: string
  dataset_version?: string
  tool?: string
  inherited?: boolean
  [key: string]: unknown
}

export interface MemoryDoc {
  dataset_id: string
  current_version?: string
  goals: MemoryItem[]
  tasks: MemoryItem[]
  results: MemoryItem[]
  decisions: MemoryItem[]
}

export interface Settings {
  base_url: string
  model: string
  temperature: number
  has_api_key: boolean
  privacy_level: string
  locale: string
  storage_dir: string
}

/** Global disclosure levels. L3/L4 exist only as per-request consent, never as a global setting. */
export type PrivacyLevel = 'L0' | 'L1' | 'L2'

/**
 * A pending outbound-disclosure request. `preview` is the formatted JSON that
 * would actually leave the local engine: keep it only in React memory and
 * never persist it to localStorage, conversation history or logs.
 */
export interface ConsentRequest {
  id: string
  dataset_id: string
  dataset_name: string
  version: string | number
  level: string
  fields: string[]
  amount: number | string | null
  row_start: number | null
  row_count: number | null
  purpose: string
  benefit: string
  external_api: boolean
  recipient: string
  impact_if_denied: string
  alternatives: string | string[] | null
  scope: string
  created_at: string
  expires_at: string
  preview: string
  preview_sha256: string
}

export interface ConsentGrant {
  id: string
  /** Some early backend revisions used `grant_id`; normalized to `id` in the renderer. */
  grant_id?: string
  dataset_id: string
  fields: string[]
  level: string
  row_start: number | null
  row_count: number | null
  purpose: string
  recipient: string
  scope: string
  created_at: string
  expires_at: string
  revoked_at?: string | null
  grant_type: string
}

export interface ConsentDecision {
  request_id: string
  approved: boolean
  reason: string
}

/** Backend-defined aggregate counters; only primitive values are rendered. */
export type ConsentMetrics = Record<string, unknown>

export interface ToolState {
  id: string
  name: string
  title: string
  status: 'running' | 'done' | 'error'
  summary?: string
  tokens?: number
}

export interface ChoiceOption {
  letter: string
  title: string
  description: string
  prompt: string
}

export interface Choices {
  question: string
  options: ChoiceOption[]
}

/** Structured, neutral clarification emitted before any data tool runs. */
export interface ClarificationOption {
  id: string
  label: string
  description: string
}

export interface ClarificationRequest {
  id: string
  question: string
  why: string
  options: ClarificationOption[]
  allow_custom: boolean
  allow_skip: boolean
  allow_reject: boolean
  neutral: boolean
  profile_version: number
}

export interface ClarificationAnswer {
  action: 'option' | 'custom' | 'skip' | 'reject'
  option_id?: string
  text?: string
  question_id?: string
}

export interface SemanticField {
  name: string
  dtype: string
  meaning: string
  role: Role
  status: 'confirmed' | 'inferred' | 'unknown'
  origin: string
  evidence: { kind: string; ref: string; note?: string }[]
}

export interface SemanticProfile {
  version: number
  schema_hash: string
  schema_version: string
  fields: SemanticField[]
}

export interface SemanticRevisionOperation {
  action: 'confirm' | 'edit' | 'deny' | 'set_unknown'
  name: string
  meaning?: string
  role?: Role
}

export interface Message {
  id: string
  role: 'user' | 'assistant'
  content: string
  /** Reply may contain an approved L3/L4 preview: memory-only until withdrawn. */
  disclosureDerived?: boolean
  kind?: 'insights' | 'local'
  tools?: ToolState[]
  artifactIds?: string[]
  choices?: Choices
  clarification?: ClarificationRequest
  pending?: boolean
  error?: boolean
}

export interface Usage {
  calls: number
  chars: number
  estimated_tokens: number
  input_tokens?: number
  output_tokens?: number
  total_tokens?: number
  actual?: boolean
  llm_calls?: number
}

export interface CleanChange {
  kind: string
  count: number
  columns?: string[]
  per_column?: Record<string, number>
  rates?: Record<string, number>
  method?: string
  removed_rows?: number
}

export interface CleanReportIssue {
  code: string
  column?: string | null
  value?: number | null
  severity: 'info' | 'warn' | 'error'
}

export interface CleanReport {
  operation?:
    | 'clean'
    | 'drop_columns'
    | 'filter'
    | 'select_columns'
    | 'rename_columns'
    | 'sort_rows'
    | 'compute_column'
    | 'cast_types'
    | 'bin_column'
    | 'join'
    | 'pivot'
    | 'aggregate'
    | string
  quality_before: number
  quality_after: number
  quality_gain: number
  rows_before: number
  rows_after: number
  columns_before: number
  columns_after: number
  duplicates_before: number
  duplicates_after: number
  missing_pct_before: number
  missing_pct_after: number
  changes: CleanChange[]
  notes?: string[]
  high_cardinality_columns?: string[]
  superseded_copies_removed?: number
  superseded_files_removed?: number
  cleanup_warnings?: number
  remaining_issues?: CleanReportIssue[]
  copy_file_path?: string | null
}

export interface AuditEntry {
  ts: string
  run_id: string
  kind: string
  tool?: string
  keys: string[]
  chars: number
  tokens: number
  privacy_level: string
}

export type StreamEvent = { type: string } & Record<string, any>
