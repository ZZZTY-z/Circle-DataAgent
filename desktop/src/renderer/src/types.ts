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
  model_configured: boolean
  model: string
  privacy_level: string
  storage: string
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

export interface Message {
  id: string
  role: 'user' | 'assistant'
  content: string
  kind?: 'insights' | 'local'
  tools?: ToolState[]
  artifactIds?: string[]
  choices?: Choices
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
  operation?: 'clean' | 'drop_columns'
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
