import { request } from './api'

/** Declarative dashboard/report specification. It never contains code or SQL. */
export type BiSpec = Record<string, any>

export interface BiMetric {
  id: string
  name: string
  unit: string
  formula: string
  missing?: string
  value?: string
  numeric?: number | null
  status?: string
  complete?: boolean
  reason?: string | null
  reason_text?: string | null
}

export interface BiComparisonMetric {
  status: string
  pct: number | null
  display: string
  reason: string | null
  reason_text: string | null
  absolute_delta: string | null
  base_value: string | null
  base_numeric?: number | null
  base_status?: string
  base_month?: string | null
  role?: string
  complete?: boolean
}

export interface BiComparison {
  role: string
  month: string | null
  status: string
  reason: string | null
  reason_text: string | null
  metrics: Record<string, BiComparisonMetric>
}

export interface BiTrendPoint {
  month: string
  value: number | null
  display: string
  status: string
  complete: boolean
  reason?: string | null
  reason_text?: string | null
}

export interface BiTrend {
  id: string
  type: string
  title: string
  metric: string
  metric_name: string
  unit: string
  window?: string
  start?: string
  end?: string
  points: BiTrendPoint[]
}

export interface BiContributionEntry {
  key: string
  label: string
  value: number
  display: string
  status: string
  complete: boolean
  reason?: string | null
  reason_text?: string | null
  share_pct?: number | null
  share_display?: string
}

export interface BiContributionDimension {
  dimension: string
  label: string
  entries: BiContributionEntry[]
  total_value: number
  total_display: string
  total_status: string
  total_complete: boolean
  share_status: string
  share_note?: string | null
}

export interface BiContribution {
  id: string
  type: string
  title: string
  metric: string
  metric_name: string
  unit: string
  month?: string
  dimensions: Record<string, BiContributionDimension>
  note?: string
}

export interface BiChangeRow {
  key: string
  region: string
  channel: string
  current_value: number
  current_display: string
  current_status: string
  current_complete: boolean
  previous_value: number | null
  previous_display: string
  previous_status: string
  previous_complete?: boolean
  delta_numeric: number | null
  delta_display: string
  mom_status: string
  mom_display: string
  mom_pct?: number | null
  mom_reason?: string | null
  mom_reason_text?: string | null
  filters: { month: string; regions: string[]; channels: string[] }
}

export interface BiChanges {
  id: string
  type: string
  title: string
  metric: string
  metric_name: string
  unit: string
  month?: string
  previous_month?: string | null
  total_candidates?: number
  note?: string
  rows: BiChangeRow[]
}

export interface BiSnapshot {
  snapshot_id: string
  generated_at: string
  frozen: boolean
  dataset_id: string
  data_version: string
  spec_schema_version?: string
  semantics_version?: string
  report_template_version?: string
  cache_key?: string
  authz_fingerprint?: string
  filters_hash?: string
  title: string
  report_title: string
  grain: string
  grain_label: string
  narrative_version?: string
  narrative_mode?: string
  currency: string
  scope: {
    month: string
    regions: string[]
    channels: string[]
    data_coverage: {
      start?: string
      end?: string
      months?: number | string[]
      observed_months?: number
      calendar_span_months?: number
      missing_months?: string[]
    }
    filter_description: Record<string, string>
  }
  metrics: Record<string, BiMetric>
  kpis: string[]
  comparisons: { mom: BiComparison; yoy: BiComparison }
  cards: { current?: Record<string, any>; previous?: Record<string, any>; prior_year?: Record<string, any> }
  trends: Record<string, BiTrend>
  contributions: Record<string, BiContribution>
  changes: Record<string, BiChanges>
  chart_defs: { id: string; type: string; metric: string; title?: string }[]
  layout: string[]
  scope_valid_line_count?: number
  scope_cancelled_line_count?: number
  insights: string[]
  limitations: string[]
  trace: Record<string, any>[]
  field_map?: Record<string, string | null>
  cache?: { hit: boolean; cache_key: string }
}

export interface BiConfirmation {
  title?: string
  name?: string
  grain?: { id?: string; label?: string; warning?: string } | string
  period?: {
    coverage_start?: string
    coverage_end?: string
    observed_months?: number
    calendar_span_months?: number
    missing_months?: string[]
    coverage_note?: string
    selected_month?: string
    comparison?: string
    [key: string]: unknown
  }
  filters?: Record<string, unknown>
  currency?: string
  missing?: string[] | string
  metrics?: BiMetric[]
  field_map?: { role: string; label: string; column?: string | null }[]
  [key: string]: unknown
}

export interface BiDraftResponse {
  draft_spec: BiSpec
  confirmation: BiConfirmation
  stage?: string
  llm_calls?: number
  skill_loaded?: boolean
}

export interface BiSchemaRole {
  label: string
  required: boolean
  mapped?: string | null
  candidates?: string[]
}

export interface BiSchema {
  dataset_id: string
  dataset_name: string
  data_version: string
  columns: { name: string; dtype?: string }[]
  roles: Record<string, BiSchemaRole>
  months: string[]
  domains: { months: string[]; regions: string[]; channels: string[] }
  currency: string
  ready: boolean
  issues?: unknown[]
  semantics_version: string
  metrics?: BiMetric[]
}

export interface BiListItem {
  dashboard_id: string
  name: string
  dataset_id: string
  data_version: string
  spec_version: number
  updated_at: string
  report_title: string
  last_snapshot_id?: string | null
  grain?: string
  period?: string
}

export interface BiOpenResponse {
  dashboard: BiSpec & { dashboard_id: string; last_snapshot_id?: string }
  current_data_version: string | null
  update_available: boolean
  validation: { ok: boolean; code?: string; message?: string; fields?: any[]; candidates?: Record<string, string[]>; columns?: string[] }
  snapshot: BiSnapshot | null
  snapshot_state: { valid: boolean; reason: string | null }
  llm_calls: number
}

export interface BiCreateResponse {
  dashboard: BiSpec & { dashboard_id: string }
  snapshot: BiSnapshot
  llm_calls: number
}

/** Local preview/filter recompute envelope returned by POST /dashboards/{id}/preview. */
export interface BiPreviewResponse {
  spec: BiSpec
  snapshot: BiSnapshot
  llm_calls: number
}

export interface BiReportPolicy {
  recipient: string
  channel: string
  includes_raw_rows: boolean
  includes_hidden_fields: boolean
  includes_secrets: boolean
  includes_chat_history: boolean
  includes: string[]
}

export interface BiReport {
  preview: boolean
  export_id?: string
  recipient: string
  filename: string
  html: string
  scope_summary: Record<string, unknown>
  policy: BiReportPolicy
  risk_notice: string
  snapshot_id: string
  llm_calls: number
  stage: string
}

export interface BiMeta {
  semantics_version: string
  spec_schema_version: string
  narrative_version: string
  report_template_version: string
  cache_key_version: string
  metrics_registry_sha256?: string
  metrics: BiMetric[]
  stats?: Record<string, unknown>
  policies?: Record<string, unknown>
  skills?: unknown
  channels?: unknown
  [key: string]: unknown
}

const post = <T>(path: string, body: unknown): Promise<T> =>
  request<T>(path, { method: 'POST', body: JSON.stringify(body) })

/**
 * BI endpoints live entirely on the loopback engine. None of these calls touch
 * the chat/model provider path; local filtering/reordering/export never calls
 * an LLM.
 */
export const biApi = {
  meta: () => request<BiMeta>('/api/bi/meta'),
  schema: (datasetId: string) => request<BiSchema>(`/api/bi/schema/${encodeURIComponent(datasetId)}`),
  draft: (datasetId: string, title?: string) =>
    post<BiDraftResponse>('/api/bi/draft', { dataset_id: datasetId, ...(title ? { title } : {}) }),
  nlPlan: (datasetId: string, message: string) =>
    post<Record<string, any>>(`/api/bi/datasets/${encodeURIComponent(datasetId)}/nl-plan`, { message }),
  list: (datasetId: string) =>
    request<{ dashboards: BiListItem[] }>(`/api/bi/dashboards?dataset_id=${encodeURIComponent(datasetId)}`),
  create: (spec: BiSpec) => post<BiCreateResponse>('/api/bi/dashboards', { spec }),
  open: (dashboardId: string) => request<BiOpenResponse>(`/api/bi/dashboards/${encodeURIComponent(dashboardId)}`),
  preview: (dashboardId: string, spec: BiSpec, stage = 'filter') =>
    post<BiPreviewResponse>(`/api/bi/dashboards/${encodeURIComponent(dashboardId)}/preview`, { spec, stage }),
  save: (dashboardId: string, spec: BiSpec, stage = 'save') =>
    request<{ dashboard: BiSpec & { dashboard_id: string }; snapshot: BiSnapshot; llm_calls: number }>(
      `/api/bi/dashboards/${encodeURIComponent(dashboardId)}`,
      { method: 'PUT', body: JSON.stringify({ spec, stage }) }
    ),
  refresh: (dashboardId: string, spec: BiSpec) =>
    post<{ dashboard: BiSpec & { dashboard_id: string }; snapshot: BiSnapshot; llm_calls: number }>(
      `/api/bi/dashboards/${encodeURIComponent(dashboardId)}/refresh`,
      { spec, stage: 'refresh' }
    ),
  remove: (dashboardId: string) =>
    request<{ ok: boolean }>(`/api/bi/dashboards/${encodeURIComponent(dashboardId)}`, { method: 'DELETE' }),
  reportPreview: (snapshotId: string) => post<BiReport>('/api/bi/reports/preview', { snapshot_id: snapshotId }),
  reportExport: (snapshotId: string) =>
    post<BiReport>('/api/bi/reports/export', { snapshot_id: snapshotId, confirmed: true, recipient: 'local_file' })
}

// Implementation lives in a pure module so renderer tests can exercise the
// exact whitelist used by the production UI without a DOM or network.
export { declarativeSpec } from './biModel'

export function errorText(error: unknown): string {
  if (error instanceof Error) return error.message
  return typeof error === 'string' ? error : '本地引擎暂时无法完成此操作'
}

export function formatTime(iso?: string): string {
  if (!iso) return '—'
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return iso
  return date.toLocaleString('zh-CN', { hour12: false })
}
