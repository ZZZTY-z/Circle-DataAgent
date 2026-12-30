import type {
  Artifact,
  AuditEntry,
  ClarificationAnswer,
  ConsentDecision,
  ConsentGrant,
  ConsentMetrics,
  ConsentRequest,
  Dataset,
  Health,
  MemoryDoc,
  MemoryItem,
  Profile,
  Proposal,
  Settings,
  SemanticProfile,
  SemanticRevisionOperation,
  StreamEvent,
  Usage
} from './types'

let backend = { baseUrl: 'http://127.0.0.1:8787', token: '' }
let backendStartupError: string | null = null
let ready: Promise<void> | null = null

export function initBackend(): Promise<void> {
  if (!ready) {
    ready = (async () => {
      try {
        const info = await window.desktop?.backend()
        if (info?.startupError) {
          backendStartupError = info.startupError
          return
        }
        if (info?.baseUrl) backend = info
      } catch {
        // browser dev fallback
      }
    })()
  }
  return ready
}

export async function restartBackend(): Promise<void> {
  backendStartupError = null
  if (window.desktop?.restartBackend) {
    ready = null
    const info = await window.desktop.restartBackend()
    if (info.startupError) {
      backendStartupError = info.startupError
      ready = Promise.resolve()
      throw new Error(info.startupError)
    }
    backend = info
    ready = Promise.resolve()
    return
  }
  ready = null
  await initBackend()
}

function assertBackendReady(): void {
  if (backendStartupError) throw new Error(backendStartupError)
}

export function baseUrl(): string {
  return backend.baseUrl
}

function headers(extra: Record<string, string> = {}): Record<string, string> {
  const out = { ...extra }
  if (backend.token) out['X-DataAgent-Token'] = backend.token
  return out
}

/**
 * Structured error returned by the local engine. BI validation failures carry
 * machine-readable codes (for example `needs_remap`) that the workspace must
 * handle without guessing from a localized message.
 */
export class ApiError extends Error {
  status: number
  code?: string
  detail?: Record<string, unknown>

  constructor(message: string, status: number, code?: string, detail?: Record<string, unknown>) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
    this.detail = detail
  }
}

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  await initBackend()
  assertBackendReady()
  const isForm = typeof FormData !== 'undefined' && init?.body instanceof FormData
  const response = await fetch(`${backend.baseUrl}${path}`, {
    ...init,
    headers: headers({
      ...(init?.body && !isForm ? { 'Content-Type': 'application/json' } : {}),
      ...((init?.headers as Record<string, string>) || {})
    })
  })
  if (!response.ok) {
    let message = response.statusText
    let code: string | undefined
    let detail: Record<string, unknown> | undefined
    try {
      const payload = await response.json()
      const value = payload?.detail
      if (value && typeof value === 'object') {
        detail = value as Record<string, unknown>
        code = typeof detail.code === 'string' ? detail.code : undefined
        message = typeof detail.message === 'string' ? detail.message : code || message
      } else if (typeof value === 'string' && value) {
        message = value
      }
    } catch {
      // ignore
    }
    throw new ApiError(message, response.status, code, detail)
  }
  return (await response.json()) as T
}

export const api = {
  health: () => request<Health>('/api/health'),
  settings: () => request<Settings>('/api/settings'),
  updateSettings: (payload: Record<string, unknown>) =>
    request<Settings>('/api/settings', { method: 'PUT', body: JSON.stringify(payload) }),
  testSettings: (payload: Record<string, unknown>) =>
    request<{ ok: boolean; reply?: string; error?: string; model?: string }>(
      '/api/settings/test',
      { method: 'POST', body: JSON.stringify(payload) }
    ),
  datasets: () => request<{ datasets: Dataset[] }>('/api/datasets'),
  preview: (id: string, signal: AbortSignal) =>
    request<{ columns: string[]; rows: unknown[][]; total: number }>(
      '/api/datasets/' + id + '/preview?limit=100', { signal }
    ),
  sheets: (source: File | string) => {
    if (typeof source === 'string') {
      return request<{ sheets: string[] }>('/api/workbooks/from-path', {
        method: 'POST', body: JSON.stringify({ path: source })
      })
    }
    const form = new FormData()
    form.append('file', source)
    return request<{ sheets: string[] }>('/api/workbooks/upload', { method: 'POST', body: form })
  },
  upload: (file: File, sheet?: string) => {
    const form = new FormData()
    form.append('file', file)
    return request<{ dataset: Dataset; profile: Profile }>('/api/datasets' + (sheet ? '?' + new URLSearchParams({ sheet }) : ''), {
      method: 'POST',
      body: form
    })
  },
  demo: () => request<{ dataset: Dataset; profile: Profile }>('/api/datasets/demo', { method: 'POST' }),
  importDb: (payload: { url: string; query: string; name?: string }) =>
    request<{ dataset: Dataset; profile: Profile }>('/api/datasets/from-db', {
      method: 'POST',
      body: JSON.stringify(payload)
    }),
  importPath: (path: string, sheet?: string) =>
    request<{ dataset: Dataset; profile: Profile }>('/api/datasets/from-path', {
      method: 'POST',
      body: JSON.stringify({ path, sheet })
    }),
  runTool: (datasetId: string, tool: string, args: Record<string, unknown>) =>
    request<{
      ok: boolean
      summary: string
      artifacts: Artifact[]
      ui: Record<string, unknown>
      wire: Record<string, unknown>
    }>(`/api/datasets/${datasetId}/run-tool`, {
      method: 'POST',
      body: JSON.stringify({ tool, args })
    }),
  profile: (id: string) =>
    request<{ profile: Profile; digest: unknown; insights: { zh: string[]; en: string[] } }>(
      `/api/datasets/${id}/profile`
    ),
  suggestions: (id: string, locale: string) =>
    request<{ proposals: Proposal[]; insights: { zh: string[]; en: string[] } }>(
      `/api/datasets/${id}/suggestions?locale=${locale}`
    ),
  artifacts: (id: string) => request<{ artifacts: Artifact[] }>(`/api/datasets/${id}/artifacts`),
  saveArtifact: (id: string) =>
    request<{ ok: boolean; artifact: Artifact }>(`/api/artifacts/${id}/save`, { method: 'POST' }),
  deleteDataset: (id: string) => request<{ ok: boolean }>(`/api/datasets/${id}`, { method: 'DELETE' }),
  tools: () => request<{ count: number; categories: Record<string, number> }>('/api/tools'),
  audit: (limit = 60) => request<{ entries: AuditEntry[] }>(`/api/audit?limit=${limit}`),
  consentRequests: () => request<{ requests: ConsentRequest[] }>('/api/consent/requests'),
  approveConsent: (id: string, preview_sha256: string) =>
    request<ConsentDecision>(`/api/consent/requests/${encodeURIComponent(id)}/approve`, {
      method: 'POST',
      body: JSON.stringify({ preview_sha256 })
    }),
  denyConsent: (id: string, reason: string) =>
    request<ConsentDecision>(`/api/consent/requests/${encodeURIComponent(id)}/deny`, {
      method: 'POST',
      body: JSON.stringify({ reason })
    }),
  // Include revoked/expired grants so the authorization history remains visible.
  consentGrants: () => request<{ grants: ConsentGrant[] }>('/api/consent/grants?include_inactive=true'),
  revokeConsentGrant: (id: string) =>
    request<{ ok: true }>(`/api/consent/grants/${encodeURIComponent(id)}/revoke`, {
      method: 'POST'
    }),
  consentMetrics: () => request<{ metrics: ConsentMetrics }>('/api/consent/metrics')
  ,
  memory: (datasetId: string) =>
    request<{ memory: MemoryDoc }>(`/api/datasets/${encodeURIComponent(datasetId)}/memory`),
  addMemoryGoal: (datasetId: string, text: string) =>
    request<{ ok: boolean; item: MemoryItem }>(
      `/api/datasets/${encodeURIComponent(datasetId)}/memory/goals`,
      { method: 'POST', body: JSON.stringify({ text }) }
    ),
  addMemoryDecision: (datasetId: string, payload: { key: string; value: boolean; text: string }) =>
    request<{ ok: boolean; item: MemoryItem }>(
      `/api/datasets/${encodeURIComponent(datasetId)}/memory/decisions`,
      { method: 'POST', body: JSON.stringify(payload) }
    ),
  updateMemoryItem: (
    datasetId: string,
    kind: 'goals' | 'decisions' | 'tasks' | 'results',
    itemId: string,
    changes: Record<string, unknown>
  ) =>
    request<{ ok: boolean; item: MemoryItem }>(
      `/api/datasets/${encodeURIComponent(datasetId)}/memory/items/${kind}/${encodeURIComponent(itemId)}`,
      { method: 'PATCH', body: JSON.stringify(changes) }
    ),
  deleteMemoryItem: (
    datasetId: string,
    kind: 'goals' | 'decisions' | 'tasks' | 'results',
    itemId: string
  ) =>
    request<{ ok: boolean }>(
      `/api/datasets/${encodeURIComponent(datasetId)}/memory/items/${kind}/${encodeURIComponent(itemId)}`,
      { method: 'DELETE' }
    ),
  clearMemory: (datasetId: string) =>
    request<{ ok: boolean }>(`/api/datasets/${encodeURIComponent(datasetId)}/memory`, {
      method: 'DELETE'
    }),
  semanticProfile: (datasetId: string) =>
    request<SemanticProfile>(`/api/datasets/${encodeURIComponent(datasetId)}/semantic-profile`),
  reviseSemanticProfile: (
    datasetId: string,
    payload: { expected_version: number; operations: SemanticRevisionOperation[]; reason?: string }
  ) =>
    request<SemanticProfile>(`/api/datasets/${encodeURIComponent(datasetId)}/semantic-profile`, {
      method: 'PATCH',
      body: JSON.stringify(payload)
    }),
  r12Skills: () =>
    request<{ skills: Record<string, unknown>[]; grants_authority: boolean }>('/api/r12/skills'),
  r12RunSection: (runId: string, section: 'summary' | 'ledger' | 'plan' | 'quality') =>
    request<Record<string, unknown>>(
      `/api/r12/runs/${encodeURIComponent(runId)}/${encodeURIComponent(section)}`
    )
}

export async function downloadNotebook(datasetId: string): Promise<Blob> {
  await initBackend()
  assertBackendReady()
  const response = await fetch(`${backend.baseUrl}/api/datasets/${datasetId}/notebook`, {
    headers: headers()
  })
  if (!response.ok) throw new Error(`notebook export failed: ${response.status}`)
  return response.blob()
}

function parseChunk(chunk: string, onEvent: (event: StreamEvent) => void): void {
  let type = 'message'
  let data = ''
  for (const line of chunk.split('\n')) {
    const clean = line.replace(/\r$/, '')
    if (clean.startsWith('event:')) type = clean.slice(6).trim()
    else if (clean.startsWith('data:')) data += clean.slice(5).trim()
  }
  if (!data) return
  try {
    const payload = JSON.parse(data) as StreamEvent
    onEvent({ ...payload, type: payload.type || type })
  } catch {
    // ignore malformed frames
  }
}

export async function streamChat(
  body: {
    dataset_id: string
    message: string
    history: { role: 'user' | 'assistant'; content: string }[]
    locale: string
    conversation_id?: string
    clarification?: ClarificationAnswer
  },
  onEvent: (event: StreamEvent) => void,
  signal: AbortSignal
): Promise<void> {
  await initBackend()
  assertBackendReady()
  const response = await fetch(`${backend.baseUrl}/api/chat`, {
    method: 'POST',
    headers: headers({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(body),
    signal
  })
  if (!response.ok || !response.body) {
    throw new Error(`stream failed: ${response.status}`)
  }
  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  while (true) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    let index = buffer.indexOf('\n\n')
    while (index >= 0) {
      const chunk = buffer.slice(0, index)
      buffer = buffer.slice(index + 2)
      parseChunk(chunk, onEvent)
      index = buffer.indexOf('\n\n')
    }
  }
  if (buffer.trim()) parseChunk(buffer, onEvent)
}

export type { Usage }
