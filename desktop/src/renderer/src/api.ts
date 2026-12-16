import type {
  Artifact,
  AuditEntry,
  Dataset,
  Health,
  Profile,
  Proposal,
  Settings,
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

async function request<T>(path: string, init?: RequestInit): Promise<T> {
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
    try {
      const payload = await response.json()
      message = payload.detail || message
    } catch {
      // ignore
    }
    throw new Error(message)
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
  audit: (limit = 60) => request<{ entries: AuditEntry[] }>(`/api/audit?limit=${limit}`)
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
