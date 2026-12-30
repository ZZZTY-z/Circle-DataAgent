import type { Dataset, Message } from '../types'

const CONVERSATION_PREFIX = 'dataagent:conversation:v1:'
const THREAD_PREFIX = 'dataagent:thread:v1:'
export const DISCLOSURE_WITHDRAWN =
  '[授权已撤销或过期，此前披露内容已从对话上下文中移除。 / Disclosure withdrawn; elevated content removed.]'

function storage(): Storage | null {
  try {
    return typeof window === 'undefined' ? null : window.localStorage
  } catch {
    return null
  }
}

function threadLinkKey(datasetId: string): string {
  return `${THREAD_PREFIX}${datasetId}`
}

export function linkConversation(datasetId: string, conversationId: string): void {
  try {
    storage()?.setItem(threadLinkKey(datasetId), conversationId)
  } catch {
    // Conversation persistence is best-effort; it must never block analysis.
  }
}

export function resolveConversationId(datasetId: string, datasets: Dataset[]): string {
  const localStorage = storage()
  try {
    const existing = localStorage?.getItem(threadLinkKey(datasetId))
    if (existing) return existing
  } catch {
    // Fall back to the dataset's parent chain if storage is unavailable.
  }

  const byId = new Map(datasets.map((dataset) => [dataset.id, dataset]))
  let current = byId.get(datasetId)
  let conversationId = current?.id || datasetId
  const visited = new Set<string>([datasetId])

  while (current?.parent_id && !visited.has(current.parent_id)) {
    const parentId = current.parent_id
    visited.add(parentId)
    try {
      const parentThread = localStorage?.getItem(threadLinkKey(parentId))
      if (parentThread) {
        conversationId = parentThread
        break
      }
    } catch {
      // Continue through dataset metadata when local storage is unavailable.
    }

    const parent = byId.get(parentId)
    if (!parent) {
      conversationId = parentId
      break
    }
    current = parent
    conversationId = parent.id
  }

  linkConversation(datasetId, conversationId)
  return conversationId
}

export function readConversation(conversationId: string): Message[] | null {
  try {
    const raw = storage()?.getItem(`${CONVERSATION_PREFIX}${conversationId}`)
    if (!raw) return null
    const parsed: unknown = JSON.parse(raw)
    if (!Array.isArray(parsed)) return null

    const messages = parsed.filter(
      (message): message is Message =>
        Boolean(message) &&
        typeof message === 'object' &&
        typeof message.id === 'string' &&
        (message.role === 'user' || message.role === 'assistant') &&
        typeof message.content === 'string'
    )
    if (messages.length === 0) return null

    return messages.map((message) => ({
      ...message,
      pending: false,
      tools: message.tools?.map((tool) =>
        tool.status === 'running'
          ? {
              ...tool,
              status: 'error',
              summary: tool.summary || '本次运行中断，可重新执行。'
            }
          : tool
      )
    }))
  } catch {
    return null
  }
}

export function writeConversation(conversationId: string, messages: Message[]): void {
  try {
    // Replies derived from per-request L3/L4 disclosure stay in React memory
    // only. They must never be copied into localStorage or a saved thread.
    const persistable = messages.filter((message) => !message.disclosureDerived)
    if (persistable.length === 0) {
      storage()?.removeItem(`${CONVERSATION_PREFIX}${conversationId}`)
      return
    }
    storage()?.setItem(`${CONVERSATION_PREFIX}${conversationId}`, JSON.stringify(persistable))
  } catch {
    // Quota or browser storage errors should not interrupt the live conversation.
  }
}

export function removeConversation(conversationId: string): void {
  try {
    storage()?.removeItem(`${CONVERSATION_PREFIX}${conversationId}`)
  } catch {
    // Best-effort cleanup only.
  }
}

export function unlinkConversation(datasetId: string): void {
  try {
    storage()?.removeItem(threadLinkKey(datasetId))
  } catch {
    // Best-effort cleanup only.
  }
}
