/**
 * Honest, non-billing usage display for the BI workspace.
 *
 * Provider-reported token counts are shown only when the API explicitly marks
 * them as actual. Character and tiktoken numbers are always prefixed with
 * "~" and described as local estimates/proxies, never as provider billing.
 */

export interface BiCharProxy {
  input?: number
  output?: number
  total?: number
  estimated?: boolean
  is_provider_usage?: boolean
}

export interface BiTiktokenProxy {
  available?: boolean
  input?: number | null
  output?: number | null
  total?: number | null
  estimated?: boolean
  is_provider_usage?: boolean
}

export interface BiUsageRecord {
  llm_calls?: number
  provider_attempts?: number
  actual?: boolean
  input_tokens?: number | null
  output_tokens?: number | null
  total_tokens?: number | null
  usage_complete?: boolean
  usage_reported_calls?: number
  char_proxy?: BiCharProxy
  tiktoken_proxy?: BiTiktokenProxy
  usage?: BiUsageRecord
  [key: string]: unknown
}

export interface BiUsageSummary {
  llm_calls: number
  provider_attempts: number
  reported_calls: number
  unknown_usage_calls: number
  actual_input_tokens: number | null
  actual_output_tokens: number | null
  actual_total_tokens: number | null
  usage_complete: boolean
  char_input: number
  char_output: number
  char_total: number
  tiktoken_available: boolean
  tiktoken_input: number | null
  tiktoken_output: number | null
  tiktoken_total: number | null
}

const nonNegative = (value: unknown): number => {
  const number = Number(value)
  return Number.isFinite(number) && number > 0 ? Math.floor(number) : 0
}

const optionalTokens = (value: unknown): number | null => {
  if (value === null || value === undefined || value === '') return null
  const number = Number(value)
  return Number.isFinite(number) && number >= 0 ? Math.floor(number) : null
}

export function emptyBiUsageSummary(): BiUsageSummary {
  return {
    llm_calls: 0,
    provider_attempts: 0,
    reported_calls: 0,
    unknown_usage_calls: 0,
    actual_input_tokens: null,
    actual_output_tokens: null,
    actual_total_tokens: null,
    usage_complete: false,
    char_input: 0,
    char_output: 0,
    char_total: 0,
    tiktoken_available: false,
    tiktoken_input: null,
    tiktoken_output: null,
    tiktoken_total: null
  }
}

function pickUsage(payload: unknown): BiUsageRecord {
  if (!payload || typeof payload !== 'object') return {}
  const outer = payload as BiUsageRecord
  const nested = outer.usage
  // The API flattens the same usage object at the top level and nests it as
  // `usage`; prefer the nested object so a response is counted exactly once.
  return nested && typeof nested === 'object' ? nested : outer
}

/** Summarize one API response (or an error envelope carrying `usage`). */
export function summarizeBiUsage(payload: unknown): BiUsageSummary {
  const record = pickUsage(payload)
  const outer = payload && typeof payload === 'object' ? (payload as BiUsageRecord) : {}
  const llmCalls = nonNegative(record.llm_calls ?? outer.llm_calls)
  const attempts = Math.max(llmCalls, nonNegative(record.provider_attempts ?? outer.provider_attempts))
  const actual = record.actual === true
  const reportedCalls = actual ? Math.min(llmCalls, nonNegative(record.usage_reported_calls ?? llmCalls)) : 0
  const unknownCalls = Math.max(0, llmCalls - reportedCalls)
  const char = record.char_proxy && typeof record.char_proxy === 'object' ? record.char_proxy : {}
  const charInput = nonNegative(char.input)
  const charOutput = nonNegative(char.output)
  const charTotal = Math.max(nonNegative(char.total), charInput + charOutput)
  const tiktoken = record.tiktoken_proxy && typeof record.tiktoken_proxy === 'object' ? record.tiktoken_proxy : {}
  const tiktokenInput = optionalTokens(tiktoken.input)
  const tiktokenOutput = optionalTokens(tiktoken.output)
  const tiktokenTotal = optionalTokens(tiktoken.total)
  const tiktokenAvailable = Boolean(tiktoken.available) && tiktokenInput !== null && tiktokenOutput !== null && tiktokenTotal !== null

  return {
    llm_calls: llmCalls,
    provider_attempts: attempts,
    reported_calls: reportedCalls,
    unknown_usage_calls: unknownCalls,
    actual_input_tokens: actual && reportedCalls > 0 ? optionalTokens(record.input_tokens) : null,
    actual_output_tokens: actual && reportedCalls > 0 ? optionalTokens(record.output_tokens) : null,
    actual_total_tokens: actual && reportedCalls > 0 ? optionalTokens(record.total_tokens) : null,
    usage_complete: Boolean(actual && record.usage_complete),
    char_input: charInput,
    char_output: charOutput,
    char_total: charTotal,
    tiktoken_available: tiktokenAvailable,
    tiktoken_input: tiktokenAvailable ? tiktokenInput : null,
    tiktoken_output: tiktokenAvailable ? tiktokenOutput : null,
    tiktoken_total: tiktokenAvailable ? tiktokenTotal : null
  }
}

/** Monotonic accumulation across explicit BI-planning API calls in a session. */
export function mergeBiUsage(previous: BiUsageSummary, next: BiUsageSummary): BiUsageSummary {
  // Local-only responses with no planning activity contribute nothing; they
  // must not erase a real receipt's completeness or available proxy basis.
  if (!next.llm_calls && !next.provider_attempts) return previous
  if (!previous.llm_calls && !previous.provider_attempts) return next
  const mergeReported = (a: number | null, aReported: number, b: number | null, bReported: number): number | null => {
    // A local/unknown response contributes no provider receipt and must not
    // erase a real receipt from another response. Once both sides claim
    // reported usage, any missing component keeps the sum honestly partial.
    if (!bReported) return a
    if (!aReported) return b
    if (a === null || b === null) return null
    return a + b
  }
  const bothTiktoken = previous.tiktoken_available && next.tiktoken_available
  return {
    llm_calls: previous.llm_calls + next.llm_calls,
    provider_attempts: previous.provider_attempts + next.provider_attempts,
    reported_calls: previous.reported_calls + next.reported_calls,
    unknown_usage_calls: previous.unknown_usage_calls + next.unknown_usage_calls,
    actual_input_tokens: mergeReported(previous.actual_input_tokens, previous.reported_calls, next.actual_input_tokens, next.reported_calls),
    actual_output_tokens: mergeReported(previous.actual_output_tokens, previous.reported_calls, next.actual_output_tokens, next.reported_calls),
    actual_total_tokens: mergeReported(previous.actual_total_tokens, previous.reported_calls, next.actual_total_tokens, next.reported_calls),
    usage_complete: previous.usage_complete && next.usage_complete,
    char_input: previous.char_input + next.char_input,
    char_output: previous.char_output + next.char_output,
    char_total: previous.char_total + next.char_total,
    tiktoken_available: bothTiktoken,
    tiktoken_input: bothTiktoken ? (previous.tiktoken_input ?? 0) + (next.tiktoken_input ?? 0) : null,
    tiktoken_output: bothTiktoken ? (previous.tiktoken_output ?? 0) + (next.tiktoken_output ?? 0) : null,
    tiktoken_total: bothTiktoken ? (previous.tiktoken_total ?? 0) + (next.tiktoken_total ?? 0) : null
  }
}

/**
 * User-facing badge text. Real provider receipts say "提供方报告"; missing or
 * partial receipts say "未提供"; every local proxy carries an explicit "~" and
 * is named an estimate (never a bill).
 */
export function usageBadgeText(summary: BiUsageSummary): string {
  if (!summary.llm_calls && !summary.provider_attempts) {
    return '本地计算 · 模型调用 0 次'
  }
  const parts = [`本地计算 · 规划调用 ${summary.llm_calls} 次（派发 ${summary.provider_attempts} 次）`]
  if (summary.reported_calls > 0) {
    const input = summary.actual_input_tokens === null ? '未提供' : String(summary.actual_input_tokens)
    const output = summary.actual_output_tokens === null ? '未提供' : String(summary.actual_output_tokens)
    parts.push(`提供方报告 ${summary.reported_calls} 次：输入 ${input} / 输出 ${output} tokens`)
  }
  if (summary.unknown_usage_calls > 0) {
    parts.push(`实际用量未提供 ${summary.unknown_usage_calls} 次`)
  }
  if (summary.reported_calls > 0 && summary.unknown_usage_calls === 0 && !summary.usage_complete) {
    parts.push('提供方报告不完整')
  }
  parts.push(`本地估计 ~${summary.char_total} 字符`)
  if (summary.tiktoken_available) {
    parts.push(`~${summary.tiktoken_total} tiktoken 代理（非账单）`)
  } else {
    parts.push('tiktoken 估计不可用')
  }
  return parts.join(' · ')
}
