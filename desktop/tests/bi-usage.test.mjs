// T13 token-accounting re-review: renderer usage display, transpiled from the
// real pure TS helper with the installed TypeScript compiler. Offline only.
import assert from 'node:assert/strict'
import { after, test } from 'node:test'
import { createRequire } from 'node:module'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const require = createRequire(import.meta.url)
const ts = require('typescript')
const here = fileURLToPath(new URL('.', import.meta.url))
const source = readFileSync(join(here, '..', 'src', 'renderer', 'src', 'biUsage.ts'), 'utf8')
const scratch = mkdtempSync(join(tmpdir(), 'dataagent-bi-usage-test-'))
after(() => rmSync(scratch, { recursive: true, force: true }))
const output = ts.transpileModule(source, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 }
}).outputText
const file = join(scratch, 'biUsage.mjs')
writeFileSync(file, output, 'utf8')
const usage = await import(pathToFileURL(file).href)

const proxy = (overrides = {}) => ({
  actual: false,
  llm_calls: 1,
  provider_attempts: 1,
  input_tokens: null,
  output_tokens: null,
  total_tokens: null,
  usage_complete: false,
  usage_reported_calls: 0,
  char_proxy: { method: 'characters', input: 1000, output: 50, total: 1050, estimated: true, is_provider_usage: false },
  tiktoken_proxy: { encoding: 'cl100k_base', available: true, input: 300, output: 20, total: 320, estimated: true, is_provider_usage: false },
  ...overrides
})

test('local/draft/export responses stay at zero model usage with neutral wording', () => {
  const empty = usage.emptyBiUsageSummary()
  const local = usage.summarizeBiUsage({ llm_calls: 0, usage: { llm_calls: 0, provider_attempts: 0, actual: false } })
  assert.deepEqual(local, empty)
  assert.equal(usage.usageBadgeText(empty), '本地计算 · 模型调用 0 次')
  assert.doesNotMatch(usage.usageBadgeText(empty), /实际账单|实际费用|计费/)
})

test('unknown provider usage is shown as not provided and proxies are marked with ~', () => {
  // The real API envelope duplicates flattened fields and `usage`; nested wins
  // and must be counted exactly once.
  const envelope = { llm_calls: 1, provider_attempts: 1, actual: false, ...proxy(), usage: proxy(), stage: 'nl_plan' }
  const summary = usage.summarizeBiUsage(envelope)
  assert.equal(summary.llm_calls, 1)
  assert.equal(summary.provider_attempts, 1)
  assert.equal(summary.reported_calls, 0)
  assert.equal(summary.unknown_usage_calls, 1)
  assert.equal(summary.actual_input_tokens, null)
  assert.equal(summary.actual_output_tokens, null)
  assert.equal(summary.actual_total_tokens, null)
  assert.equal(summary.char_total, 1050)
  assert.equal(summary.tiktoken_total, 320)
  const text = usage.usageBadgeText(summary)
  assert.match(text, /本地计算 · 规划调用 1 次（派发 1 次）/)
  assert.match(text, /实际用量未提供 1 次/)
  assert.match(text, /本地估计 ~1050 字符/)
  assert.match(text, /~320 tiktoken 代理（非账单）/)
  assert.doesNotMatch(text, /实际账单|实际费用|计费|提供方报告 \d/)
})

test('provider-reported actual tokens are displayed without confusing them with proxies', () => {
  const reported = proxy({
    actual: true,
    input_tokens: 120,
    output_tokens: 30,
    total_tokens: 150,
    usage_complete: true,
    usage_reported_calls: 1
  })
  const summary = usage.summarizeBiUsage({ llm_calls: 1, provider_attempts: 1, actual: true, ...reported, usage: reported })
  assert.equal(summary.reported_calls, 1)
  assert.equal(summary.unknown_usage_calls, 0)
  assert.equal(summary.actual_input_tokens, 120)
  assert.equal(summary.actual_output_tokens, 30)
  assert.equal(summary.actual_total_tokens, 150)
  assert.equal(summary.usage_complete, true)
  const text = usage.usageBadgeText(summary)
  assert.match(text, /提供方报告 1 次：输入 120 \/ 输出 30 tokens/)
  assert.doesNotMatch(text, /未提供|不完整/)
  assert.match(text, /本地估计 ~1050 字符/)
  assert.doesNotMatch(text, /实际账单|实际费用|计费/)
})

test('partial provider receipts never fabricate missing components', () => {
  const partial = proxy({ actual: true, input_tokens: 17, output_tokens: null, total_tokens: null, usage_reported_calls: 1 })
  const summary = usage.summarizeBiUsage({ llm_calls: 1, provider_attempts: 1, usage: partial })
  assert.equal(summary.reported_calls, 1)
  assert.equal(summary.actual_input_tokens, 17)
  assert.equal(summary.actual_output_tokens, null)
  assert.equal(summary.actual_total_tokens, null)
  assert.equal(summary.usage_complete, false)
  const text = usage.usageBadgeText(summary)
  assert.match(text, /输入 17 \/ 输出 未提供 tokens/)
  assert.match(text, /提供方报告不完整/)
  assert.doesNotMatch(text, /实际账单|实际费用|计费/)
})

test('transport retries count attempts separately from completed calls', () => {
  const failed = usage.summarizeBiUsage({ llm_calls: 0, provider_attempts: 1, actual: false, usage: { llm_calls: 0, provider_attempts: 1, actual: false } })
  const success = usage.summarizeBiUsage({ llm_calls: 1, provider_attempts: 1, actual: false, usage: proxy() })
  const total = usage.mergeBiUsage(failed, success)
  assert.equal(total.llm_calls, 1)
  assert.equal(total.provider_attempts, 2)
  assert.equal(total.unknown_usage_calls, 1)
  assert.match(usage.usageBadgeText(total), /规划调用 1 次（派发 2 次）/)
  assert.match(usage.usageBadgeText(total), /实际用量未提供 1 次/)
})

test('session accumulation preserves a real receipt beside local/unknown calls and proxies', () => {
  const actual = usage.summarizeBiUsage({
    llm_calls: 1,
    provider_attempts: 1,
    usage: proxy({ actual: true, input_tokens: 120, output_tokens: 30, total_tokens: 150, usage_complete: true, usage_reported_calls: 1 })
  })
  const localZero = usage.summarizeBiUsage({ llm_calls: 0, usage: { llm_calls: 0, provider_attempts: 0, actual: false } })
  const unknown = usage.summarizeBiUsage({ usage: proxy() })
  const afterLocal = usage.mergeBiUsage(actual, localZero)
  assert.equal(afterLocal.reported_calls, 1)
  assert.equal(afterLocal.actual_input_tokens, 120)
  assert.equal(afterLocal.actual_output_tokens, 30)
  assert.equal(afterLocal.actual_total_tokens, 150)
  assert.equal(afterLocal.usage_complete, true)
  assert.equal(afterLocal.tiktoken_available, true)
  const mixed = usage.mergeBiUsage(afterLocal, unknown)
  assert.equal(mixed.llm_calls, 2)
  assert.equal(mixed.reported_calls, 1)
  assert.equal(mixed.unknown_usage_calls, 1)
  assert.equal(mixed.actual_input_tokens, 120)
  assert.equal(mixed.actual_output_tokens, 30)
  // The reported call and the unknown call each carry their own local proxy.
  assert.equal(mixed.char_total, 2100)
  assert.equal(mixed.tiktoken_total, 640)
  assert.equal(mixed.usage_complete, false)
  const text = usage.usageBadgeText(mixed)
  assert.match(text, /提供方报告 1 次：输入 120 \/ 输出 30 tokens/)
  assert.match(text, /实际用量未提供 1 次/)
  assert.match(text, /本地估计 ~2100 字符/)
})

test('missing tiktoken availability falls back honestly; partial proxy sums stay partial', () => {
  const unavailable = usage.summarizeBiUsage({
    usage: proxy({ tiktoken_proxy: { encoding: 'cl100k_base', available: false, input: null, output: null, total: null, is_provider_usage: false } })
  })
  assert.equal(unavailable.tiktoken_available, false)
  assert.equal(unavailable.tiktoken_total, null)
  assert.match(usage.usageBadgeText(unavailable), /tiktoken 估计不可用/)
  const partialA = usage.summarizeBiUsage({
    usage: proxy({ actual: true, input_tokens: 17, output_tokens: null, total_tokens: null, usage_reported_calls: 1 })
  })
  const partialB = usage.summarizeBiUsage({
    usage: proxy({ actual: true, input_tokens: 20, output_tokens: 5, total_tokens: 25, usage_reported_calls: 1 })
  })
  const merged = usage.mergeBiUsage(partialA, partialB)
  assert.equal(merged.reported_calls, 2)
  assert.equal(merged.unknown_usage_calls, 0)
  // Components that were actually reported may be summed; missing
  // components and the overall completeness flag must stay partial.
  assert.equal(merged.actual_input_tokens, 37)
  assert.equal(merged.actual_output_tokens, null)
  assert.equal(merged.usage_complete, false)
  assert.match(usage.usageBadgeText(merged), /提供方报告不完整/)
})
