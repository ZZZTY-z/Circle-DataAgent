/**
 * Pure declarative-spec helpers shared by the renderer and its unit tests.
 * No DOM, API or model-provider access lives here.
 */
export type BiDeclarativeSpec = Record<string, any>

/**
 * The only keys a renderer may send back to the local BI engine. Runtime-only
 * values (last_snapshot_id, snapshots, cache data, chat messages, scripts,
 * HTML, SQL) are intentionally absent: the backend rejects unexpected fields,
 * and the UI must never smuggle transient or model-generated content into a
 * saved specification.
 */
export const DECLARATIVE_SPEC_KEYS = [
  'schema_version',
  'spec_version',
  'dashboard_id',
  'name',
  'dataset_id',
  'data_version',
  'semantics_version',
  'grain',
  'field_map',
  'metrics',
  'charts',
  'filters',
  'layout',
  'report',
  'currency_assumption'
] as const

/**
 * Whitelist declared keys and deep-clone them. Timestamps are runtime-owned
 * (the engine stamps create/update time), so renderer copies never overwrite
 * them. This function only shapes data; all semantic validation still happens
 * on the local engine before preview, save, refresh and reopen.
 */
export function declarativeSpec(input: BiDeclarativeSpec): BiDeclarativeSpec {
  const clean: BiDeclarativeSpec = {}
  for (const key of DECLARATIVE_SPEC_KEYS) {
    if (input[key] !== undefined) clean[key] = JSON.parse(JSON.stringify(input[key]))
  }
  return clean
}

/**
 * Native month-select options must include the declarative filter's selected
 * month even when that month is not an observed domain value. An interior
 * unobserved month is a true-zero slice; an out-of-coverage month is honest
 * missing data. Without this option the browser would visibly fall back to a
 * different month while the frozen snapshot still belongs to the selected one.
 * This only shapes the control; it never adds a month to the domain, trend,
 * comparisons or report data.
 */
export function filterMonthOptions(observed: readonly unknown[] | undefined, selected: unknown): string[] {
  const months = Array.isArray(observed)
    ? [...new Set(observed.filter((month): month is string => typeof month === 'string' && month.length > 0))]
    : []
  const value = typeof selected === 'string' ? selected.trim() : ''
  if (value && !months.includes(value)) months.push(value)
  return months.sort()
}
