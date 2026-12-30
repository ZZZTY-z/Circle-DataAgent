// Renderer model tests for the BI workspace. They transpile the real pure TS
// modules with the already-installed TypeScript compiler and run in Node;
// no browser, network, provider API or extra dependency is required.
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
const sourceRoot = join(here, '..', 'src', 'renderer', 'src')
const scratch = mkdtempSync(join(tmpdir(), 'dataagent-bi-renderer-test-'))
after(() => rmSync(scratch, { recursive: true, force: true }))

async function loadPureTs(relative) {
  const source = readFileSync(join(sourceRoot, relative), 'utf8')
  const output = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 }
  }).outputText
  const file = join(scratch, relative.replace(/[\\/]/g, '_').replace(/\.ts$/, '.mjs'))
  writeFileSync(file, output, 'utf8')
  return import(pathToFileURL(file).href)
}

const charts = await loadPureTs('components/bi/biCharts.ts')
const model = await loadPureTs('biModel.ts')

const longLabel = '华东大区重点客户与高价值渠道联合经营分组（长标签验证）'

test('trend defensive guards keep real zeros and partial values distinct without coercing nulls to zero', () => {
  const trend = {
    metric_name: '净销售额',
    unit: '元',
    points: [
      { month: '2026-02', value: 0, display: '0.00', status: 'zero', complete: true },
      { month: '2026-03', value: null, display: '缺数据', status: 'missing_data', complete: false },
      { month: '2026-04', value: 120, display: '120.00', status: 'ok', complete: true },
      { month: '2026-05', value: 100, display: '100.00', status: 'partial', complete: false, reason_text: '部分输入缺失' },
      { month: '2026-06', value: 150, display: '150.00', status: 'not_applicable', complete: false }
    ]
  }
  const { data, layout } = charts.buildTrendFigure(trend, '2026-05')
  const trace = data[0]
  assert.deepEqual(trace.x, ['2026-02', '2026-03', '2026-04', '2026-05', '2026-06'])
  // Renderer defence-in-depth only: backend D-04 never emits missing-month
  // placeholder points. If malformed/unavailable points ever reach this pure
  // renderer, a real zero stays 0 and nulls are never coerced to zero.
  assert.deepEqual(trace.y, [0, null, 120, 100, null])
  assert.equal(trace.connectgaps, false)
  assert.equal(trace.marker.line.color[0], '#ffffff')
  assert.equal(trace.marker.line.color[1], '#94a3b8')
  assert.equal(trace.marker.line.color[2], '#ffffff')
  assert.equal(trace.marker.line.color[3], '#d97706')
  assert.equal(trace.marker.color[3], '#ffffff')
  assert.equal(trace.customdata[1][2], '缺数据')
  assert.equal(trace.customdata[3][2], '部分数据')
  assert.match(trace.hovertemplate, /点击按此月筛选/)
  assert.equal(layout.xaxis.categoryarray.length, 5)
  assert.deepEqual(layout.shapes.map((shape) => [shape.x0, shape.x1]), [['2026-05', '2026-05']])
  assert.equal(layout.dragmode, false)
})

test('D-04 observed-only trend draws exactly the supplied months and fabricates no gap placeholders', () => {
  // The engine omits unobserved calendar months entirely. This fixture has a
  // 13-month span with only four observed months, including a genuine zero.
  const observed = ['2023-07', '2024-11', '2025-01', '2026-06']
  const values = [120, 0, 130, 140]
  const statuses = ['ok', 'zero', 'ok', 'ok']
  const points = observed.map((month, index) => ({
    month,
    value: values[index],
    display: values[index].toFixed(2),
    status: statuses[index],
    complete: true
  }))
  const { data, layout } = charts.buildTrendFigure(
    { metric_name: '净销售额', unit: '元', start: '2023-07', end: '2026-06', window: 'coverage', points },
    '2026-06'
  )
  const trace = data[0]
  assert.deepEqual(trace.x, observed)
  assert.deepEqual(trace.y, values)
  assert.equal(trace.y.includes(null), false)
  assert.equal(trace.x.includes('2024-12'), false)
  assert.deepEqual(layout.xaxis.categoryarray, observed)
  assert.equal(trace.x.length, 4, 'no synthetic filler months')
  assert.equal(trace.x.every((month, index) => month === points[index].month), true)
  assert.equal(trace.value, undefined)
  assert.deepEqual(layout.shapes.map((shape) => [shape.x0, shape.x1]), [['2026-06', '2026-06']])
})

test('trend retains long Chinese labels and all 36 declared months', () => {
  const months = Array.from({ length: 36 }, (_, i) => {
    const y = 2023 + Math.floor((6 + i) / 12)
    const m = ((6 + i) % 12) + 1
    return `${y}-${String(m).padStart(2, '0')}`
  })
  const points = months.map((month) => ({ month, value: 100, display: '100.00', status: 'ok', complete: true }))
  const { data, layout } = charts.buildTrendFigure({ metric_name: longLabel, unit: '元', points })
  assert.equal(data[0].x.length, 36)
  assert.equal(data[0].name, longLabel)
  assert.ok(layout.xaxis.tickvals.includes('2023-07'))
  assert.ok(layout.xaxis.tickvals.includes('2026-06'))
  assert.ok(layout.xaxis.tickvals.length <= 10, '36 months use a readable tick subset')
  assert.equal(layout.yaxis.title.text, `${longLabel}（元）`)
})

test('contribution is a horizontal ranking with clickable labels, shares and honest gaps', () => {
  const contribution = {
    metric_name: '净销售额',
    unit: '元',
    month: '2026-06',
    dimensions: {
      region: {
        label: '区域',
        total_status: 'ok',
        entries: [
          { key: 'east', label: '华东', value: 130, display: '130.00', status: 'ok', complete: true, share_display: '34.7%' },
          { key: 'north', label: longLabel, value: null, display: '缺数据', status: 'missing_data', complete: false, share_display: '—' },
          { key: 'south', label: '华南', value: 0, display: '0.00', status: 'zero', complete: true, share_display: '0.0%' }
        ]
      }
    }
  }
  const { data, layout } = charts.buildContributionFigure(contribution, 'region')
  const trace = data[0]
  assert.equal(trace.type, 'bar')
  assert.equal(trace.orientation, 'h')
  // Plotly draws horizontal categories bottom-up, so the visual order from top
  // is restored by reversing the engine ranking for display.
  assert.deepEqual(trace.y, ['华南', longLabel, '华东'])
  assert.deepEqual(trace.x, [0, null, 130])
  assert.deepEqual(trace.text, ['0.00', '缺数据', '130.00'])
  assert.equal(trace.customdata[1][2], '—')
  assert.equal(trace.customdata[1][3], '缺数据')
  assert.equal(trace.cliponaxis, false)
  assert.match(trace.hovertemplate, /点击按此区域筛选/)
  assert.equal(layout.yaxis.type, 'category')
  assert.equal(layout.yaxis.fixedrange, true)
  assert.equal(layout.xaxis.rangemode, 'tozero')
})

test('chart dispatch, title fallback and change rows use only the frozen snapshot', () => {
  const snapshot = {
    metrics: { net_sales: { name: '净销售额' }, orders: { name: '订单量' } },
    trends: { trend: { id: 'trend' } },
    contributions: { contribution: { id: 'contribution' } },
    changes: { changes: { rows: [{ key: 'r1' }] } }
  }
  assert.equal(charts.chartById(snapshot, 'trend').kind, 'trend')
  assert.equal(charts.chartById(snapshot, 'contribution').kind, 'contribution')
  assert.equal(charts.chartById(snapshot, 'changes').kind, 'changes')
  assert.equal(charts.chartById(snapshot, 'unknown'), null)
  assert.equal(charts.chartTitle({ type: 'trend', metric: 'net_sales' }, snapshot), '净销售额月度趋势')
  assert.equal(charts.chartTitle({ type: 'contribution', metric: 'orders' }, snapshot), '订单量贡献排行')
  assert.equal(charts.chartTitle({ type: 'changes', metric: 'orders' }, snapshot), '订单量重点变化')
  assert.equal(charts.chartTitle({ type: 'trend', metric: 'orders', title: longLabel }, snapshot), longLabel)
  assert.deepEqual(charts.changeRowsFor(snapshot.changes.changes), [{ key: 'r1' }])
  assert.deepEqual(charts.changeRowsFor({}), [])
})

test('declarativeSpec whitelists declared fields, strips runtime/model output and deep-clones', () => {
  const original = {
    schema_version: 'bi-spec-1.0',
    name: '经营分析看板',
    dataset_id: 'synthetic-orders',
    grain: 'order_line',
    field_map: { order_id: '订单号', amount: '金额' },
    metrics: ['net_sales', 'orders'],
    charts: [{ id: 'trend-1', type: 'trend', metric: 'net_sales', title: longLabel }],
    filters: { month: '2026-06', regions: [], channels: [] },
    layout: ['trend-1', 'kpis'],
    report: { title: '经营分析报告', sections: ['period', 'scope'] },
    last_snapshot_id: 'snap_should_not_be_sent',
    snapshot: { raw_rows: [{ customer: 'synthetic-only' }] },
    cache: { key: 'secret-cache-key' },
    created_at: '2000-01-01T00:00:00Z',
    updated_at: '2000-01-01T00:00:00Z',
    generated_sql: 'SELECT * FROM orders',
    script: 'console.log("untrusted")',
    html: '<script>alert(1)</script>',
    chat_history: [{ role: 'user', content: 'private' }]
  }
  const clean = model.declarativeSpec(original)
  assert.deepEqual(Object.keys(clean).sort(), [
    'charts', 'dataset_id', 'field_map', 'filters', 'grain', 'layout', 'metrics', 'name', 'report', 'schema_version'
  ])
  for (const forbidden of ['last_snapshot_id', 'snapshot', 'cache', 'created_at', 'updated_at', 'generated_sql', 'script', 'html', 'chat_history']) {
    assert.equal(forbidden in clean, false, `${forbidden} must not leave the renderer`)
  }
  assert.equal(clean.charts[0].title, longLabel)
  // Editing a preview copy must never mutate the opened dashboard or its
  // frozen snapshot held elsewhere in React state.
  clean.filters.regions.push('华东')
  clean.charts[0].title = 'changed'
  assert.deepEqual(original.filters.regions, [])
  assert.equal(original.charts[0].title, longLabel)
  assert.deepEqual(Object.keys(model.declarativeSpec({})), [])
})

test('renderer shell declares an inline empty favicon so local serving never probes /favicon.ico', () => {
  const shell = readFileSync(join(here, '..', 'src', 'renderer', 'index.html'), 'utf8')
  assert.match(shell, /<link\s+rel="icon"\s+href="data:,"\s*\/?>/)
  assert.doesNotMatch(shell, /rel="icon"[^>]+(?:https?:|\/favicon)/)
})

test('S9 month select keeps an explicitly selected unobserved month instead of displaying another observed month', () => {
  const observed = ['2025-06', '2026-05', '2026-06']
  const original = [...observed]
  // Interior gap selected by the declarative spec: must remain the visible
  // option even though the observed domain has no July 2025 record at all.
  const interior = model.filterMonthOptions(observed, '2025-07')
  assert.deepEqual(interior, ['2025-06', '2025-07', '2026-05', '2026-06'])
  assert.deepEqual(observed, original, 'observed schema domain must never be mutated or extended')
  // This only shapes the control; it cannot turn the gap into an observed month.
  assert.equal(observed.includes('2025-07'), false)
  // Out-of-coverage explicit selections (the honest-missing S4 case) stay bound too.
  assert.deepEqual(model.filterMonthOptions(observed, '2024-01'), ['2024-01', '2025-06', '2026-05', '2026-06'])
  // Observed selections are unchanged, duplicates collapse deterministically, and empty input is safe.
  assert.deepEqual(model.filterMonthOptions(observed, '2026-06'), original)
  assert.deepEqual(model.filterMonthOptions(['2026-06', '2025-06', '2026-06'], undefined), ['2025-06', '2026-06'])
  assert.deepEqual(model.filterMonthOptions(undefined, '2025-07'), ['2025-07'])
  assert.deepEqual(model.filterMonthOptions(['2025-06', 42, null], ''), ['2025-06'])
  assert.deepEqual(model.filterMonthOptions(observed, ' 2025-07 '), ['2025-06', '2025-07', '2026-05', '2026-06'])
})
