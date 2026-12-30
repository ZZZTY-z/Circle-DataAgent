import type { BiChanges, BiContribution, BiSnapshot, BiTrend } from '../../bi'

export const BI_FONT =
  "'Segoe UI Variable Text', 'Segoe UI', 'Microsoft YaHei UI', 'Microsoft YaHei', 'PingFang SC', sans-serif"

export const SERIES_COLORS = ['#1d4ed8', '#0f766e', '#b45309', '#9f1239', '#4338ca', '#0369a1']

const BASE_LAYOUT: Record<string, any> = {
  paper_bgcolor: 'rgba(0,0,0,0)',
  plot_bgcolor: 'rgba(0,0,0,0)',
  font: { family: BI_FONT, size: 12, color: '#475569' },
  hoverlabel: {
    bgcolor: '#0f172a',
    bordercolor: '#0f172a',
    font: { family: BI_FONT, size: 12, color: '#ffffff' }
  },
  margin: { l: 56, r: 22, t: 16, b: 44 },
  showlegend: false,
  dragmode: false
}

function tickEvery(months: string[]): number {
  if (months.length <= 12) return 1
  return Math.ceil(months.length / 9)
}

/**
 * Monthly trend. The engine supplies only actually observed months (D-04):
 * missing calendar months are omitted, never plotted as null placeholders or
 * zero-filled. Points with a partial status keep their numeric value but use
 * a hollow amber marker and expose the status in the tooltip.
 */
export function buildTrendFigure(trend: BiTrend, selectedMonth?: string): { data: any[]; layout: any } {
  const months = trend.points.map((p) => p.month)
  const y = trend.points.map((p) =>
    p.status === 'missing_data' || p.status === 'not_applicable' || p.value === null || p.value === undefined
      ? null
      : p.value
  )
  const statusLabel: Record<string, string> = {
    ok: '完整',
    zero: '真实为零',
    partial: '部分数据',
    missing_data: '缺数据',
    not_comparable: '不可比',
    not_applicable: '不适用'
  }
  const custom = trend.points.map((p) => [
    p.month,
    p.display,
    statusLabel[p.status] || p.status,
    p.reason_text || '',
    p.complete ? '完整' : '不完整'
  ])
  return {
    data: [
      {
        type: 'scatter',
        mode: 'lines+markers',
        name: trend.metric_name,
        x: months,
        y,
        customdata: custom,
        connectgaps: false,
        line: { color: SERIES_COLORS[0], width: 2.6, shape: 'linear' },
        marker: {
          size: 7,
          color: trend.points.map((p) =>
            p.status === 'partial' ? '#ffffff' : p.status === 'missing_data' ? '#ffffff' : SERIES_COLORS[0]
          ),
          line: {
            color: trend.points.map((p) =>
              p.status === 'partial' ? '#d97706' : p.status === 'missing_data' ? '#94a3b8' : '#ffffff'
            ),
            width: 1.8
          }
        },
        fill: 'tozeroy',
        fillcolor: 'rgba(29, 78, 216, 0.07)',
        hovertemplate:
          '<b>%{customdata[0]}</b><br>' +
          trend.metric_name +
          '：%{customdata[1]} ' +
          trend.unit +
          '<br>状态：%{customdata[2]}%{customdata[3]}' +
          '<br>点击按此月筛选<extra></extra>'
      }
    ],
    layout: {
      ...BASE_LAYOUT,
      margin: { l: 58, r: 18, t: 12, b: 42 },
      xaxis: {
        type: 'category',
        categoryorder: 'array',
        categoryarray: months,
        tickmode: 'array',
        tickvals: months.filter((_, index) => index % tickEvery(months) === 0 || index === months.length - 1),
        tickangle: 0,
        tickfont: { size: 11, color: '#64748b' },
        showgrid: false,
        showline: true,
        linecolor: '#e2e8f0',
        fixedrange: true
      },
      yaxis: {
        title: { text: `${trend.metric_name}（${trend.unit}）`, font: { size: 11, color: '#64748b' } },
        gridcolor: '#eef2f6',
        zerolinecolor: '#cbd5e1',
        tickfont: { size: 11, color: '#64748b' },
        fixedrange: true,
        rangemode: 'tozero'
      },
      shapes: selectedMonth
        ? [
            {
              type: 'line',
              x0: selectedMonth,
              x1: selectedMonth,
              y0: 0,
              y1: 1,
              yref: 'paper',
              line: { color: '#d97706', width: 1.4, dash: 'dot' }
            }
          ]
        : [],
      hovermode: 'closest'
    }
  }
}

/**
 * Horizontal contribution ranking for one dimension. Bars can be clicked to
 * filter by the dimension member. Totals with missing values stay marked.
 */
export function buildContributionFigure(
  contribution: BiContribution,
  dimension: 'region' | 'channel'
): { data: any[]; layout: any } {
  const dim = contribution.dimensions?.[dimension]
  const entries = [...(dim?.entries || [])].reverse()
  const labels = entries.map((entry) => entry.label)
  const values = entries.map((entry) => (entry.status === 'missing_data' ? null : entry.value))
  const palette = dimension === 'region' ? ['#1d4ed8', '#0f766e', '#7c3aed', '#b45309'] : ['#0369a1', '#0f766e', '#be123c']
  const colors = entries.map((_, index) => palette[index % palette.length])
  const custom = entries.map((entry) => [
    entry.label,
    entry.display,
    entry.share_display || '—',
    entry.status === 'missing_data' ? '缺数据' : entry.complete ? '完整' : '部分数据'
  ])
  return {
    data: [
      {
        type: 'bar',
        orientation: 'h',
        x: values,
        y: labels,
        customdata: custom,
        marker: { color: colors, line: { width: 0 } },
        text: entries.map((entry) => entry.display),
        textposition: 'outside',
        cliponaxis: false,
        textfont: { size: 11, color: '#334155', family: BI_FONT },
        hovertemplate:
          '<b>%{customdata[0]}</b><br>' +
          contribution.metric_name +
          '：%{customdata[1]} ' +
          contribution.unit +
          '<br>占比：%{customdata[2]} · %{customdata[3]}' +
          '<br>点击按此' +
          (dim?.label || dimension) +
          '筛选<extra></extra>'
      }
    ],
    layout: {
      ...BASE_LAYOUT,
      margin: { l: 70, r: 62, t: 8, b: 30 },
      xaxis: {
        title: { text: `${contribution.metric_name}（${contribution.unit}）`, font: { size: 10.5, color: '#64748b' } },
        gridcolor: '#eef2f6',
        zerolinecolor: '#cbd5e1',
        tickfont: { size: 10.5, color: '#64748b' },
        fixedrange: true,
        rangemode: 'tozero'
      },
      yaxis: {
        type: 'category',
        categoryorder: 'array',
        categoryarray: labels,
        tickfont: { size: 11.5, color: '#334155' },
        showgrid: false,
        fixedrange: true,
        automargin: true
      },
      hovermode: 'closest',
      bargap: 0.38
    }
  }
}

export function chartById(snapshot: BiSnapshot, id: string): { kind: string; value: any } | null {
  if (snapshot.trends?.[id]) return { kind: 'trend', value: snapshot.trends[id] }
  if (snapshot.contributions?.[id]) return { kind: 'contribution', value: snapshot.contributions[id] }
  if (snapshot.changes?.[id]) return { kind: 'changes', value: snapshot.changes[id] }
  return null
}

export function chartTitle(c: { type: string; metric: string; title?: string }, snapshot: BiSnapshot): string {
  if (c.title) return c.title
  const name = snapshot.metrics?.[c.metric]?.name || c.metric
  if (c.type === 'trend') return `${name}月度趋势`
  if (c.type === 'contribution') return `${name}贡献排行`
  return `${name}重点变化`
}

export function changeRowsFor(change: BiChanges): BiChanges['rows'] {
  return change.rows || []
}
