import { useEffect, useRef } from 'react'
import Plotly from 'plotly.js-dist-min'

interface Props {
  spec: { data: any[]; layout: any }
  height?: number
  chartId?: string
}

export function PlotlyChart({ spec, height = 380, chartId }: Props) {
  const ref = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const element = ref.current
    if (!element || !spec) return
    const resolvedHeight = Math.max(height, Number(spec.layout?.height) || 0)
    const layout = {
      ...spec.layout,
      autosize: true,
      height: resolvedHeight,
      margin: {
        l: 58,
        r: 30,
        t: 40,
        b: 52,
        ...(spec.layout?.margin || {})
      }
    }
    try {
      Plotly.react(element, spec.data || [], layout, {
        responsive: true,
        displayModeBar: false,
        doubleClick: 'reset'
      })
    } catch (error) {
      console.error('plotly render failed', error)
    }
    return () => {
      try {
        Plotly.purge(element)
      } catch {
        // ignore
      }
    }
  }, [spec, height])

  return <div id={chartId} ref={ref} style={{ width: '100%' }} />
}
