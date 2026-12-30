import { useEffect, useRef } from 'react'
import Plotly from 'plotly.js-dist-min'

interface Props {
  spec: { data: any[]; layout: any }
  height?: number
  chartId?: string
  /** Optional click hook used by the BI workspace for cross-filtering. */
  onPointClick?: (point: Record<string, any>) => void
}

export function PlotlyChart({ spec, height = 380, chartId, onPointClick }: Props) {
  const ref = useRef<HTMLDivElement>(null)
  const clickRef = useRef(onPointClick)
  clickRef.current = onPointClick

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
      // Plotly's typed event API is not part of the minimal declaration file.
      const emitter = element as any
      if (typeof emitter.on === 'function') {
        emitter.on('plotly_click', (event: { points?: Record<string, any>[] }) => {
          const point = event?.points?.[0]
          if (point) clickRef.current?.(point)
        })
      }
    } catch (error) {
      console.error('plotly render failed', error)
    }
    return () => {
      try {
        const emitter = element as any
        if (typeof emitter.removeAllListeners === 'function') {
          emitter.removeAllListeners('plotly_click')
        }
        Plotly.purge(element)
      } catch {
        // ignore
      }
    }
  }, [spec, height])

  return <div id={chartId} ref={ref} style={{ width: '100%' }} />
}
