import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import Plotly from 'plotly.js-dist-min'
import { Check, Download, Maximize2 } from 'lucide-react'
import { api } from '../api'
import type { Artifact } from '../types'
import { cx, tr } from '../lib/utils'
import { PlotlyChart } from './PlotlyChart'

interface Props {
  artifact: Artifact
  locale: string
  variant?: 'inline' | 'modal'
  onExpand?: () => void
}

export function ChartCard({ artifact, locale, variant = 'inline', onExpand }: Props) {
  const { t } = useTranslation()
  const title = tr(artifact.title, locale)
  const caption = tr(artifact.caption, locale)
  const chartId = `chart-${artifact.id}-${variant}`
  const [saved, setSaved] = useState(false)

  const download = async () => {
    const element = document.getElementById(chartId)
    if (!element) return
    try {
      await api.saveArtifact(artifact.id)
      setSaved(true)
    } catch (error) {
      console.error('save artifact failed', error)
    }
    try {
      await Plotly.downloadImage(element, {
        format: 'png',
        filename: (title || 'chart').replace(/[\\/:*?"<>|]/g, '-'),
        width: 1400,
        height: 900,
        scale: 2
      })
    } catch (error) {
      console.error(error)
    }
  }

  return (
    <div className="overflow-hidden rounded-3xl border border-[#EDE9E1] bg-surface shadow-soft print-card">
      <div className="flex items-start justify-between gap-3 px-5 pb-2 pt-5">
        <div className="min-w-0">
          <p className="text-[13.5px] font-medium tracking-[-0.005em] text-ink">{title}</p>
          {caption && (
            <p className="mt-1 line-clamp-2 text-[11.5px] leading-relaxed text-muted">{caption}</p>
          )}
        </div>
        <div className="flex shrink-0 items-center gap-1 print:hidden">
          <button
            onClick={download}
            title={saved ? t('common.saved') : t('common.saveChart')}
            className="grid h-8 w-8 place-items-center rounded-full text-muted transition hover:bg-canvas-deep hover:text-ink"
          >
            {saved ? <Check size={14} className="text-mint" /> : <Download size={14} />}
          </button>
          {variant === 'inline' && onExpand && (
            <button
              onClick={onExpand}
              title={t('common.expand')}
              className="grid h-8 w-8 place-items-center rounded-full text-muted transition hover:bg-canvas-deep hover:text-ink"
            >
              <Maximize2 size={14} />
            </button>
          )}
        </div>
      </div>
      <div className="bg-gradient-to-b from-white via-white to-[#FCFAF5]">
        <PlotlyChart
          spec={artifact.plotly!}
          height={variant === 'modal' ? 600 : 380}
          chartId={chartId}
        />
      </div>
    </div>
  )
}

export function TableCard({
  artifact,
  locale,
  variant = 'inline',
  onExpand
}: Props) {
  const { t } = useTranslation()
  const table = artifact.table
  if (!table) return null
  return (
    <div className="overflow-hidden rounded-3xl border border-[#EDE9E1] bg-surface shadow-soft print-card">
      <div className="flex items-start justify-between gap-3 px-5 py-4">
        <div className="min-w-0">
          <p className="truncate text-[13.5px] font-medium tracking-[-0.005em] text-ink">
            {tr(artifact.title, locale)}
          </p>
          <p className="mt-1 text-[11.5px] text-muted">
            {t('chart.rows', { n: table.total_rows })}
          </p>
        </div>
        {variant === 'inline' && onExpand && (
          <button
            onClick={onExpand}
            className="grid h-8 w-8 place-items-center rounded-full text-muted transition hover:bg-canvas-deep hover:text-ink print:hidden"
          >
            <Maximize2 size={15} />
          </button>
        )}
      </div>
      <div className={cx('scroll-thin overflow-auto', variant === 'modal' ? 'max-h-[60vh]' : 'max-h-72')}>
        <table className="w-full border-collapse text-[12px]">
          <thead className="sticky top-0 bg-canvas/95 backdrop-blur">
            <tr>
              {table.columns.map((column) => (
                <th
                  key={column}
                  className="whitespace-nowrap border-b border-line px-3 py-2 text-left font-medium text-muted"
                >
                  {column}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {table.rows.map((row, rowIndex) => (
              <tr key={rowIndex} className="hover:bg-canvas/60">
                {row.map((cell, cellIndex) => (
                  <td
                    key={cellIndex}
                    className="whitespace-nowrap border-b border-line/60 px-3 py-1.5 text-ink-soft"
                  >
                    {cell === null || cell === undefined ? '—' : String(cell)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
