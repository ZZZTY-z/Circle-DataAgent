import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import {
  Boxes,
  Brain,
  ChartBar,
  ChartColumn,
  ChartScatter,
  ChartSpline,
  ChevronRight,
  ClipboardList,
  Database,
  Gauge,
  Landmark,
  Plus,
  Radio,
  ShieldCheck,
  Sigma,
  Sparkles,
  SquareFunction,
  Stethoscope,
  Store,
  Tags,
  Target,
  Trash2,
  TrendingUp,
  Wrench
} from 'lucide-react'
import type { LucideIcon } from 'lucide-react'
import type { Dataset } from '../types'
import { cx, nf } from '../lib/utils'
import { CATALOG, type CatalogEntry, type I18n } from '../lib/modelCatalog'
import { ANALYSIS_MENU } from '../lib/analysisMenu'

interface Props {
  datasets: Dataset[]
  activeId: string | null
  onSelect: (id: string) => void
  onNew: () => void
  onDemo: () => void
  onConnectDb: () => void
  onDelete: (id: string) => void
  onPickModel: (entry: CatalogEntry) => void
  toolCount: number
  demoBusy?: boolean
  buildLabel?: string
  onOpenMemory?: () => void
}

const CATEGORY_ICONS: Record<string, LucideIcon> = {
  boxes: Boxes,
  descriptive: ChartColumn,
  survey: ClipboardList,
  composite: Gauge,
  difference: Sigma,
  correlation: ChartScatter,
  forecast: TrendingUp,
  stats: SquareFunction,
  econometrics: Landmark,
  medical: Stethoscope,
  classify: Tags,
  regress: ChartSpline,
  optimization: Target,
  visualization: ChartBar,
  market: Store,
  signal: Radio
}

const ENTRY_BY_ID = new Map(CATALOG.map((entry) => [entry.id, entry]))

function text(value: I18n, locale: string): string {
  return value[locale as 'zh' | 'en'] || value.zh
}

export function Sidebar({
  datasets,
  activeId,
  onSelect,
  onNew,
  onDemo,
  onConnectDb,
  onDelete,
  onPickModel,
  toolCount,
  demoBusy,
  buildLabel,
  onOpenMemory
}: Props) {
  const { t, i18n } = useTranslation()
  const lang = i18n.language === 'en' ? 'en' : 'zh'
  const [openCategory, setOpenCategory] = useState<string | null>('data')

  return (
    <aside className="flex w-[248px] shrink-0 flex-col border-r border-line/80 bg-canvas/60 print:hidden">
      <div className="flex items-center justify-between px-4 pb-2 pt-4">
        <span className="text-[11px] font-medium uppercase tracking-[0.14em] text-muted">
          {t('nav.datasets')}
        </span>
        <button
          onClick={onNew}
          className="grid h-7 w-7 place-items-center rounded-full border border-line bg-surface text-muted transition hover:text-ink"
          title={t('nav.newDataset')}
        >
          <Plus size={14} />
        </button>
      </div>

      <div className="scroll-thin min-h-0 flex-1 overflow-y-auto px-2.5 pb-3">
        {datasets.length === 0 ? (
          <div className="mx-2 mt-2 rounded-2xl border border-dashed border-line bg-surface/60 px-3 py-4 text-center">
            <Database size={18} className="mx-auto text-muted/70" />
            <p className="mt-2 text-[11.5px] leading-relaxed text-muted">
              {t('empty.upload')}
            </p>
          </div>
        ) : (
          <div className="space-y-1">
            {datasets.map((dataset) => {
              const active = dataset.id === activeId
              return (
                <div
                  key={dataset.id}
                  className={cx(
                    'group relative flex w-full items-start gap-2.5 rounded-2xl px-3 py-2.5 text-left transition',
                    active
                      ? 'bg-surface shadow-[0_1px_2px_rgba(24,28,40,0.04)] ring-1 ring-line'
                      : 'hover:bg-surface/70'
                  )}
                >
                  <button
                    onClick={() => onSelect(dataset.id)}
                    className="flex min-w-0 flex-1 items-start gap-2.5 text-left"
                  >
                    <span
                      className={cx(
                        'mt-0.5 grid h-7 w-7 shrink-0 place-items-center rounded-xl',
                        active ? 'bg-accent-soft text-accent-deep' : 'bg-canvas-deep text-muted'
                      )}
                    >
                      <Database size={13} />
                    </span>
                    <span className="min-w-0 flex-1">
                      <span
                        className={cx(
                          'block truncate text-[12.5px] font-medium',
                          active ? 'text-ink' : 'text-ink-soft'
                        )}
                      >
                        {dataset.name}
                      </span>
                      <span className="mt-0.5 block text-[10.5px] text-muted">
                        {nf(dataset.rows)} × {dataset.cols} · {dataset.size_mb} MB
                      </span>
                    </span>
                  </button>
                  <button
                    onClick={(event) => {
                      event.stopPropagation()
                      onDelete(dataset.id)
                    }}
                    className="absolute right-2 top-2 hidden h-6 w-6 place-items-center rounded-full text-muted hover:bg-blush-soft hover:text-[#B24B6D] group-hover:grid"
                    title={t('common.delete')}
                  >
                    <Trash2 size={12} />
                  </button>
                </div>
              )
            })}
          </div>
        )}

        <button
          onClick={onDemo}
          disabled={demoBusy}
          className="mt-2 flex w-full items-center gap-2 rounded-2xl border border-dashed border-[#D8E2F6] bg-accent-soft/50 px-3 py-2.5 text-left text-[11.5px] text-accent-deep transition hover:bg-accent-soft disabled:opacity-60"
        >
          <Sparkles size={14} />
          <span className="flex-1">{t('nav.demo')}</span>
        </button>

        <button
          onClick={onConnectDb}
          className="mt-1.5 flex w-full items-center gap-2 rounded-2xl border border-line bg-surface/70 px-3 py-2.5 text-left text-[11.5px] text-muted transition hover:border-[#D9E3F8] hover:text-ink"
        >
          <Database size={14} />
          <span className="flex-1">{t('nav.connectDb')}</span>
        </button>

        <div className="mt-4 border-t border-line/70 pt-3">
          <div className="flex items-center justify-between px-1.5">
            <span className="text-[10px] font-medium uppercase tracking-[0.14em] text-muted">
              {t('nav.analysisTools')}
            </span>
            <span className="rounded-full bg-canvas-deep px-1.5 py-0.5 text-[9px] text-muted">
              {ANALYSIS_MENU.length}
            </span>
          </div>
          <p className="mt-1 px-1.5 text-[9.5px] leading-relaxed text-muted/80">
            {t('nav.analysisHint')}
          </p>

          <div className="mt-2 space-y-0.5">
            {ANALYSIS_MENU.map((category) => {
              const Icon = CATEGORY_ICONS[category.icon] || Boxes
              const open = openCategory === category.id
              const entries = category.entries
                .map((id) => ENTRY_BY_ID.get(id))
                .filter((entry): entry is CatalogEntry => Boolean(entry))
              return (
                <div key={category.id}>
                  <button
                    onClick={() => setOpenCategory(open ? null : category.id)}
                    className={cx(
                      'flex w-full items-center gap-2 rounded-xl px-2 py-1.5 text-left transition',
                      open
                        ? 'bg-surface text-ink shadow-sm ring-1 ring-line'
                        : 'text-ink-soft hover:bg-surface/60'
                    )}
                  >
                    <span
                      className={cx(
                        'grid h-6 w-6 shrink-0 place-items-center rounded-lg transition',
                        open ? 'bg-accent-soft text-accent-deep' : 'bg-canvas-deep text-muted'
                      )}
                    >
                      <Icon size={13} />
                    </span>
                    <span className="min-w-0 flex-1 truncate text-[11.5px]">
                      {text(category.label, lang)}
                    </span>
                    <ChevronRight
                      size={12}
                      className={cx(
                        'shrink-0 text-muted/60 transition-transform',
                        open && 'rotate-90'
                      )}
                    />
                  </button>

                  {open && (
                    <div className="ml-3 mt-0.5 space-y-0.5 border-l border-line/80 pl-2.5">
                      {entries.map((entry) => (
                        <button
                          key={`${category.id}-${entry.id}`}
                          onClick={() => onPickModel(entry)}
                          disabled={!activeId}
                          className="flex w-full items-center gap-1.5 rounded-lg px-2 py-1.5 text-left text-[10.5px] text-muted transition hover:bg-surface hover:text-ink disabled:cursor-not-allowed disabled:opacity-45"
                        >
                          <span className="h-1 w-1 shrink-0 rounded-full bg-muted/40" />
                          <span className="min-w-0 flex-1 truncate">
                            {text(entry.title, lang)}
                          </span>
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              )
            })}
          </div>
        </div>
      </div>

      <div className="space-y-1.5 border-t border-line/80 px-4 py-3 text-[10.5px] text-muted">
        <div className="flex items-center gap-1.5">
          <ShieldCheck size={12} className="text-mint" />
          {t('nav.privacy')}
        </div>
        <div className="flex items-center gap-1.5">
          <Wrench size={12} />
          {t('nav.tools', { n: toolCount })}
        </div>
        {onOpenMemory && (
          <button
            onClick={onOpenMemory}
            disabled={!activeId}
            className="flex w-full items-center gap-1.5 rounded-lg px-1 py-1 text-left transition hover:bg-surface hover:text-ink disabled:cursor-not-allowed disabled:opacity-45"
          >
            <Brain size={12} className="text-accent" />
            {t('nav.memory')}
          </button>
        )}
        {buildLabel && (
          <div className="truncate font-mono text-[9.5px] text-muted/80" title={buildLabel}>
            {buildLabel}
          </div>
        )}
      </div>
    </aside>
  )
}
