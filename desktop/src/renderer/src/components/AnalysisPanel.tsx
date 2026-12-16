import { useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { ArrowUpRight, Search } from 'lucide-react'
import type { Profile } from '../types'
import {
  CATALOG,
  CATEGORY_LABELS,
  type CatalogEntry,
  type I18n
} from '../lib/modelCatalog'

interface Props {
  profile: Profile
  locale: string
  onPick: (entry: CatalogEntry) => void
}

function text(value: I18n, locale: string): string {
  return value[locale as 'zh' | 'en'] || value.zh
}

const ORDER: CatalogEntry['category'][] = [
  'linear',
  'nonlinear',
  'timeseries',
  'unsupervised',
  'chart'
]

export function AnalysisPanel({ profile, locale, onPick }: Props) {
  const { t } = useTranslation()
  const [query, setQuery] = useState('')

  const groups = useMemo(() => {
    const needle = query.trim().toLowerCase()
    const filtered = CATALOG.filter((entry) => {
      if (entry.menuOnly) return false
      if (!needle) return true
      const haystack = [
        text(entry.title, 'zh'),
        text(entry.title, 'en'),
        text(entry.description, 'zh'),
        text(entry.description, 'en')
      ]
        .join(' ')
        .toLowerCase()
      return haystack.includes(needle)
    })
    return ORDER.map((category) => ({
      category,
      entries: filtered.filter((entry) => entry.category === category)
    })).filter((group) => group.entries.length > 0)
  }, [query])

  return (
    <div className="space-y-3">
      <div className="relative">
        <Search
          size={13}
          className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-muted"
        />
        <input
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder={t('analysis.search')}
          className="w-full rounded-xl border border-line bg-surface py-2 pl-8 pr-3 text-[11.5px] text-ink outline-none transition focus:border-[#CFDDF8]"
        />
      </div>

      {groups.length === 0 && (
        <p className="rounded-2xl border border-dashed border-line bg-surface/60 px-3 py-6 text-center text-[11px] text-muted">
          {t('analysis.empty')}
        </p>
      )}

      {groups.map((group) => (
        <section key={group.category}>
          <div className="mb-1.5 flex items-center justify-between px-0.5">
            <h3 className="text-[10.5px] font-medium uppercase tracking-[0.12em] text-muted">
              {text(CATEGORY_LABELS[group.category], locale)}
            </h3>
            <span className="text-[9.5px] text-muted/70">{group.entries.length}</span>
          </div>
          <div className="space-y-1">
            {group.entries.map((entry) => (
              <button
                key={entry.id}
                onClick={() => onPick(entry)}
                className="group flex w-full items-start gap-2 rounded-2xl border border-line bg-surface px-3 py-2.5 text-left transition hover:border-[#D9E3F8] hover:bg-[#FCFDFF]"
              >
                <span className="min-w-0 flex-1">
                  <span className="block truncate text-[11.5px] font-medium text-ink">
                    {text(entry.title, locale)}
                  </span>
                  <span className="mt-0.5 line-clamp-2 block text-[10px] leading-relaxed text-muted">
                    {text(entry.description, locale)}
                  </span>
                </span>
                <span className="mt-0.5 grid h-6 w-6 shrink-0 place-items-center rounded-full bg-canvas-deep text-muted transition group-hover:bg-accent group-hover:text-white">
                  <ArrowUpRight size={12} />
                </span>
              </button>
            ))}
          </div>
        </section>
      ))}

      <p className="px-1 pt-1 text-[9.5px] leading-relaxed text-muted/80">
        {t('analysis.footer', { rows: profile.rows.toLocaleString() })}
      </p>
    </div>
  )
}
