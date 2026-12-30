import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import {
  ChartColumn,
  Database,
  FileWarning,
  Lock,
  ShieldCheck,
  Sparkles,
  Table2
} from 'lucide-react'
import type { Artifact, AuditEntry, PrivacyLevel, Profile, Usage } from '../types'
import { cx, nf, qualityTone, tr, typeTone } from '../lib/utils'
import { AnalysisPanel } from './AnalysisPanel'
import { SemanticProfilePanel } from './SemanticProfilePanel'
import type { CatalogEntry } from '../lib/modelCatalog'

interface Props {
  profile: Profile | null
  insights: { zh: string[]; en: string[] } | null
  artifacts: Artifact[]
  locale: string
  privacyLevel: PrivacyLevel
  onPrivacyChange: (level: PrivacyLevel) => void
  usage: Usage | null
  audit: AuditEntry[]
  onExpandArtifact: (artifact: Artifact) => void
  onPickModel: (entry: CatalogEntry) => void
}

type Tab = 'overview' | 'analysis' | 'charts' | 'semantics' | 'privacy'

const LEVELS: { key: PrivacyLevel; label: string; desc: string }[] = [
  { key: 'L0', label: 'privacy.L0', desc: 'privacy.L0Desc' },
  { key: 'L1', label: 'privacy.L1', desc: 'privacy.L1Desc' },
  { key: 'L2', label: 'privacy.L2', desc: 'privacy.L2Desc' }
]

export function RightPanel({
  profile,
  insights,
  artifacts,
  locale,
  privacyLevel,
  onPrivacyChange,
  usage,
  audit,
  onExpandArtifact,
  onPickModel
}: Props) {
  const { t } = useTranslation()
  const [tab, setTab] = useState<Tab>('overview')
  const [mounted, setMounted] = useState(false)

  useEffect(() => setMounted(true), [])

  if (!profile) {
    return (
      <aside className="hidden w-[318px] shrink-0 border-l border-line/80 bg-canvas/40 xl:flex print:hidden" />
    )
  }

  const missingCells = profile.columns.reduce(
    (total, column) => total + column.missing * profile.rows,
    0
  )
  const tone = qualityTone(profile.quality_score)
  const bullets = insights ? insights[locale as 'zh' | 'en'] || insights.zh : []

  return (
    <aside className="hidden w-[318px] shrink-0 flex-col border-l border-line/80 bg-canvas/40 xl:flex print:hidden">
      <div className="flex items-center gap-2 px-4 pb-2.5 pt-4">
        <span className="text-[11px] font-medium uppercase tracking-[0.14em] text-muted">
          {t('panel.title')}
        </span>
      </div>

      <div className="mx-4 mb-3 flex rounded-full bg-canvas-deep/80 p-0.5">
        {(
          [
            ['overview', t('panel.overview')],
            ['analysis', t('panel.analysis')],
            ['charts', t('panel.charts')],
            ['semantics', locale === 'en' ? 'Semantics' : '语义'],
            ['privacy', t('panel.privacy')]
          ] as [Tab, string][]
        ).map(([key, label]) => (
          <button
            key={key}
            onClick={() => setTab(key)}
            className={cx(
              'flex-1 rounded-full px-1 py-1.5 text-[10.5px] font-medium transition',
              tab === key ? 'bg-surface text-ink shadow-sm' : 'text-muted hover:text-ink-soft'
            )}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="scroll-thin min-h-0 flex-1 overflow-y-auto px-4 pb-5">
        {tab === 'overview' && (
          <div className="space-y-4">
            <div className="rounded-3xl border border-line bg-surface p-3.5">
              <div className="flex items-center gap-3">
                <div
                  className="relative h-12 w-12 shrink-0 rounded-full"
                  style={{
                    background: `conic-gradient(#5B8DEF ${profile.quality_score * 3.6}deg, #ECE9E2 0deg)`
                  }}
                >
                  <div className="absolute inset-[4px] grid place-items-center rounded-full bg-surface text-[11px] font-semibold text-ink">
                    {profile.quality_score}
                  </div>
                </div>
                <div className="min-w-0">
                  <p className="truncate text-[12.5px] font-medium text-ink">{profile.name}</p>
                  <span
                    className={cx(
                      'mt-1 inline-flex rounded-full px-1.5 py-0.5 text-[10px] font-medium',
                      tone.className
                    )}
                  >
                    {t(tone.labelKey)}
                  </span>
                </div>
              </div>

              <div className="mt-3 grid grid-cols-2 gap-2">
                <Stat label={t('panel.rows')} value={nf(profile.rows)} />
                <Stat label={t('panel.cols')} value={nf(profile.cols)} />
                <Stat label={t('panel.duplicates')} value={nf(profile.duplicate_rows)} />
                <Stat label={t('panel.memory')} value={`${profile.memory_mb} MB`} />
              </div>
              <p className="mt-2 text-[10px] text-muted">
                {t('panel.missing')}: {nf(Math.round(missingCells))}
              </p>
            </div>

            {profile.issues.length > 0 && (
              <section>
                <h3 className="mb-1.5 flex items-center gap-1.5 text-[11px] font-medium text-muted">
                  <FileWarning size={12} />
                  {t('panel.issues')}
                </h3>
                <div className="flex flex-wrap gap-1.5">
                  {profile.issues.slice(0, 8).map((issue, index) => (
                    <span
                      key={index}
                      className={cx(
                        'rounded-full px-2 py-0.5 text-[10px]',
                        issue.severity === 'warn'
                          ? 'bg-peach-soft text-[#B4722F]'
                          : 'bg-canvas-deep text-muted'
                      )}
                    >
                      {t(`issue.${issue.code}`, issue.code)}
                      {issue.column ? ` · ${issue.column}` : ''}
                    </span>
                  ))}
                </div>
              </section>
            )}

            {mounted && bullets.length > 0 && (
              <section>
                <h3 className="mb-1.5 flex items-center gap-1.5 text-[11px] font-medium text-muted">
                  <Sparkles size={12} />
                  {t('chat.proposals')}
                </h3>
                <ul className="space-y-1.5">
                  {bullets.slice(0, 4).map((bullet, index) => (
                    <li
                      key={index}
                      className="flex gap-2 text-[11px] leading-relaxed text-ink-soft"
                    >
                      <span className="mt-[7px] h-1 w-1 shrink-0 rounded-full bg-accent/60" />
                      <span>{bullet}</span>
                    </li>
                  ))}
                </ul>
              </section>
            )}

            <section>
              <h3 className="mb-1.5 flex items-center gap-1.5 text-[11px] font-medium text-muted">
                <Database size={12} />
                {t('panel.columns')}
                <span className="text-muted/60">{profile.columns.length}</span>
              </h3>
              <div className="rounded-2xl border border-line bg-surface px-3 py-1">
                {profile.columns.map((column) => (
                  <div
                    key={column.name}
                    className="flex items-center gap-2 border-b border-line/60 py-1.5 last:border-0"
                  >
                    <span
                      className={cx(
                        'shrink-0 rounded px-1 py-0.5 text-[9px] font-medium',
                        typeTone(column.dtype)
                      )}
                    >
                      {t(`type.${column.dtype}`, column.dtype)}
                    </span>
                    <span className="min-w-0 flex-1 truncate text-[11px] text-ink-soft">
                      {column.name}
                    </span>
                    {column.is_pii && (
                      <span role="img" aria-label={t('panel.hiddenColumn')} title={t('panel.hiddenColumn')}>
                        <Lock size={10} className="shrink-0 text-muted" />
                      </span>
                    )}
                    <span className="w-8 shrink-0 text-right text-[9.5px] tabular-nums text-muted">
                      {Math.round(column.missing * 100)}%
                    </span>
                  </div>
                ))}
              </div>
            </section>
          </div>
        )}

        {tab === 'analysis' && (
          <AnalysisPanel profile={profile} locale={locale} onPick={onPickModel} />
        )}

        {tab === 'semantics' && (
          <SemanticProfilePanel datasetId={profile.dataset_id} locale={locale} />
        )}

        {tab === 'charts' && (
          <div className="space-y-2">
            {artifacts.length === 0 ? (
              <div className="rounded-3xl border border-dashed border-line bg-surface/60 px-4 py-10 text-center">
                <ChartColumn size={20} className="mx-auto text-muted/60" />
                <p className="mt-2 text-[11.5px] leading-relaxed text-muted">
                  {t('panel.noCharts')}
                </p>
              </div>
            ) : (
              artifacts.map((artifact) => (
                <button
                  key={artifact.id}
                  onClick={() => onExpandArtifact(artifact)}
                  className="flex w-full items-center gap-2.5 rounded-2xl border border-line bg-surface px-3 py-2.5 text-left transition hover:border-[#D9E3F8]"
                >
                  <span className="grid h-8 w-8 shrink-0 place-items-center rounded-xl bg-canvas-deep text-muted">
                    {artifact.kind === 'chart' ? <ChartColumn size={14} /> : <Table2 size={14} />}
                  </span>
                  <span className="min-w-0 flex-1">
                    <span className="block truncate text-[11.5px] font-medium text-ink">
                      {tr(artifact.title, locale)}
                    </span>
                    <span className="text-[10px] text-muted">
                      {artifact.kind === 'chart' ? 'chart' : 'table'} ·{' '}
                      {new Date(artifact.created_at).toLocaleTimeString([], {
                        hour: '2-digit',
                        minute: '2-digit'
                      })}
                    </span>
                  </span>
                </button>
              ))
            )}
          </div>
        )}

        {tab === 'privacy' && (
          <div className="space-y-4">
            <div className="space-y-2">
              {LEVELS.map((level) => (
                <button
                  key={level.key}
                  onClick={() => onPrivacyChange(level.key)}
                  className={cx(
                    'w-full rounded-2xl border px-3 py-2.5 text-left transition',
                    privacyLevel === level.key
                      ? 'border-[#CFDDF8] bg-accent-soft/60'
                      : 'border-line bg-surface hover:border-[#DCE4F2]'
                  )}
                >
                  <div className="flex items-center gap-1.5">
                    <span
                      className={cx(
                        'h-1.5 w-1.5 rounded-full',
                        privacyLevel === level.key ? 'bg-accent' : 'bg-line'
                      )}
                    />
                    <span className="text-[11.5px] font-medium text-ink">{t(level.label)}</span>
                  </div>
                  <p className="mt-0.5 pl-3 text-[10px] leading-relaxed text-muted">
                    {t(level.desc)}
                  </p>
                </button>
              ))}
            </div>

            <p className="rounded-2xl border border-line bg-surface px-3 py-2 text-[10px] leading-relaxed text-muted">
              {t('privacy.levelsNote')}
            </p>

            <div className="rounded-2xl border border-line bg-surface p-3">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-muted">{t('panel.sentTokens')}</span>
                <span className="font-medium tabular-nums text-ink">
                  {usage
                    ? `${usage.actual ? '' : '~'}${nf(usage.total_tokens || usage.estimated_tokens)} tokens`
                    : '—'}
                </span>
              </div>
              {usage && (
                <div className="mt-1 flex items-center justify-between text-[10px] text-muted">
                  <span>{t('panel.llmCalls', { n: usage.llm_calls || usage.calls })}</span>
                  <span>
                    {usage.actual
                      ? t('panel.promptCompletion', {
                          input: nf(usage.input_tokens),
                          output: nf(usage.output_tokens)
                        })
                      : `${nf(usage.chars)} chars`}
                  </span>
                </div>
              )}
            </div>

            <section>
              <h3 className="mb-1.5 flex items-center gap-1.5 text-[11px] font-medium text-muted">
                <ShieldCheck size={12} />
                {t('panel.audit')}
              </h3>
              {audit.length === 0 ? (
                <p className="text-[10.5px] text-muted">{t('panel.auditEmpty')}</p>
              ) : (
                <div className="scroll-thin max-h-64 space-y-1 overflow-y-auto pr-1">
                  {audit.map((entry, index) => (
                    <div
                      key={index}
                      className="flex items-center gap-2 rounded-lg bg-surface px-2 py-1.5 text-[10px]"
                    >
                      <span className="tabular-nums text-muted">
                        {new Date(entry.ts).toLocaleTimeString([], {
                          hour: '2-digit',
                          minute: '2-digit'
                        })}
                      </span>
                      <span className="min-w-0 flex-1 truncate text-ink-soft">
                        {entry.tool || entry.kind}
                      </span>
                      <span className="tabular-nums text-muted">{entry.tokens}t</span>
                    </div>
                  ))}
                </div>
              )}
              <p className="mt-2 text-[9.5px] leading-relaxed text-muted/80">
                {t('panel.privacyNote')}
              </p>
            </section>
          </div>
        )}
      </div>
    </aside>
  )
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl bg-canvas/70 px-2 py-1.5">
      <p className="text-[9.5px] text-muted">{label}</p>
      <p className="mt-0.5 truncate text-[12px] font-medium tabular-nums text-ink">{value}</p>
    </div>
  )
}
