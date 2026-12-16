import { useEffect, useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Loader2, Play } from 'lucide-react'
import type { Profile } from '../types'
import type { CatalogEntry, CatalogField, I18n } from '../lib/modelCatalog'
import { Modal } from './Modal'

interface Props {
  entry: CatalogEntry | null
  profile: Profile | null
  locale: string
  onClose: () => void
  onRun: (entry: CatalogEntry, values: Record<string, unknown>) => Promise<void>
}

const inputClass =
  'w-full rounded-xl border border-line bg-canvas/50 px-3 py-2 text-[12.5px] text-ink outline-none transition focus:border-[#CFDDF8] focus:shadow-[0_0_0_3px_rgba(91,141,239,0.12)]'

function text(value: I18n, locale: string): string {
  return value[locale as 'zh' | 'en'] || value.zh
}

const TYPE_LABEL: Record<string, I18n> = {
  numeric: { zh: '数值', en: 'numeric' },
  categorical: { zh: '分类', en: 'categorical' },
  datetime: { zh: '时间', en: 'datetime' },
  boolean: { zh: '布尔', en: 'boolean' },
  text: { zh: '文本', en: 'text' }
}

export function ModelRunnerModal({ entry, profile, locale, onClose, onRun }: Props) {
  const { t } = useTranslation()
  const [values, setValues] = useState<Record<string, unknown>>({})
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!entry || !profile) return
    setValues(entry.defaults(profile))
    setError(null)
    setBusy(false)
  }, [entry, profile])

  const columns = useMemo(() => {
    if (!profile) return []
    return profile.columns
  }, [profile])

  if (!entry || !profile) return null

  const missingRequired = entry.fields.some((field) => {
    if (field.optional) return false
    const value = values[field.key]
    return value === undefined || value === null || value === '' || (Array.isArray(value) && value.length === 0)
  })

  const run = async () => {
    if (missingRequired) return
    setBusy(true)
    setError(null)
    try {
      const cleaned: Record<string, unknown> = {}
      for (const field of entry.fields) {
        const value = values[field.key]
        if (value === undefined || value === null || value === '') continue
        if (Array.isArray(value) && value.length === 0) continue
        cleaned[field.key] = value
      }
      await onRun(entry, cleaned)
      onClose()
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  const recommendation = entry.recommendation?.(profile, values)

  return (
    <Modal open={Boolean(entry)} onClose={onClose} width="max-w-[660px]">
      <div className="border-b border-line px-6 py-5">
        <p className="text-[15px] font-semibold tracking-[-0.01em] text-ink">
          {text(entry.title, locale)}
        </p>
        <p className="mt-1 text-[11.5px] leading-relaxed text-muted">
          {text(entry.description, locale)}
        </p>
      </div>

      <div className="scroll-thin max-h-[62vh] space-y-4 overflow-y-auto px-6 py-5">
        {recommendation && (
          <div className="rounded-xl border border-[#DCE8FA] bg-accent-soft/50 px-3.5 py-2.5 text-[11px] leading-relaxed text-[#3E5F9C]">
            <span className="font-medium">{t('analysis.recommend')}：</span>
            {text(recommendation, locale)}
          </div>
        )}

        {entry.fields.map((field) => (
          <FieldControl
            key={field.key}
            field={field}
            value={values[field.key]}
            columns={columns}
            locale={locale}
            onChange={(value) => setValues((previous) => ({ ...previous, [field.key]: value }))}
          />
        ))}

        {error && (
          <p className="rounded-xl bg-blush-soft px-3 py-2 text-[11px] leading-relaxed text-[#B24B6D]">
            {error}
          </p>
        )}
      </div>

      <div className="flex items-center justify-between gap-3 border-t border-line px-6 py-4">
        <span className="text-[10px] text-muted">
          {missingRequired ? t('analysis.required') : `${profile.rows.toLocaleString()} rows`}
        </span>
        <div className="flex items-center gap-2">
          <button
            onClick={onClose}
            className="rounded-full px-4 py-2 text-[12px] text-muted transition hover:bg-canvas-deep hover:text-ink"
          >
            {t('settings.cancel')}
          </button>
          <button
            onClick={() => void run()}
            disabled={busy || missingRequired}
            className="flex items-center gap-1.5 rounded-full bg-ink px-5 py-2 text-[12px] font-medium text-white transition hover:bg-ink-soft disabled:opacity-45"
          >
            {busy ? <Loader2 size={13} className="animate-spin" /> : <Play size={13} />}
            {busy ? t('analysis.running') : t('analysis.run')}
          </button>
        </div>
      </div>
    </Modal>
  )
}

function FieldControl({
  field,
  value,
  columns,
  locale,
  onChange
}: {
  field: CatalogField
  value: unknown
  columns: Profile['columns']
  locale: string
  onChange: (value: unknown) => void
}) {
  const { t } = useTranslation()
  const options = useMemo(() => {
    if (field.kind !== 'column' && field.kind !== 'columns') return []
    const selectable = field.allowPii ? columns : columns.filter((column) => !column.is_pii)
    if (field.accept === 'numeric') return selectable.filter((c) => c.dtype === 'numeric')
    if (field.accept === 'categorical')
      return selectable.filter((c) => c.dtype === 'categorical' || c.dtype === 'boolean')
    if (field.accept === 'datetime') return selectable.filter((c) => c.dtype === 'datetime')
    return selectable
  }, [columns, field])

  const label = (
    <div className="mb-1.5 flex items-baseline gap-2">
      <span className="text-[11px] font-medium text-ink-soft">{text(field.label, locale)}</span>
      {field.optional && <span className="text-[9.5px] text-muted">{t('analysis.optional')}</span>}
    </div>
  )

  if (field.kind === 'column') {
    return (
      <label className="block">
        {label}
        <select
          value={typeof value === 'string' ? value : ''}
          onChange={(event) => onChange(event.target.value)}
          className={inputClass}
        >
          {field.optional && <option value="">{t('analysis.none')}</option>}
          {options.map((column) => (
            <option key={column.name} value={column.name}>
              {column.name} · {column.dtype}
            </option>
          ))}
        </select>
        {field.hint && <p className="mt-1 text-[10px] text-muted">{text(field.hint, locale)}</p>}
      </label>
    )
  }

  if (field.kind === 'columns') {
    const selected = Array.isArray(value) ? (value as string[]) : []
    return (
      <div>
        {label}
        <div className="scroll-thin max-h-44 rounded-xl border border-line bg-canvas/40 p-2">
          {options.map((column) => {
            const checked = selected.includes(column.name)
            return (
              <label
                key={column.name}
                className="flex cursor-pointer items-center gap-2 rounded-lg px-2 py-1.5 hover:bg-white"
              >
                <input
                  type="checkbox"
                  checked={checked}
                  onChange={() => {
                    const next = checked
                      ? selected.filter((name) => name !== column.name)
                      : [...selected, column.name]
                    onChange(next)
                  }}
                  className="h-3.5 w-3.5 accent-[#5B8DEF]"
                />
                <span className="min-w-0 flex-1 truncate text-[11.5px] text-ink-soft">
                  {column.name}
                </span>
                <span className="text-[9.5px] text-muted">{column.dtype}</span>
              </label>
            )
          })}
        </div>
        <p className="mt-1 text-[10px] text-muted">
          {t('analysis.selected', { n: selected.length })}
        </p>
      </div>
    )
  }

  if (field.kind === 'number') {
    return (
      <label className="block">
        {label}
        <input
          type="number"
          value={typeof value === 'number' ? value : ''}
          min={field.min}
          max={field.max}
          step={field.step}
          onChange={(event) => {
            const raw = event.target.value
            onChange(raw === '' ? undefined : Number(raw))
          }}
          className={inputClass}
        />
        {field.hint && <p className="mt-1 text-[10px] text-muted">{text(field.hint, locale)}</p>}
      </label>
    )
  }

  if (field.kind === 'boolean') {
    return (
      <label className="flex cursor-pointer items-center justify-between rounded-xl border border-line bg-canvas/40 px-3 py-2.5">
        <span className="text-[11.5px] text-ink-soft">{text(field.label, locale)}</span>
        <input
          type="checkbox"
          checked={Boolean(value)}
          onChange={(event) => onChange(event.target.checked)}
          className="h-4 w-4 accent-[#5B8DEF]"
        />
      </label>
    )
  }

  return (
    <label className="block">
      {label}
      <select
        value={typeof value === 'string' ? value : ''}
        onChange={(event) => onChange(event.target.value)}
        className={inputClass}
      >
        {(field.options || []).map((option) => (
          <option key={option.value} value={option.value}>
            {text(option.label, locale)}
          </option>
        ))}
      </select>
    </label>
  )
}
