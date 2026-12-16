import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Database, Loader2 } from 'lucide-react'
import { api } from '../api'
import type { Dataset } from '../types'
import { Modal } from './Modal'

interface Props {
  open: boolean
  onClose: () => void
  onImported: (dataset: Dataset) => void
}

const PRESETS = [
  { label: 'SQLite', url: 'sqlite:///C:/path/to/database.db' },
  { label: 'PostgreSQL', url: 'postgresql+psycopg://user:password@localhost:5432/dbname' },
  { label: 'MySQL', url: 'mysql+pymysql://user:password@localhost:3306/dbname' }
]

const inputClass =
  'w-full rounded-xl border border-line bg-canvas/50 px-3 py-2 text-[12.5px] text-ink outline-none transition focus:border-[#CFDDF8] focus:shadow-[0_0_0_3px_rgba(91,141,239,0.12)]'

export function DbImportModal({ open, onClose, onImported }: Props) {
  const { t } = useTranslation()
  const [url, setUrl] = useState(PRESETS[0].url)
  const [query, setQuery] = useState('SELECT * FROM table_name LIMIT 100000')
  const [name, setName] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (open) {
      setError(null)
      setBusy(false)
    }
  }, [open])

  const submit = async () => {
    if (!url.trim() || !query.trim() || busy) return
    setBusy(true)
    setError(null)
    try {
      const result = await api.importDb({
        url: url.trim(),
        query: query.trim(),
        name: name.trim() || undefined
      })
      onImported(result.dataset)
      onClose()
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <Modal open={open} onClose={onClose} width="max-w-[640px]" title={t('db.title')}>
      <div className="space-y-3.5 px-6 py-5">
        <p className="-mt-1 text-[11.5px] leading-relaxed text-muted">{t('db.hint')}</p>

        <div className="flex flex-wrap gap-1.5">
          {PRESETS.map((preset) => (
            <button
              key={preset.label}
              onClick={() => setUrl(preset.url)}
              className="rounded-full border border-line bg-canvas/60 px-2.5 py-1 text-[10.5px] text-muted transition hover:text-ink"
            >
              {preset.label}
            </button>
          ))}
        </div>

        <label className="block">
          <span className="mb-1.5 block text-[11px] font-medium text-ink-soft">{t('db.url')}</span>
          <input
            value={url}
            onChange={(event) => setUrl(event.target.value)}
            spellCheck={false}
            className={`${inputClass} font-mono`}
          />
        </label>

        <label className="block">
          <span className="mb-1.5 block text-[11px] font-medium text-ink-soft">{t('db.query')}</span>
          <textarea
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            rows={5}
            spellCheck={false}
            className={`${inputClass} resize-y font-mono leading-relaxed`}
          />
        </label>

        <label className="block">
          <span className="mb-1.5 block text-[11px] font-medium text-ink-soft">{t('db.name')}</span>
          <input
            value={name}
            onChange={(event) => setName(event.target.value)}
            placeholder={t('db.namePlaceholder')}
            className={inputClass}
          />
        </label>

        <div className="flex items-start gap-2 rounded-xl bg-canvas/70 px-3 py-2 text-[10.5px] leading-relaxed text-muted">
          <Database size={13} className="mt-0.5 shrink-0" />
          <span>{t('db.privacy')}</span>
        </div>

        {error && (
          <p className="rounded-xl bg-blush-soft px-3 py-2 text-[11px] leading-relaxed text-[#B24B6D]">
            {error}
          </p>
        )}

        <div className="flex items-center justify-end gap-2 pt-1">
          <button
            onClick={onClose}
            className="rounded-full px-4 py-2 text-[12px] text-muted transition hover:bg-canvas-deep hover:text-ink"
          >
            {t('settings.cancel')}
          </button>
          <button
            onClick={submit}
            disabled={busy || !url.trim() || !query.trim()}
            className="flex items-center gap-1.5 rounded-full bg-ink px-5 py-2 text-[12px] font-medium text-white transition hover:bg-ink-soft disabled:opacity-50"
          >
            {busy && <Loader2 size={13} className="animate-spin" />}
            {busy ? t('db.importing') : t('db.import')}
          </button>
        </div>
      </div>
    </Modal>
  )
}
