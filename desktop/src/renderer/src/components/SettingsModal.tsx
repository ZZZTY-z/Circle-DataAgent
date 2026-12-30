import { useEffect, useState, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { Check, Loader2, PlugZap, Wrench } from 'lucide-react'
import { api } from '../api'
import type { PrivacyLevel, Settings } from '../types'
import { Modal } from './Modal'

interface Props {
  open: boolean
  onClose: () => void
  onSaved: (settings: Settings) => void
}

interface Form {
  base_url: string
  model: string
  api_key: string
  temperature: number
  privacy_level: PrivacyLevel
  locale: string
}

const PRIVACY_LEVELS: PrivacyLevel[] = ['L0', 'L1', 'L2']

function asPrivacyLevel(value: string): PrivacyLevel {
  return value === 'L1' || value === 'L2' ? value : 'L0'
}

const EMPTY: Form = {
  base_url: '',
  model: '',
  api_key: '',
  temperature: 0.2,
  privacy_level: 'L0',
  locale: 'zh'
}

export function SettingsModal({ open, onClose, onSaved }: Props) {
  const { t } = useTranslation()
  const [form, setForm] = useState<Form>(EMPTY)
  const [hasKey, setHasKey] = useState(false)
  const [storage, setStorage] = useState('')
  const [toolCount, setToolCount] = useState(0)
  const [saving, setSaving] = useState(false)
  const [saved, setSaved] = useState(false)
  const [testing, setTesting] = useState(false)
  const [testResult, setTestResult] = useState<{
    ok: boolean
    reply?: string
    error?: string
    model?: string
  } | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!open) return
    setSaved(false)
    setError(null)
    setTestResult(null)
    api
      .settings()
      .then((settings) => {
        setForm({
          base_url: settings.base_url,
          model: settings.model,
          api_key: '',
          temperature: settings.temperature,
          privacy_level: asPrivacyLevel(settings.privacy_level),
          locale: settings.locale
        })
        setHasKey(settings.has_api_key)
        setStorage(settings.storage_dir)
      })
      .catch((err: Error) => setError(err.message))
    api
      .tools()
      .then((result) => setToolCount(result.count))
      .catch(() => undefined)
  }, [open])

  const save = async () => {
    setSaving(true)
    setError(null)
    try {
      const payload: Record<string, unknown> = {
        base_url: form.base_url,
        model: form.model,
        temperature: Number(form.temperature),
        privacy_level: form.privacy_level,
        locale: form.locale
      }
      if (form.api_key.trim()) payload.api_key = form.api_key.trim()
      const updated = await api.updateSettings(payload)
      setHasKey(updated.has_api_key)
      setForm((current) => ({ ...current, api_key: '' }))
      setSaved(true)
      onSaved(updated)
      window.setTimeout(() => setSaved(false), 2200)
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setSaving(false)
    }
  }

  const test = async () => {
    setTesting(true)
    setTestResult(null)
    try {
      const payload: Record<string, unknown> = {
        base_url: form.base_url,
        model: form.model
      }
      if (form.api_key.trim()) payload.api_key = form.api_key.trim()
      const result = await api.testSettings(payload)
      setTestResult(result)
    } catch (err) {
      setTestResult({ ok: false, error: (err as Error).message })
    } finally {
      setTesting(false)
    }
  }

  return (
    <Modal
      open={open}
      onClose={onClose}
      width="max-w-[620px]"
      title={t('settings.title')}
    >
      <div className="space-y-4 px-6 py-5">
        <p className="-mt-1 text-[11.5px] leading-relaxed text-muted">{t('settings.desc')}</p>

        <Field label={t('settings.baseUrl')}>
          <input
            value={form.base_url}
            onChange={(event) => setForm({ ...form, base_url: event.target.value })}
            placeholder="https://api.deepseek.com/v1"
            className="input"
          />
        </Field>

        <div className="grid grid-cols-2 gap-3">
          <Field label={t('settings.model')}>
            <input
              value={form.model}
              onChange={(event) => setForm({ ...form, model: event.target.value })}
              placeholder="deepseek-chat"
              className="input"
            />
          </Field>
          <Field label={t('settings.temperature')}>
            <div className="flex h-[38px] items-center gap-3 rounded-xl border border-line bg-canvas/50 px-3">
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={form.temperature}
                onChange={(event) =>
                  setForm({ ...form, temperature: Number(event.target.value) })
                }
                className="h-1 flex-1 accent-[#5B8DEF]"
              />
              <span className="w-8 text-right text-[11.5px] tabular-nums text-ink-soft">
                {form.temperature.toFixed(2)}
              </span>
            </div>
          </Field>
        </div>

        <Field
          label={t('settings.apiKey')}
          hint={hasKey ? t('settings.apiKeyHint') : undefined}
        >
          <input
            type="password"
            value={form.api_key}
            onChange={(event) => setForm({ ...form, api_key: event.target.value })}
            placeholder={hasKey ? '••••••••••••' : 'sk-...'}
            className="input"
          />
        </Field>

        <div className="grid grid-cols-2 gap-3">
          <Field label={t('settings.language')}>
            <select
              value={form.locale}
              onChange={(event) => setForm({ ...form, locale: event.target.value })}
              className="input"
            >
              <option value="zh">中文</option>
              <option value="en">English</option>
            </select>
          </Field>
          <Field label={t('settings.privacy')}>
            <select
              value={form.privacy_level}
              onChange={(event) =>
                setForm({ ...form, privacy_level: asPrivacyLevel(event.target.value) })
              }
              className="input"
            >
              {PRIVACY_LEVELS.map((level) => (
                <option key={level} value={level}>
                  {t(`privacy.${level}`)}
                </option>
              ))}
            </select>
          </Field>
        </div>

        <p className="rounded-xl border border-line bg-surface px-3 py-2 text-[10.5px] leading-relaxed text-muted">
          {t('privacy.levelsNote')}
        </p>

        <div className="flex items-center gap-2 rounded-xl bg-canvas/70 px-3 py-2 text-[10.5px] text-muted">
          <Wrench size={12} />
          {t('settings.toolsDesc', { n: toolCount })}
          {storage && <span className="ml-auto truncate text-[9.5px] text-muted/70">{storage}</span>}
        </div>

        {error && (
          <p className="rounded-xl bg-blush-soft px-3 py-2 text-[11px] text-[#B24B6D]">{error}</p>
        )}

        {testResult && (
          <p
            className={
              testResult.ok
                ? 'rounded-xl bg-mint-soft px-3 py-2 text-[11px] text-[#1E8C7A]'
                : 'rounded-xl bg-blush-soft px-3 py-2 text-[11px] leading-relaxed text-[#B24B6D]'
            }
          >
            {testResult.ok
              ? t('settings.testOk', { model: testResult.model || form.model })
              : `${t('settings.testFail')}: ${testResult.error}`}
          </p>
        )}

        <div className="flex items-center justify-end gap-2 pt-1">
          <button
            onClick={test}
            disabled={testing}
            className="flex items-center gap-1.5 rounded-full border border-line px-4 py-2 text-[12px] text-ink-soft transition hover:border-[#CFDDF8] disabled:opacity-60"
          >
            {testing ? <Loader2 size={13} className="animate-spin" /> : <PlugZap size={13} />}
            {testing ? t('settings.testing') : t('settings.test')}
          </button>
          <button
            onClick={onClose}
            className="rounded-full px-4 py-2 text-[12px] text-muted transition hover:bg-canvas-deep hover:text-ink"
          >
            {t('settings.cancel')}
          </button>
          <button
            onClick={save}
            disabled={saving}
            className="flex items-center gap-1.5 rounded-full bg-ink px-5 py-2 text-[12px] font-medium text-white transition hover:bg-ink-soft disabled:opacity-60"
          >
            {saving ? (
              <Loader2 size={13} className="animate-spin" />
            ) : saved ? (
              <Check size={13} />
            ) : null}
            {saving ? t('settings.saving') : saved ? t('settings.saved') : t('settings.save')}
          </button>
        </div>
      </div>

      <style>{`
        .input {
          width: 100%;
          height: 38px;
          border-radius: 12px;
          border: 1px solid var(--color-line);
          background: rgba(246,245,242,0.5);
          padding: 0 12px;
          font-size: 12.5px;
          color: var(--color-ink);
          outline: none;
          transition: border-color 150ms ease, box-shadow 150ms ease;
        }
        .input:focus {
          border-color: #cfddf8;
          box-shadow: 0 0 0 3px rgba(91,141,239,0.12);
        }
      `}</style>
    </Modal>
  )
}

function Field({
  label,
  hint,
  children
}: {
  label: string
  hint?: string
  children: ReactNode
}) {
  return (
    <label className="block">
      <span className="mb-1.5 flex items-baseline gap-2">
        <span className="text-[11px] font-medium text-ink-soft">{label}</span>
        {hint && <span className="text-[9.5px] text-muted">{hint}</span>}
      </span>
      {children}
    </label>
  )
}
