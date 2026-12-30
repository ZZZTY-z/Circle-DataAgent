import { useEffect, useRef, useState } from 'react'
import { RefreshCw } from 'lucide-react'
import { api } from '../api'
import type { SemanticProfile, SemanticRevisionOperation } from '../types'

interface Props {
  datasetId: string
  locale: string
}

/** Local, versioned business definitions; inferred model guesses are labelled. */
export function SemanticProfilePanel({ datasetId, locale }: Props) {
  const zh = locale !== 'en'
  const [semantic, setSemantic] = useState<SemanticProfile | null>(null)
  const [drafts, setDrafts] = useState<Record<string, string>>({})
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const sequence = useRef(0)

  const load = async () => {
    const current = ++sequence.current
    setError('')
    try {
      const next = await api.semanticProfile(datasetId)
      if (current !== sequence.current) return
      setSemantic(next)
      setDrafts(Object.fromEntries(next.fields.map((field) => [field.name, field.meaning || ''])))
    } catch (reason) {
      if (current === sequence.current) setError((reason as Error).message)
    }
  }

  useEffect(() => {
    setSemantic(null)
    setDrafts({})
    void load()
    return () => {
      sequence.current += 1
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [datasetId])

  const revise = async (name: string, action: SemanticRevisionOperation['action']) => {
    if (!semantic || busy) return
    const operation: SemanticRevisionOperation = { action, name }
    if (action === 'confirm' || action === 'edit') {
      const meaning = (drafts[name] || '').trim()
      if (!meaning) return
      operation.meaning = meaning
      operation.role = semantic.fields.find((field) => field.name === name)?.role || 'feature'
    }
    setBusy(true)
    setError('')
    try {
      const next = await api.reviseSemanticProfile(datasetId, {
        expected_version: semantic.version,
        operations: [operation],
        reason: zh ? '界面中的用户确认' : 'Confirmed in local UI'
      })
      setSemantic(next)
      setDrafts(Object.fromEntries(next.fields.map((field) => [field.name, field.meaning || ''])))
    } catch (reason) {
      setError((reason as Error).message)
      // A stale version or another tab's update: read back, never overwrite.
      if (String((reason as { code?: string }).code || '').includes('profile_version_conflict')) {
        void load()
      }
    } finally {
      setBusy(false)
    }
  }

  if (!semantic) {
    return (
      <p className="text-[11px] text-muted">
        {error || (zh ? '正在读取本地语义档案…' : 'Loading local semantic profile…')}
      </p>
    )
  }

  const labels: Record<string, string> = {
    confirmed: zh ? '已确认' : 'Confirmed',
    inferred: zh ? '模型推断·待确认' : 'Inferred · unverified',
    unknown: zh ? '未知' : 'Unknown'
  }

  return (
    <div className="space-y-2.5">
      <div className="flex items-center justify-between gap-2">
        <p className="text-[10.5px] text-muted">
          {zh ? '本地版本' : 'Local version'} v{semantic.version} ·{' '}
          {zh ? '推断不会自动升格为事实' : 'Inferences never become facts automatically'}
        </p>
        <button
          type="button"
          onClick={() => void load()}
          title={zh ? '回读最新版本' : 'Reload latest version'}
          className="rounded p-1 text-muted hover:text-ink-soft"
        >
          <RefreshCw size={11} />
        </button>
      </div>
      {error && <p className="text-[10.5px] text-[#B24B6D]">{error}</p>}
      {semantic.fields.map((field) => (
        <div key={field.name} className="rounded-2xl border border-line bg-surface p-2.5">
          <div className="flex items-center gap-1.5">
            <span className="min-w-0 flex-1 truncate text-[11px] font-medium text-ink-soft">
              {field.name}
            </span>
            <span className="rounded-full bg-canvas-deep px-1.5 py-0.5 text-[9px] text-muted">
              {field.dtype}
            </span>
            <span
              className={
                field.status === 'confirmed'
                  ? 'text-[9px] text-[#39785A]'
                  : 'text-[9px] text-[#B4722F]'
              }
            >
              {labels[field.status] || field.status}
            </span>
          </div>
          <input
            value={drafts[field.name] || ''}
            maxLength={160}
            disabled={busy}
            onChange={(event) =>
              setDrafts((previous) => ({ ...previous, [field.name]: event.target.value }))
            }
            placeholder={zh ? '补充业务含义（用户确认）' : 'Business meaning (confirmed by you)'}
            className="mt-1.5 w-full rounded-lg border border-line bg-canvas px-2 py-1 text-[10.5px] outline-none focus:border-[#CFDDF8]"
          />
          <div className="mt-1.5 flex gap-3 text-[10px]">
            <button
              type="button"
              disabled={busy || !(drafts[field.name] || '').trim()}
              onClick={() => void revise(field.name, 'confirm')}
              className="text-accent underline disabled:opacity-40"
            >
              {field.status === 'confirmed' ? (zh ? '修订' : 'Update') : (zh ? '确认' : 'Confirm')}
            </button>
            {field.status !== 'unknown' && (
              <button
                type="button"
                disabled={busy}
                onClick={() => void revise(field.name, 'deny')}
                className="text-muted underline disabled:opacity-40"
              >
                {zh ? '拒绝并设为未知' : 'Reject as unknown'}
              </button>
            )}
          </div>
        </div>
      ))}
    </div>
  )
}
