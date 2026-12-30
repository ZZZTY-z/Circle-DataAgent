import { useCallback, useEffect, useState } from 'react'
import { AlertTriangle, Brain, Check, Pencil, Plus, RefreshCw, Trash2, X } from 'lucide-react'
import { api } from '../api'
import type { MemoryDoc, Profile } from '../types'
import { Modal } from './Modal'

interface Props {
  open: boolean
  datasetId: string | null
  datasetName?: string
  profile?: Profile | null
  locale: string
  onClose: () => void
  onChanged?: () => void
  onRecompute?: (prompt: string) => void
}

type Kind = 'goals' | 'decisions' | 'tasks' | 'results'

const TEXT = {
  zh: {
    title: '项目记忆',
    hint: '本地保存的已脱敏背景、已完成步骤、结果引用和用户决定。记忆只作上下文，不会授予数据访问或披露权限。',
    goals: '项目目标',
    decisions: '用户决定',
    tasks: '已完成任务',
    results: '结果引用',
    addGoal: '补充目标…',
    add: '添加',
    edit: '编辑',
    save: '保存',
    cancel: '取消',
    delete: '删除',
    clear: '清空全部记忆',
    empty: '暂无记忆',
    stale: '已过期，需重算',
    inherited: '继承',
    currentData: '当前数据',
    pendingIssues: '待解决问题',
    noIssues: '当前画像未发现需要处理的问题',
    recompute: '主动重算',
    progress: '分析进度',
    addDecisionLabel: '新增用户决定（例如保留异常记录）',
    decisionPlaceholder: '例：保留异常/长尾记录，不自动删除',
    keyPlaceholder: '标识（可选，如 keep_outliers）',
    confirmClear: '确定清空当前数据集的全部项目记忆？',
    loadFailed: '读取记忆失败'
  },
  en: {
    title: 'Project memory',
    hint: 'Locally stored, scrubbed context: goals, completed steps, result references and user decisions. Memory is context only and never grants data access or disclosure.',
    goals: 'Goals',
    decisions: 'User decisions',
    tasks: 'Completed tasks',
    results: 'Result references',
    addGoal: 'Add a goal…',
    add: 'Add',
    edit: 'Edit',
    save: 'Save',
    cancel: 'Cancel',
    delete: 'Delete',
    clear: 'Clear all memory',
    empty: 'No memory yet',
    stale: 'Stale — recompute',
    inherited: 'Inherited',
    currentData: 'Current data',
    pendingIssues: 'Open issues',
    noIssues: 'No open issues in the current profile',
    recompute: 'Recompute',
    progress: 'Progress',
    addDecisionLabel: 'Add a user decision (e.g. keep outlier rows)',
    decisionPlaceholder: 'e.g. Keep outlier/long-tail rows, do not delete',
    keyPlaceholder: 'Key (optional, e.g. keep_outliers)',
    confirmClear: 'Clear all project memory for this dataset?',
    loadFailed: 'Failed to load memory'
  }
}

export function MemoryPanel({ open, datasetId, datasetName, profile, locale, onClose, onChanged, onRecompute }: Props) {
  const t = locale === 'en' ? TEXT.en : TEXT.zh
  const [doc, setDoc] = useState<MemoryDoc | null>(null)
  const [error, setError] = useState('')
  const [goalText, setGoalText] = useState('')
  const [decisionText, setDecisionText] = useState('')
  const [decisionKey, setDecisionKey] = useState('')
  const [editing, setEditing] = useState<{ kind: Kind; id: string } | null>(null)
  const [editText, setEditText] = useState('')

  const load = useCallback(async () => {
    if (!datasetId) return
    setError('')
    try {
      const result = await api.memory(datasetId)
      setDoc(result.memory)
    } catch (err) {
      setError((err as Error).message || t.loadFailed)
    }
  }, [datasetId, t.loadFailed])

  useEffect(() => {
    if (open && datasetId) void load()
    if (!open) {
      setEditing(null)
      setError('')
    }
  }, [open, datasetId, load])

  const changed = async () => {
    await load()
    onChanged?.()
  }

  const addGoal = async () => {
    if (!datasetId || !goalText.trim()) return
    try {
      await api.addMemoryGoal(datasetId, goalText.trim())
      setGoalText('')
      await changed()
    } catch (err) {
      setError((err as Error).message)
    }
  }

  const addDecision = async () => {
    if (!datasetId || !decisionText.trim()) return
    const key = decisionKey.trim() || `decision_${Date.now().toString(36)}`
    try {
      await api.addMemoryDecision(datasetId, { key, value: true, text: decisionText.trim() })
      setDecisionText('')
      setDecisionKey('')
      await changed()
    } catch (err) {
      setError((err as Error).message)
    }
  }

  const saveEdit = async () => {
    if (!datasetId || !editing || !editText.trim()) return
    try {
      if (editing.kind === 'tasks') {
        await api.updateMemoryItem(datasetId, 'tasks', editing.id, { summary: editText.trim() })
      } else {
        await api.updateMemoryItem(datasetId, editing.kind, editing.id, { text: editText.trim() })
      }
      setEditing(null)
      setEditText('')
      await changed()
    } catch (err) {
      setError((err as Error).message)
    }
  }

  const remove = async (kind: Kind, id: string) => {
    if (!datasetId) return
    try {
      await api.deleteMemoryItem(datasetId, kind, id)
      await changed()
    } catch (err) {
      setError((err as Error).message)
    }
  }

  const clearAll = async () => {
    if (!datasetId || !window.confirm(t.confirmClear)) return
    try {
      await api.clearMemory(datasetId)
      await changed()
    } catch (err) {
      setError((err as Error).message)
    }
  }

  const renderEdit = (kind: Kind, id: string) => (
    <div className="mt-1 flex items-center gap-1.5">
      <input
        value={editText}
        onChange={(e) => setEditText(e.target.value)}
        className="min-w-0 flex-1 rounded-lg border border-line bg-surface px-2 py-1 text-[11.5px]"
        autoFocus
      />
      <button onClick={() => void saveEdit()} className="rounded-md p-1 text-mint hover:bg-mint-soft/50" title={t.save}>
        <Check size={13} />
      </button>
      <button onClick={() => setEditing(null)} className="rounded-md p-1 text-muted hover:bg-canvas-deep" title={t.cancel}>
        <X size={13} />
      </button>
    </div>
  )

  const itemText = (kind: Kind, item: MemoryDoc['goals'][number]) =>
    kind === 'tasks' ? item.summary || item.label || item.kind || '' : item.text || item.summary || ''

  const section = (kind: Kind, label: string, items: MemoryDoc['goals']) => (
    <section className="space-y-1.5">
      <div className="text-[11px] font-medium uppercase tracking-wide text-muted">{label}</div>
      {items.length === 0 ? (
        <div className="text-[11.5px] text-muted/70">{t.empty}</div>
      ) : (
        <ul className="space-y-1.5">
          {items.map((item) => {
            const isEditing = editing?.kind === kind && editing.id === item.id
            const canEdit = kind === 'goals' || kind === 'decisions' || kind === 'tasks'
            return (
              <li key={item.id} className="rounded-xl border border-line/70 bg-canvas/40 px-3 py-2">
                <div className="flex items-start gap-2">
                  <div className="min-w-0 flex-1">
                    {isEditing ? (
                      renderEdit(kind, item.id)
                    ) : (
                      <div className="text-[12px] leading-relaxed text-ink">
                        {kind === 'tasks' && (
                          <span className="mr-1.5 rounded-md bg-mint-soft/60 px-1.5 py-0.5 text-[10px] text-[#1E8C7A]">
                            {item.label || item.kind}
                          </span>
                        )}
                        {kind === 'decisions' && (
                          <span className="mr-1.5 rounded-md bg-peach-soft/70 px-1.5 py-0.5 text-[10px] text-[#B4722F]">
                            {item.key}
                          </span>
                        )}
                        {itemText(kind, item)}
                        {item.inherited && (
                          <span className="ml-1.5 rounded-md bg-canvas-deep px-1.5 py-0.5 text-[10px] text-muted">
                            {t.inherited}
                          </span>
                        )}
                        {item.stale && (
                          <span
                            className="ml-1.5 rounded-md bg-[#FBE4DC] px-1.5 py-0.5 text-[10px] text-[#B4532A]"
                            title={item.stale_reason || ''}
                          >
                            {t.stale}
                          </span>
                        )}
                      </div>
                    )}
                    {kind === 'results' && item.tool && (
                      <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[10px] text-muted">
                        <span className="font-mono">{item.tool}</span>
                        {item.dataset_version && <span className="font-mono">{String(item.dataset_version).slice(0, 12)}</span>}
                        {Array.isArray(item.artifact_ids) && item.artifact_ids.length > 0 && (
                          <span>{item.artifact_ids.length} 图/表</span>
                        )}
                      </div>
                    )}
                  </div>
                  {kind === 'results' && onRecompute && item.tool && (
                    <button
                      onClick={() => {
                        onRecompute(
                          locale === 'en'
                            ? `Recompute with the current data version: ${item.tool}${item.summary ? ` (${item.summary})` : ''}. Explain why it is recomputed.`
                            : `请基于当前数据版本主动重算：${item.tool}${item.summary ? `（${item.summary}）` : ''}；请说明重算原因。`
                        )
                      }}
                      className="flex items-center gap-1 rounded-md px-1.5 py-1 text-[10.5px] text-accent transition hover:bg-accent-soft"
                      title={t.recompute}
                    >
                      <RefreshCw size={11} /> {t.recompute}
                    </button>
                  )}
                  {!isEditing && canEdit && (
                    <button
                      onClick={() => {
                        setEditing({ kind, id: item.id })
                        setEditText(itemText(kind, item))
                      }}
                      className="rounded-md p-1 text-muted transition hover:bg-canvas-deep hover:text-ink"
                      title={t.edit}
                    >
                      <Pencil size={12} />
                    </button>
                  )}
                  <button
                    onClick={() => void remove(kind, item.id)}
                    className="rounded-md p-1 text-muted transition hover:bg-[#FBE4DC] hover:text-[#B4532A]"
                    title={t.delete}
                  >
                    <Trash2 size={12} />
                  </button>
                </div>
              </li>
            )
          })}
        </ul>
      )}
    </section>
  )

  return (
    <Modal
      open={open}
      onClose={onClose}
      width="max-w-3xl"
      title={
        <div className="flex items-center gap-2">
          <Brain size={16} className="text-accent" />
          <span>{t.title}</span>
          {datasetName && <span className="truncate text-[11px] font-normal text-muted">· {datasetName}</span>}
        </div>
      }
    >
      <div className="space-y-5 px-6 py-5">
        <p className="text-[11.5px] leading-relaxed text-muted">{t.hint}</p>
        {error && <div className="rounded-xl bg-[#FBE4DC] px-3 py-2 text-[11.5px] text-[#B4532A]">{error}</div>}
        {profile && (
          <div className="flex flex-wrap items-center gap-2 rounded-2xl border border-line/70 bg-canvas/50 px-4 py-3 text-[11.5px] text-muted">
            <span className="font-medium text-ink">{t.currentData}</span>
            <span>{profile.name}</span>
            <span>· {profile.rows.toLocaleString()} {locale === 'en' ? 'rows' : '行'} × {profile.cols} {locale === 'en' ? 'cols' : '列'}</span>
            <span className="rounded-md bg-mint-soft/60 px-1.5 py-0.5 text-[#1E8C7A]">
              {locale === 'en' ? 'Quality' : '质量分'} {profile.quality_score}
            </span>
          </div>
        )}
        {doc && (
          <>
            {profile && (
              <section className="space-y-1.5">
                <div className="text-[11px] font-medium uppercase tracking-wide text-muted">{t.pendingIssues}</div>
                {profile.issues.filter((issue) => issue.severity !== 'info').length === 0 ? (
                  <div className="text-[11.5px] text-muted/70">{t.noIssues}</div>
                ) : (
                  <ul className="space-y-1 text-[11.5px] text-ink">
                    {profile.issues
                      .filter((issue) => issue.severity !== 'info')
                      .slice(0, 6)
                      .map((issue, index) => (
                        <li key={`${issue.code}-${issue.column || index}`} className="flex items-center gap-1.5">
                          <AlertTriangle size={11} className="shrink-0 text-[#B4722F]" />
                          <span className="font-mono text-[10.5px] text-muted">{issue.code}</span>
                          {issue.column && <span>{issue.column}</span>}
                        </li>
                      ))}
                  </ul>
                )}
              </section>
            )}
            {section('goals', t.goals, doc.goals)}
            <div className="flex items-center gap-2">
              <input
                value={goalText}
                onChange={(e) => setGoalText(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') void addGoal()
                }}
                placeholder={t.addGoal}
                className="min-w-0 flex-1 rounded-xl border border-line bg-surface px-3 py-1.5 text-[12px]"
              />
              <button
                onClick={() => void addGoal()}
                className="flex items-center gap-1 rounded-xl bg-accent px-3 py-1.5 text-[11.5px] text-white transition hover:bg-accent-deep"
              >
                <Plus size={12} /> {t.add}
              </button>
            </div>
            {section('decisions', t.decisions, doc.decisions)}
            <div className="flex flex-wrap items-center gap-2">
              <input
                value={decisionKey}
                onChange={(e) => setDecisionKey(e.target.value)}
                placeholder={t.keyPlaceholder}
                className="w-44 rounded-xl border border-line bg-surface px-3 py-1.5 text-[11.5px]"
              />
              <input
                value={decisionText}
                onChange={(e) => setDecisionText(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') void addDecision()
                }}
                placeholder={t.decisionPlaceholder}
                className="min-w-0 flex-1 rounded-xl border border-line bg-surface px-3 py-1.5 text-[12px]"
              />
              <button
                onClick={() => void addDecision()}
                className="flex items-center gap-1 rounded-xl bg-accent px-3 py-1.5 text-[11.5px] text-white transition hover:bg-accent-deep"
              >
                <Plus size={12} /> {t.add}
              </button>
            </div>
            {section('tasks', t.tasks, doc.tasks)}
            {section('results', t.results, doc.results)}
            <div className="flex justify-end border-t border-line/70 pt-3">
              <button
                onClick={() => void clearAll()}
                className="flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-[11.5px] text-[#B4532A] transition hover:bg-[#FBE4DC]"
              >
                <Trash2 size={12} /> {t.clear}
              </button>
            </div>
          </>
        )}
      </div>
    </Modal>
  )
}
