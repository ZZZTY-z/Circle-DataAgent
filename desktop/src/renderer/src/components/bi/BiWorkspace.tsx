import { useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertTriangle,
  ArrowDown,
  ArrowLeft,
  ArrowUp,
  BarChart3,
  Check,
  CheckCircle2,
  ChevronDown,
  Database,
  FileDown,
  Filter,
  LayoutDashboard,
  Loader2,
  Pencil,
  Plus,
  RefreshCw,
  RotateCcw,
  Save,
  ShieldCheck,
  Trash2,
  X
} from 'lucide-react'

import { ApiError } from '../../api'
import {
  biApi,
  declarativeSpec,
  errorText,
  formatTime,
  type BiConfirmation,
  type BiDraftResponse,
  type BiListItem,
  type BiMeta,
  type BiMetric,
  type BiSchema,
  type BiSnapshot,
  type BiSpec
} from '../../bi'
import {
  emptyBiUsageSummary,
  mergeBiUsage,
  summarizeBiUsage,
  usageBadgeText,
  type BiUsageSummary
} from '../../biUsage'
import { filterMonthOptions } from '../../biModel'
import { PlotlyChart } from '../PlotlyChart'
import { BiReportDialog } from './BiReportDialog'
import {
  buildContributionFigure,
  buildTrendFigure,
  chartById,
  chartTitle,
  changeRowsFor
} from './biCharts'

interface Props {
  datasetId: string
  datasetName: string
  onClose: () => void
}

type Phase = 'loading' | 'draft' | 'dashboard' | 'error'
type Notice = { tone: 'info' | 'error' | 'success'; text: string }

interface RemapField {
  role: string
  label: string
  mapped?: string | null
}

interface RemapState {
  fields: RemapField[]
  candidates: Record<string, string[]>
  selection: Record<string, string>
  message?: string
}

const CHART_TYPES: { id: string; label: string }[] = [
  { id: 'trend', label: '月度趋势' },
  { id: 'contribution', label: '贡献排行' },
  { id: 'changes', label: '重点变化明细' }
]

const SNAPSHOT_REASON_TEXT: Record<string, string> = {
  data_version_changed: '数据版本已变化，旧结果不再对应当前数据，已标记为过期。',
  no_snapshot: '尚无与当前口径匹配的冻结快照。',
  stale_authorization: '当前权限、接收方或数据版本已变化，旧快照鉴权失效。',
  principal_mismatch: '当前用户与快照所有者不一致，已拒绝复用。',
  snapshot_integrity_failed: '快照完整性校验失败。',
  snapshot_not_found: '快照已不存在或已被清除。',
  cache_invalidated: '缓存或授权已被撤销。'
}

function statusText(metric: BiMetric): string {
  if (metric.status === 'missing_data') return '缺数据'
  if (metric.status === 'not_comparable') return '不可比'
  if (metric.status === 'not_applicable') return '不适用'
  if (metric.status === 'partial') return '部分数据'
  if (metric.complete === false) return '部分输入'
  if (metric.status === 'zero') return '真实为零'
  return '完整'
}

function isWarnMetric(metric: BiMetric): boolean {
  return (
    metric.complete === false ||
    metric.status === 'partial' ||
    metric.status === 'missing_data' ||
    metric.status === 'not_comparable'
  )
}

function summaryList(value: unknown): string {
  if (Array.isArray(value)) return value.length ? value.join('、') : '全部'
  if (value === null || value === undefined || value === '') return '—'
  if (typeof value === 'object') return Object.entries(value as Record<string, unknown>).map(([k, v]) => `${k}：${String(v)}`).join('；')
  return String(value)
}

function defaultChartTitle(c: { type: string; metric: string }, meta: BiMeta | null, snapshot: BiSnapshot | null): string {
  const name = meta?.metrics?.find((m) => m.id === c.metric)?.name || snapshot?.metrics?.[c.metric]?.name || c.metric
  if (c.type === 'trend') return `${name}月度趋势`
  if (c.type === 'contribution') return `${name}贡献排行`
  return `${name}重点变化明细`
}

/**
 * The dashboard is usable without scrolling on a 1366×768 monitor. Chart
 * heights are layout preferences only: they never alter a figure's data,
 * labels, click targets or the frozen snapshot.
 */
function useCompactViewport(): boolean {
  const query = '(max-height: 820px)'
  const [compact, setCompact] = useState(() => typeof window !== 'undefined' && window.matchMedia(query).matches)
  useEffect(() => {
    const media = window.matchMedia(query)
    const update = () => setCompact(media.matches)
    update()
    media.addEventListener('change', update)
    return () => media.removeEventListener('change', update)
  }, [])
  return compact
}

export function BiWorkspace({ datasetId, datasetName, onClose }: Props) {
  const compactViewport = useCompactViewport()
  const [phase, setPhase] = useState<Phase>('loading')
  const [meta, setMeta] = useState<BiMeta | null>(null)
  const [schema, setSchema] = useState<BiSchema | null>(null)
  const [dashboards, setDashboards] = useState<BiListItem[]>([])
  const [error, setError] = useState<string | null>(null)
  const [phaseBusy, setPhaseBusy] = useState('正在连接本地分析引擎…')
  const [notice, setNotice] = useState<Notice | null>(null)

  const [draft, setDraft] = useState<BiDraftResponse | null>(null)
  const [draftName, setDraftName] = useState('')
  const [creating, setCreating] = useState(false)
  const [draftError, setDraftError] = useState<string | null>(null)

  const [dashboardId, setDashboardId] = useState<string | null>(null)
  const [spec, setSpec] = useState<BiSpec | null>(null)
  const [snapshot, setSnapshot] = useState<BiSnapshot | null>(null)
  const [updateAvailable, setUpdateAvailable] = useState(false)
  const [snapshotState, setSnapshotState] = useState<{ valid: boolean; reason: string | null }>({ valid: false, reason: null })
  const [validation, setValidation] = useState<{ ok: boolean; code?: string; message?: string } | null>(null)
  const [dirty, setDirty] = useState(false)
  const [previewing, setPreviewing] = useState(false)
  const [saving, setSaving] = useState(false)
  const [refreshing, setRefreshing] = useState(false)
  const [usageTotals, setUsageTotals] = useState<BiUsageSummary>(() => emptyBiUsageSummary())
  const [editOpen, setEditOpen] = useState(false)
  const [reportOpen, setReportOpen] = useState(false)
  const [remap, setRemap] = useState<RemapState | null>(null)
  const [remapping, setRemapping] = useState(false)
  const previewSeq = useRef(0)
  const mountedRef = useRef(true)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
    }
  }, [])

  useEffect(() => {
    if (!notice) return
    const timer = window.setTimeout(() => setNotice(null), 5200)
    return () => window.clearTimeout(timer)
  }, [notice])

  const notify = (text: string, tone: Notice['tone'] = 'info') => setNotice({ text, tone })
  const addLlm = (payload: unknown) => {
    // Only explicit BI-planning/repair responses contribute. The helper keeps
    // provider-reported receipts separate from local character/tiktoken proxies
    // and never invents actual usage when the provider stayed silent.
    const contribution = summarizeBiUsage(payload)
    if (contribution.llm_calls || contribution.provider_attempts) {
      setUsageTotals((previous) => mergeBiUsage(previous, contribution))
    }
  }

  const beginRemap = (
    fields: RemapField[],
    candidates: Record<string, string[]> | undefined,
    columns: string[] | undefined,
    currentSchema: BiSchema | null,
    message?: string
  ) => {
    const available = columns && columns.length ? columns : (currentSchema?.columns || []).map((column) => column.name)
    const selection: Record<string, string> = {}
    for (const field of fields) {
      const options = candidates?.[field.role] || []
      selection[field.role] = options.find((option) => available.includes(option)) || ''
    }
    setRemap({ fields, candidates: candidates || {}, selection, message })
  }

  const handleBiError = async (reason: unknown) => {
    if (
      reason instanceof ApiError &&
      (reason.code === 'needs_remap' || reason.code === 'field_type_invalid') &&
      reason.detail
    ) {
      const detail = reason.detail
      const fields = Array.isArray(detail.fields) ? (detail.fields as RemapField[]) : []
      try {
        const latest = await biApi.schema(datasetId)
        if (!mountedRef.current) return
        setSchema(latest)
        if (fields.length) {
          beginRemap(
            fields,
            detail.candidates as Record<string, string[]> | undefined,
            detail.columns as string[] | undefined,
            latest,
            reason.message
          )
        }
      } catch {
        // Fall through to a plain error notice.
      }
    }
    notify(errorText(reason), 'error')
  }

  const refreshList = async () => {
    try {
      const response = await biApi.list(datasetId)
      if (mountedRef.current) setDashboards(response.dashboards || [])
    } catch {
      // A stale list is preferable to hiding an already opened dashboard.
    }
  }

  const openDashboard = async (id: string) => {
    previewSeq.current += 1
    setPhase('loading')
    setPhaseBusy('正在打开已保存的看板并重新鉴权…')
    setError(null)
    setRemap(null)
    setEditOpen(false)
    try {
      const response = await biApi.open(id)
      if (!mountedRef.current) return
      const clean = declarativeSpec(response.dashboard)
      setDashboardId(id)
      setSpec(clean)
      setUpdateAvailable(response.update_available)
      setSnapshotState(response.snapshot_state)
      setValidation(response.validation)
      setSnapshot(response.snapshot)
      setDirty(false)
      addLlm(response)
      setPhase('dashboard')
      if (response.validation && response.validation.ok === false) {
        const code = response.validation.code
        if (code === 'needs_remap' || code === 'field_type_invalid') {
          const latest = await biApi.schema(datasetId)
          if (!mountedRef.current) return
          setSchema(latest)
          const fields = Array.isArray(response.validation.fields) ? response.validation.fields : []
          beginRemap(
            fields,
            response.validation.candidates,
            response.validation.columns,
            latest,
            response.validation.message
          )
        }
      }
    } catch (reason) {
      if (!mountedRef.current) return
      setError(errorText(reason))
      setPhase('error')
    }
  }

  const startDraft = async (fresh = true) => {
    previewSeq.current += 1
    if (fresh) {
      setPhase('loading')
      setPhaseBusy('正在按需加载经营分析口径草稿…')
    }
    setDraftError(null)
    try {
      const response = await biApi.draft(datasetId)
      if (!mountedRef.current) return
      setDraft(response)
      setDraftName(String(response.draft_spec?.name || response.confirmation?.name || `${datasetName} 经营分析看板`))
      addLlm(response)
      setPhase('draft')
    } catch (reason) {
      if (!mountedRef.current) return
      setError(errorText(reason))
      setPhase('error')
    }
  }

  const initialize = async () => {
    setPhase('loading')
    setError(null)
    setPhaseBusy('正在加载本地 BI 能力与口径注册表…')
    try {
      const [metaResponse, schemaResponse, listResponse] = await Promise.all([
        biApi.meta(),
        biApi.schema(datasetId),
        biApi.list(datasetId)
      ])
      if (!mountedRef.current) return
      setMeta(metaResponse)
      setSchema(schemaResponse)
      setDashboards(listResponse.dashboards || [])
      if ((listResponse.dashboards || []).length > 0) {
        await openDashboard(listResponse.dashboards[0].dashboard_id)
      } else {
        await startDraft(false)
      }
    } catch (reason) {
      if (!mountedRef.current) return
      setError(errorText(reason))
      setPhase('error')
    }
  }

  useEffect(() => {
    void initialize()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [datasetId])

  const createDashboard = async () => {
    if (!draft || creating) return
    const name = draftName.trim()
    if (!name) {
      setDraftError('请填写看板名称')
      return
    }
    setCreating(true)
    setDraftError(null)
    try {
      const next = { ...declarativeSpec(draft.draft_spec), name }
      const response = await biApi.create(next)
      if (!mountedRef.current) return
      setDashboardId(response.dashboard.dashboard_id)
      setSpec(declarativeSpec(response.dashboard))
      setSnapshot(response.snapshot)
      setUpdateAvailable(false)
      setSnapshotState({ valid: true, reason: null })
      setValidation({ ok: true })
      setDirty(false)
      setEditOpen(false)
      addLlm(response)
      setPhase('dashboard')
      await refreshList()
      notify('看板已创建并保存到本地。筛选、重排与报告导出均由本地引擎完成。', 'success')
    } catch (reason) {
      if (!mountedRef.current) return
      setDraftError(errorText(reason))
    } finally {
      if (mountedRef.current) setCreating(false)
    }
  }

  const previewWith = async (next: BiSpec, successText?: string): Promise<boolean> => {
    if (!dashboardId || previewing) return false
    const seq = ++previewSeq.current
    const requested = declarativeSpec(next)
    setPreviewing(true)
    try {
      const result = await biApi.preview(dashboardId, requested, 'filter')
      if (!mountedRef.current || seq !== previewSeq.current) return false
      // The API returns { spec, snapshot, llm_calls }. Keep the server-validated
      // declarative spec and unwrap the frozen snapshot before rendering it.
      setSpec(declarativeSpec(result.spec || requested))
      setSnapshot(result.snapshot)
      setSnapshotState({ valid: true, reason: null })
      setUpdateAvailable(false)
      setValidation({ ok: true })
      setDirty(true)
      addLlm(result)
      if (successText) notify(successText, 'success')
      return true
    } catch (reason) {
      if (mountedRef.current) await handleBiError(reason)
      return false
    } finally {
      if (mountedRef.current) setPreviewing(false)
    }
  }

  const saveDashboard = async () => {
    if (!dashboardId || !spec || saving) return
    if (!String(spec.name || '').trim()) {
      notify('看板名称不能为空', 'error')
      return
    }
    setSaving(true)
    try {
      const response = await biApi.save(dashboardId, declarativeSpec(spec), 'save')
      if (!mountedRef.current) return
      setSpec(declarativeSpec(response.dashboard))
      setSnapshot(response.snapshot)
      setSnapshotState({ valid: true, reason: null })
      setUpdateAvailable(false)
      setValidation({ ok: true })
      setDirty(false)
      addLlm(response)
      await refreshList()
      notify('已保存到本地。关闭后重新打开将重新鉴权并恢复保存的口径、筛选、指标与布局。', 'success')
    } catch (reason) {
      if (mountedRef.current) await handleBiError(reason)
    } finally {
      if (mountedRef.current) setSaving(false)
    }
  }

  const refreshDashboard = async () => {
    if (!dashboardId || !spec || refreshing) return
    setRefreshing(true)
    try {
      const response = await biApi.refresh(dashboardId, declarativeSpec(spec))
      if (!mountedRef.current) return
      setSpec(declarativeSpec(response.dashboard))
      setSnapshot(response.snapshot)
      setUpdateAvailable(false)
      setSnapshotState({ valid: true, reason: null })
      setValidation({ ok: true })
      setDirty(false)
      addLlm(response)
      const latest = await biApi.schema(datasetId)
      if (mountedRef.current) setSchema(latest)
      await refreshList()
      notify('已按当前数据版本重新鉴权、重新计算并冻结新快照；旧快照不会冒充刷新结果。', 'success')
    } catch (reason) {
      if (mountedRef.current) await handleBiError(reason)
    } finally {
      if (mountedRef.current) setRefreshing(false)
    }
  }

  const applyRemap = async () => {
    if (!remap || !spec || !dashboardId || remapping) return
    setRemapping(true)
    try {
      const latest = await biApi.schema(datasetId)
      if (!mountedRef.current) return
      setSchema(latest)
      const columns = latest.columns.map((column) => column.name)
      const nextMap: Record<string, string | null> = { ...(spec.field_map || {}) }
      for (const field of remap.fields) {
        const selected = remap.selection[field.role] || ''
        const required = Boolean(latest.roles?.[field.role]?.required)
        if (!selected) {
          if (required) {
            notify(`请为必填语义角色“${field.label || field.role}”选择列`, 'error')
            return
          }
          nextMap[field.role] = null
          continue
        }
        if (!columns.includes(selected)) {
          notify(`列“${selected}”不在当前数据集中，请重新选择`, 'error')
          return
        }
        nextMap[field.role] = selected
      }
      const next: BiSpec = {
        ...declarativeSpec(spec),
        field_map: nextMap,
        data_version: latest.data_version
      }
      const response = await biApi.save(dashboardId, next, 'save')
      if (!mountedRef.current) return
      setSpec(declarativeSpec(response.dashboard))
      setSnapshot(response.snapshot)
      setRemap(null)
      setUpdateAvailable(false)
      setSnapshotState({ valid: true, reason: null })
      setValidation({ ok: true })
      setDirty(false)
      addLlm(response)
      await refreshList()
      notify('字段已重新映射并通过校验，看板已按新映射重算保存。', 'success')
    } catch (reason) {
      if (mountedRef.current) await handleBiError(reason)
    } finally {
      if (mountedRef.current) setRemapping(false)
    }
  }

  const changeFilters = (patch: Record<string, unknown>, message?: string) => {
    if (!spec || !snapshot) return
    const next = { ...spec, filters: { ...spec.filters, ...patch } }
    void previewWith(next, message)
  }

  const toggleFilterMember = (field: 'regions' | 'channels', value: string) => {
    if (!spec || !snapshot) return
    const current: string[] = Array.isArray(spec.filters?.[field]) ? spec.filters[field] : []
    const next = current.includes(value) ? current.filter((item) => item !== value) : [...current, value]
    changeFilters({ [field]: next })
  }

  const resetFilters = () => {
    if (!spec || !snapshot) return
    const months = schema?.domains?.months || []
    changeFilters({
      month: months.length ? months[months.length - 1] : spec.filters.month,
      regions: [],
      channels: []
    })
  }

  const onTrendClick = (trendId: string, point: Record<string, any>) => {
    if (!spec || !snapshot || previewing) return
    const month = String(point?.customdata?.[0] ?? point?.x ?? '')
    if (!month || month === spec.filters.month) return
    changeFilters({ month })
  }

  const onContributionClick = (contributionId: string, dimension: 'region' | 'channel', point: Record<string, any>) => {
    if (!spec || !snapshot || previewing) return
    const key = String(point?.customdata?.[0] ?? point?.y ?? '')
    if (!key) return
    const field = dimension === 'region' ? 'regions' : 'channels'
    const current: string[] = Array.isArray(spec.filters?.[field]) ? spec.filters[field] : []
    const next = current.length === 1 && current[0] === key ? [] : [key]
    changeFilters({ [field]: next })
  }

  const applyChangeRow = (row: BiChangesRow) => {
    if (!spec || !snapshot || previewing) return
    const month = row.filters?.month || snapshot.scope.month
    changeFilters({
      month,
      regions: row.filters?.regions || [],
      channels: row.filters?.channels || []
    })
  }

  // ----------------------------- edit operations -----------------------------
  const editName = (name: string) => {
    if (!spec) return
    setSpec({ ...spec, name })
    setDirty(true)
  }

  const toggleMetric = (metricId: string) => {
    if (!spec) return
    const current: string[] = spec.metrics || []
    if (current.includes(metricId)) {
      if (current.length <= 1) {
        notify('至少保留 1 张指标卡', 'info')
        return
      }
      void previewWith({ ...spec, metrics: current.filter((item) => item !== metricId) })
    } else {
      if (current.length >= 6) {
        notify('最多保留 6 张指标卡', 'info')
        return
      }
      void previewWith({ ...spec, metrics: [...current, metricId] })
    }
  }

  const moveMetric = (metricId: string, direction: -1 | 1) => {
    if (!spec) return
    const list: string[] = [...spec.metrics]
    const index = list.indexOf(metricId)
    const target = index + direction
    if (index < 0 || target < 0 || target >= list.length) return
    ;[list[index], list[target]] = [list[target], list[index]]
    void previewWith({ ...spec, metrics: list })
  }

  const nextChartId = (type: string): string => {
    const existing = new Set((spec?.charts || []).map((chart: any) => chart.id))
    if (!existing.has(type)) return type
    let suffix = 2
    while (existing.has(`${type}_${suffix}`)) suffix += 1
    return `${type}_${suffix}`
  }

  const addChart = () => {
    if (!spec) return
    if ((spec.charts || []).length >= 6) {
      notify('最多保留 6 个图表组件', 'info')
      return
    }
    const type = 'trend'
    const id = nextChartId(type)
    const metric = spec.metrics?.[0] || 'net_sales'
    const chart = { id, type, metric }
    void previewWith({
      ...spec,
      charts: [...spec.charts, chart],
      layout: [...spec.layout, id]
    })
  }

  const removeChart = (chartId: string) => {
    if (!spec) return
    if ((spec.charts || []).length <= 1) {
      notify('至少保留 1 个图表组件', 'info')
      return
    }
    void previewWith({
      ...spec,
      charts: spec.charts.filter((chart: any) => chart.id !== chartId),
      layout: spec.layout.filter((item: string) => item !== chartId)
    })
  }

  const updateChartMetric = (chartId: string, metric: string) => {
    if (!spec) return
    const charts = spec.charts.map((chart: any) => {
      if (chart.id !== chartId) return chart
      const { title: _title, ...rest } = chart
      return { ...rest, metric }
    })
    void previewWith({ ...spec, charts })
  }

  const updateChartType = (chartId: string, type: string) => {
    if (!spec) return
    const charts = spec.charts.map((chart: any) =>
      chart.id === chartId ? { id: chart.id, type, metric: chart.metric || 'net_sales' } : chart
    )
    void previewWith({ ...spec, charts })
  }

  const moveLayout = (itemId: string, direction: -1 | 1) => {
    if (!spec) return
    const layout: string[] = [...spec.layout]
    const index = layout.indexOf(itemId)
    const target = index + direction
    if (index < 0 || target < 0 || target >= layout.length) return
    ;[layout[index], layout[target]] = [layout[target], layout[index]]
    void previewWith({ ...spec, layout })
  }

  const abandonEdits = () => {
    if (!dashboardId) return
    if (dirty && !window.confirm('放弃尚未保存的更改，并重新打开上次保存的版本？')) return
    setEditOpen(false)
    void openDashboard(dashboardId)
  }

  // --------------------------------- render ----------------------------------
  const phaseTitle = phase === 'loading' ? phaseBusy : ''

  if (phase === 'loading') {
    return (
      <div className="bi-workspace bi-center">
        <div className="bi-loading-card">
          <Loader2 size={24} className="animate-spin text-blue-700" />
          <div>
            <div className="text-[13px] font-semibold text-slate-800">经营分析看板</div>
            <div className="mt-1 text-[11.5px] text-slate-500">{phaseTitle}</div>
          </div>
        </div>
      </div>
    )
  }

  if (phase === 'error') {
    return (
      <div className="bi-workspace bi-center">
        <div className="bi-panel bi-state-panel">
          <AlertTriangle size={22} className="text-amber-600" />
          <h3>本地 BI 引擎暂时无法打开看板</h3>
          <p>{error || '未知错误'}</p>
          <div className="flex flex-wrap justify-center gap-2">
            <button className="bi-btn bi-btn-primary" onClick={() => void initialize()}>
              <RefreshCw size={14} /> 重试
            </button>
            <button className="bi-btn bi-btn-ghost" onClick={onClose}>
              <ArrowLeft size={14} /> 返回对话
            </button>
          </div>
        </div>
      </div>
    )
  }

  if (phase === 'draft' && draft) {
    const c: BiConfirmation = draft.confirmation || {}
    const grain = typeof c.grain === 'string' ? { label: c.grain } : c.grain || {}
    const period = c.period || {}
    const metrics = c.metrics || []
    const fieldMap = c.field_map || []
    const missing = c.missing || []
    return (
      <div className="bi-workspace scroll-thin">
        <div className="bi-container bi-draft-container">
          <div className="bi-draft-top">
            <button className="bi-back" onClick={onClose}><ArrowLeft size={14} /> 返回对话</button>
            <span className="bi-breadcrumb">经营分析 · 首次创建</span>
            <span className="bi-local-badge"><ShieldCheck size={12} /> 本地口径确认</span>
          </div>

          <div className="bi-draft-hero">
            <div>
              <div className="bi-eyebrow">口径确认卡 · 创建前请核对</div>
              <h1>{c.title || '口径确认'}</h1>
              <p>以下指标、粒度、时间与缺失处理来自版本化指标注册表和本地规格草稿。确认后才会创建并计算；不会执行任何模型生成的代码、SQL 或脚本。</p>
            </div>
            <div className="bi-draft-name">
              <label htmlFor="bi-draft-name">看板名称</label>
              <input
                id="bi-draft-name"
                value={draftName}
                maxLength={60}
                onChange={(event) => setDraftName(event.target.value)}
                disabled={creating}
              />
            </div>
          </div>

          <div className="bi-confirm-grid">
            <section className="bi-panel bi-confirm-card bi-confirm-wide">
              <h2>统计范围与数据粒度</h2>
              <div className="bi-confirm-facts">
                <div><span>统计粒度（行）</span><strong>{grain.label || c.grain?.toString() || '订单明细行'}</strong></div>
                <div><span>口径标识</span><strong>{String(grain.id || 'order_line')}</strong></div>
                <div><span>数据期间</span><strong>{period.coverage_start || '—'} 至 {period.coverage_end || '—'}</strong></div>
                <div>
                  <span>实际覆盖口径</span>
                  <strong className="font-normal">
                    实际观测 {String(period.observed_months ?? '—')} 个月
                    {Number(period.calendar_span_months || 0) > Number(period.observed_months || 0)
                      ? `；日历跨度 ${String(period.calendar_span_months)} 个月，缺失 ${Array.isArray(period.missing_months) ? period.missing_months.length : 0} 个月${Array.isArray(period.missing_months) && period.missing_months.length ? `（${period.missing_months.slice(0, 12).join('、')}${period.missing_months.length > 12 ? ' 等' : ''}）` : ''}。`
                      : '；未发现日历缺口。'}
                    {period.coverage_note || '覆盖区间为数据首末观测月之间的连续自然月；窗内未观测月份按空切片真实零处理、可作为对比基期；趋势只绘制实际存在记录的月份；窗外月份为缺数据。'}
                  </strong>
                </div>
                <div><span>默认查看月份</span><strong>{period.selected_month || '—'}</strong></div>
                <div><span>币种假设</span><strong>{c.currency || 'CNY'}</strong></div>
                <div><span>对比期规则</span><strong className="font-normal">{period.comparison || '环比取上月，同比取上年同月；对比期沿用相同维度筛选，不被月份筛选提前裁剪。'}</strong></div>
                <div><span>过滤条件</span><strong className="font-normal">{formatDraftFilters(c.filters)}</strong></div>
              </div>
              <div className="bi-grain-warning">
                <AlertTriangle size={14} />
                <span>
                  {grain.warning ||
                    '金额与退款额按订单明细行逐行汇总；同一订单多行会在明细行上累计，不会把整单金额重复加到每一行。订单量、购买客户数按有效标识去重，而非对行数求和。'}
                </span>
              </div>
            </section>

            <section className="bi-panel bi-confirm-card bi-confirm-wide">
              <h2>指标名称、公式与单位</h2>
              <div className="bi-metric-confirm-list">
                {metrics.map((metric) => (
                  <article key={metric.id} className="bi-metric-confirm">
                    <div className="flex items-baseline justify-between gap-3">
                      <h3>{metric.name}</h3>
                      <span className="bi-unit-pill">单位：{metric.unit}</span>
                    </div>
                    <p>{metric.formula}</p>
                    <div className="bi-missing-note">缺失处理：{metric.missing || metric.reason_text || metricTextFallback(metric.id)}</div>
                  </article>
                ))}
              </div>
              <div className="bi-guardrail">
                <CheckCircle2 size={14} />
                <span>当前数据未提供成本、目标、转化分母，因此<strong>不推测</strong>毛利率、达成率、转化率，也不生成无依据的综合评分。全额退款订单仍计入订单量与购买客户数，会稀释客单价；零分母、基数非正或窗外无基期时明确显示为不可比及原因；窗内未观测月份按空切片真实零处理。</span>
              </div>
            </section>

            <section className="bi-panel bi-confirm-card">
              <h2>字段映射（角色 ← 数据列）</h2>
              <dl className="bi-field-map">
                {fieldMap.map((item) => (
                  <div key={item.role}>
                    <dt>{item.label}</dt>
                    <dd>{item.column || <span className="text-slate-400">未映射</span>}</dd>
                  </div>
                ))}
              </dl>
              <p className="mt-3 text-[11px] leading-relaxed text-slate-500">
                仅列名、角色与受控口径参与计算规划；明细值始终留在本地引擎内存，不进入模型上下文。
              </p>
            </section>

            <section className="bi-panel bi-confirm-card">
              <h2>缺失处理与对比状态</h2>
              <ul className="bi-missing-list">
                {(Array.isArray(missing) ? missing : [String(missing)]).map((item, index) => (
                  <li key={index}>{typeof item === 'string' ? item : summaryList(item)}</li>
                ))}
                <li>金额或退款额为空：不计入对应求和并标记为部分数据；仍计入有效订单/客户去重，并明示输入不完整。</li>
                  <li>首末观测月之间的连续自然月构成覆盖区间：窗内未观测月份按空切片真实零处理，可作对比基期；趋势只绘制实际观测月份、不补点；仅窗外月份为缺数据、不可作基期。</li>
                  <li>部分数据期间不计算增长率，零分母、基期为非正或位于覆盖区间之外时显示不可比及原因。</li>
              </ul>
              <div className="mt-3 rounded-xl bg-slate-50 px-3 py-2 text-[10.5px] leading-relaxed text-slate-500">
                本地计算 · 当前阶段模型调用 {Number(draft.llm_calls) || 0} 次（本地规则不产生提供方用量） · 声明式规格 <code>bi-spec/{draft.draft_spec?.schema_version || '1'}</code>
              </div>
            </section>
          </div>

          {draftError && (
            <div className="bi-alert bi-alert-error mt-4">
              <AlertTriangle size={15} />
              <span>{draftError}</span>
            </div>
          )}

          <footer className="bi-draft-foot">
            <div className="text-[11px] leading-relaxed text-slate-500">
              确认后可在看板编辑面板中增删、替换指标卡和图表，并拖过上下按钮重排布局。保存到本地后，重启仍可重新打开编辑。
            </div>
            <div className="flex shrink-0 items-center gap-2">
              {dashboards.length > 0 && (
                <button className="bi-btn bi-btn-ghost" onClick={() => void openDashboard(dashboards[0].dashboard_id)} disabled={creating}>
                  返回已有看板
                </button>
              )}
              <button className="bi-btn bi-btn-ghost" onClick={onClose} disabled={creating}>取消</button>
              <button className="bi-btn bi-btn-primary" onClick={() => void createDashboard()} disabled={creating}>
                {creating ? <Loader2 size={14} className="animate-spin" /> : <Check size={14} />}
                {creating ? '正在本地创建…' : '确认口径并创建看板'}
              </button>
            </div>
          </footer>
        </div>
      </div>
    )
  }

  // ------------------------------- dashboard ---------------------------------
  const currentSpec = spec
  const currentSnapshot = snapshot
  const currentMetrics: string[] = currentSpec?.metrics || currentSnapshot?.kpis || []
  const scope = currentSnapshot?.scope
  // The declarative spec may explicitly select an interior unobserved month
  // (a true-zero slice) or an out-of-coverage month (honest missing data).
  // Keep the native select bound to that persisted filter; options are only
  // presentation and never extend the observed domain used by calculations.
  const months = filterMonthOptions(schema?.domains?.months, currentSpec?.filters?.month)
  const regions = schema?.domains?.regions || []
  const channels = schema?.domains?.channels || []
  const selectedRegions: string[] = Array.isArray(currentSpec?.filters?.regions) ? currentSpec!.filters.regions : []
  const selectedChannels: string[] = Array.isArray(currentSpec?.filters?.channels) ? currentSpec!.filters.channels : []
  const busy = previewing || saving || refreshing || remapping

  return (
    <div className="bi-workspace scroll-thin">
      <div className="bi-container">
        <div className="bi-topline">
          <button className="bi-back" onClick={onClose}><ArrowLeft size={14} /> 返回对话</button>
          <span className="bi-breadcrumb">经营分析 <span>/</span> 交互式 BI 看板</span>
          <div className="ml-auto flex flex-wrap items-center justify-end gap-1.5">
            <span className="bi-local-badge" title="指标、筛选、刷新与报告渲染都在本地引擎完成。此处仅累计显式口径规划/修复的完成调用与派发次数；字符/tiktoken 是本地估计代理而非提供方账单，实际用量未知或缺失时明确标注未提供。">
              <ShieldCheck size={12} /> {usageBadgeText(usageTotals)}
            </span>
            {currentSnapshot?.cache && (
              <span className="bi-cache-badge">{currentSnapshot.cache.hit ? '缓存命中（已鉴权）' : '本地重算'}</span>
            )}
            {dirty && <span className="bi-dirty-badge">有未保存更改</span>}
          </div>
        </div>

        <header className="bi-head">
          <div className="bi-title-block">
            <div className="bi-eyebrow">经营分析看板 · 冻结结果快照</div>
            <h1>{currentSnapshot?.title || currentSpec?.name || datasetName}</h1>
            <div className="bi-meta-row">
              <span><Database size={12} /> {datasetName}</span>
              <span>数据期间 <strong>{currentSnapshot?.scope?.month || currentSpec?.filters?.month || '—'}</strong></span>
              {currentSnapshot?.scope?.data_coverage?.start && (
                <span>
                  覆盖 {currentSnapshot.scope.data_coverage.start} 至 {currentSnapshot.scope.data_coverage.end}（实际观测 {currentSnapshot.scope.data_coverage.observed_months ?? currentSnapshot.scope.data_coverage.months} 个月
                  {Number(currentSnapshot.scope.data_coverage.missing_months?.length || 0) > 0
                    ? `；日历跨度 ${currentSnapshot.scope.data_coverage.calendar_span_months} 个月，窗内未观测月份按空切片真实零处理（趋势不补点）`
                    : ''}）
                </span>
              )}
              <span>更新时间 <strong>{formatTime(currentSnapshot?.generated_at)}</strong></span>
              {currentSnapshot && <span className="font-mono text-[10px]">版本 {currentSnapshot.data_version.slice(0, 10)}…</span>}
            </div>
          </div>
          <div className="bi-head-actions">
            {dashboards.length > 0 && (
              <select
                className="bi-select bi-select-dash"
                aria-label="切换已保存看板"
                value={dashboardId || ''}
                disabled={busy || editOpen}
                onChange={(event) => {
                  const next = event.target.value
                  if (!next || next === dashboardId) return
                  if (dirty && !window.confirm('当前有未保存的更改，切换看板将丢弃这些更改。继续？')) return
                  void openDashboard(next)
                }}
              >
                {dashboards.map((item) => (
                  <option key={item.dashboard_id} value={item.dashboard_id}>{item.name}</option>
                ))}
              </select>
            )}
            <button className="bi-btn bi-btn-ghost" onClick={() => setEditOpen(true)} disabled={!currentSpec || busy || !currentSnapshot}>
              <Pencil size={13} /> 编辑看板
            </button>
            <button className="bi-btn bi-btn-ghost" onClick={() => void refreshDashboard()} disabled={!currentSpec || busy}>
              <RefreshCw size={13} className={refreshing ? 'animate-spin' : ''} /> 刷新模板
            </button>
            <button
              className="bi-btn bi-btn-ghost"
              onClick={() => {
                if (dirty && !window.confirm('当前有未保存的更改，仍要新建看板吗？')) return
                void startDraft(true)
              }}
              disabled={busy || phase !== 'dashboard'}
            >
              <Plus size={13} /> 新建看板
            </button>
            <button className="bi-btn bi-btn-primary" onClick={() => setReportOpen(true)} disabled={!currentSnapshot}>
              <FileDown size={13} /> 导出报告
            </button>
            {dirty && (
              <button className="bi-btn bi-btn-save" onClick={() => void saveDashboard()} disabled={busy}>
                {saving ? <Loader2 size={13} className="animate-spin" /> : <Save size={13} />}
                {saving ? '保存中…' : '保存看板'}
              </button>
            )}
          </div>
        </header>

        {notice && (
          <div className={`bi-notice bi-notice-${notice.tone}`} role="status">
            {notice.tone === 'error' ? <AlertTriangle size={14} /> : notice.tone === 'success' ? <CheckCircle2 size={14} /> : <ShieldCheck size={14} />}
            <span>{notice.text}</span>
            <button onClick={() => setNotice(null)} aria-label="关闭提示"><X size={13} /></button>
          </div>
        )}

        {updateAvailable && (
          <div className="bi-refresh-banner">
            <div>
              <strong><AlertTriangle size={15} /> 数据版本已变化，需要刷新</strong>
              <p>旧快照已标记为过期，不会冒充当前结果。点击“刷新模板”后，本地引擎将按当前数据版本重新鉴权、重算并冻结新快照。</p>
            </div>
            <button className="bi-btn bi-btn-primary" onClick={() => void refreshDashboard()} disabled={busy}>
              <RefreshCw size={14} className={refreshing ? 'animate-spin' : ''} /> 刷新模板并重算
            </button>
          </div>
        )}

        {validation && validation.ok === false && !remap && (
          <div className="bi-refresh-banner bi-banner-error">
            <div>
              <strong><AlertTriangle size={15} /> 当前规格未通过执行前校验</strong>
              <p>{validation.message || validation.code || '规格与当前数据不匹配'}（{validation.code || 'invalid_spec'}）。旧快照不会用于展示或导出。</p>
            </div>
            <button className="bi-btn bi-btn-primary" onClick={() => void refreshDashboard()} disabled={busy}>
              <RefreshCw size={14} /> 刷新模板
            </button>
          </div>
        )}

        {!currentSnapshot && !updateAvailable && (!validation || validation.ok !== false) && (
          <div className="bi-panel bi-state-panel">
            <AlertTriangle size={22} className="text-amber-600" />
            <h3>当前没有可展示的有效快照</h3>
            <p>{SNAPSHOT_REASON_TEXT[snapshotState.reason || 'no_snapshot'] || `快照不可用（${snapshotState.reason || 'unknown'}）。`}</p>
            <p className="text-[11px] text-slate-500">旧报表不会冒充刷新结果。请重新鉴权并刷新后再查看或导出。</p>
            <button className="bi-btn bi-btn-primary" onClick={() => void refreshDashboard()} disabled={busy}>
              <RefreshCw size={14} /> 重新鉴权并刷新模板
            </button>
          </div>
        )}

        {spec && schema && (
          <section className="bi-filterbar" aria-label="看板筛选区">
            <div className="bi-filter-title"><Filter size={14} /><span>筛选联动</span></div>
            <label className="bi-filter-group">
              <span>月份</span>
              <select
                className="bi-select"
                aria-label="选择月份"
                value={spec.filters?.month || ''}
                disabled={busy || !currentSnapshot}
                onChange={(event) => changeFilters({ month: event.target.value })}
              >
                {months.map((month) => <option key={month} value={month}>{month}</option>)}
              </select>
            </label>
            <div className="bi-filter-group">
              <span>区域</span>
              <div className="bi-chips">
                <button
                  className={`bi-chip ${selectedRegions.length === 0 ? 'is-active' : ''}`}
                  aria-pressed={selectedRegions.length === 0}
                  onClick={() => changeFilters({ regions: [] })}
                  disabled={busy || !currentSnapshot}
                >全部区域</button>
                {regions.map((region) => (
                  <button
                    key={region}
                    className={`bi-chip ${selectedRegions.includes(region) ? 'is-active' : ''}`}
                    aria-pressed={selectedRegions.includes(region)}
                    onClick={() => toggleFilterMember('regions', region)}
                    disabled={busy || !currentSnapshot}
                  >{region}</button>
                ))}
              </div>
            </div>
            <div className="bi-filter-group">
              <span>渠道</span>
              <div className="bi-chips">
                <button
                  className={`bi-chip ${selectedChannels.length === 0 ? 'is-active' : ''}`}
                  aria-pressed={selectedChannels.length === 0}
                  onClick={() => changeFilters({ channels: [] })}
                  disabled={busy || !currentSnapshot}
                >全部渠道</button>
                {channels.map((channel) => (
                  <button
                    key={channel}
                    className={`bi-chip ${selectedChannels.includes(channel) ? 'is-active' : ''}`}
                    aria-pressed={selectedChannels.includes(channel)}
                    onClick={() => toggleFilterMember('channels', channel)}
                    disabled={busy || !currentSnapshot}
                  >{channel}</button>
                ))}
              </div>
            </div>
            <div className="ml-auto flex items-center gap-2">
              {previewing && <span className="bi-computing"><Loader2 size={12} className="animate-spin" /> 本地重算中…</span>}
              <button className="bi-btn bi-btn-ghost bi-btn-sm" onClick={resetFilters} disabled={busy || !currentSnapshot}>
                <RotateCcw size={12} /> 重置
              </button>
              <button className="bi-btn bi-btn-ghost bi-btn-sm" onClick={() => void saveDashboard()} disabled={!dirty || busy}>
                <Save size={12} /> 保存
              </button>
            </div>
            <div className="bi-filter-note">
              <span>统计粒度：{currentSnapshot?.grain_label || '订单明细行'} · 有效明细 {currentSnapshot?.scope_valid_line_count ?? '—'} 行 · 已剔取消 {currentSnapshot?.scope_cancelled_line_count ?? '—'} 行。</span>
              <span>{scope?.filter_description?.comparison_rule || '同比/环比在同维度筛选下取上年同月/上月，月份筛选不提前裁掉对比期。'} 点击趋势点、贡献条或变化明细行也可联动筛选。</span>
            </div>
          </section>
        )}

        {currentSnapshot && currentSpec && (
          <>
            <div className="bi-grid">
              {(spec.layout || currentSnapshot.layout || []).map((item: string) => {
                if (item === 'cards') {
                  return (
                    <section key="cards" className="bi-kpis bi-grid-full" aria-label="核心指标卡" style={{ gridTemplateColumns: currentMetrics.length <= 4 ? `repeat(${Math.max(1, currentMetrics.length)}, minmax(0, 1fr))` : 'repeat(3, minmax(0, 1fr))' }}>
                      {currentMetrics.map((metricId) => {
                        const metric = currentSnapshot.metrics?.[metricId]
                        if (!metric) return null
                        const mom = currentSnapshot.comparisons?.mom?.metrics?.[metricId]
                        const yoy = currentSnapshot.comparisons?.yoy?.metrics?.[metricId]
                        return (
                          <article key={metricId} className={`bi-kpi ${isWarnMetric(metric) ? 'is-warn' : ''}`} title={metric.formula}>
                            <div className="bi-kpi-top">
                              <span className="bi-kpi-name">{metric.name}</span>
                              <span className={`bi-status ${isWarnMetric(metric) ? 'is-warn' : metric.status === 'zero' ? 'is-zero' : 'is-ok'}`}>{statusText(metric)}</span>
                            </div>
                            <div className="bi-kpi-value">
                              <span className="tabular-nums">{metric.status === 'missing_data' || metric.status === 'not_comparable' ? '—' : metric.value}</span>
                              <small>{metric.unit}</small>
                            </div>
                            <div className="bi-kpi-compare">
                              <div>
                                <span>环比 <em>{currentSnapshot.comparisons?.mom?.month || '上月'}</em></span>
                                <strong className={mom?.status === 'ok' ? 'is-up' : 'is-muted'} title={mom?.reason_text || `上月基期 ${mom?.base_value ?? '—'}`}>
                                  {mom?.display || '不可比'}
                                </strong>
                              </div>
                              <div>
                                <span>同比 <em>{currentSnapshot.comparisons?.yoy?.month || '上年同月'}</em></span>
                                <strong className={yoy?.status === 'ok' ? 'is-up' : 'is-muted'} title={yoy?.reason_text || `上年同期基期 ${yoy?.base_value ?? '—'}`}>
                                  {yoy?.display || '不可比'}
                                </strong>
                              </div>
                            </div>
                            {(!metric.complete || metric.status === 'missing_data' || metric.status === 'not_comparable') && (
                              <div className="bi-kpi-note" title={metric.reason_text || '输入不完整'}>{metric.reason_text || '输入不完整'}</div>
                            )}
                          </article>
                        )
                      })}
                    </section>
                  )
                }
                const chart = currentSpec.charts?.find((candidate: any) => candidate.id === item)
                const data = chartById(currentSnapshot, item)
                if (!chart || !data) return null
                const title = chartTitle(chart, currentSnapshot)
                if (data.kind === 'trend') {
                  const trend = data.value
                  const figure = buildTrendFigure(trend, currentSnapshot.scope.month)
                  return (
                    <section key={item} className="bi-panel bi-chart-panel bi-col-7" data-chart-id={item} data-chart-type="trend">
                      <div className="bi-panel-head">
                        <div>
                          <h2>{title}</h2>
                          <p>单位：{trend.unit} · 窗口 {trend.window === 'last12' ? '近 12 个月' : '全部已观测月份'} · {trend.start} 至 {trend.end} · 实际绘制 {trend.points.length} 个月</p>
                        </div>
                        <span className="bi-panel-hint">点击数据点按月筛选</span>
                      </div>
                      <PlotlyChart
                        spec={figure}
                        height={compactViewport ? 238 : 268}
                        chartId={`bi-chart-${item}`}
                        onPointClick={(point) => onTrendClick(item, point)}
                      />
                      <div className="bi-legend-row">
                        <span><i className="bi-dot bi-dot-line" /> {trend.metric_name}（{trend.unit}）</span>
                        <span><i className="bi-dot bi-dot-partial" /> 部分数据（仍展示数值，不计算增长率）</span>
                        <span><i className="bi-dot bi-dot-missing" /> 仅绘制实际观测月份（缺失月份不补点、不占位）</span>
                      </div>
                    </section>
                  )
                }
                if (data.kind === 'contribution') {
                  const contribution = data.value
                  const dims: ('region' | 'channel')[] = Object.keys(contribution.dimensions || {}).filter(
                    (key): key is 'region' | 'channel' => key === 'region' || key === 'channel'
                  )
                  return (
                    <section key={item} className="bi-panel bi-chart-panel bi-col-5" data-chart-id={item} data-chart-type="contribution">
                      <div className="bi-panel-head">
                        <div>
                          <h2>{title}</h2>
                          <p>单位：{contribution.unit} · 当前月份 {contribution.month || currentSnapshot.scope.month} · 点击条形联动筛选</p>
                        </div>
                      </div>
                      <div className="bi-contrib-stack">
                        {dims.map((dimension) => {
                          const dim = contribution.dimensions[dimension]
                          const totalText = dim.total_status === 'ok' || dim.total_status === 'zero'
                            ? `合计 ${dim.total_display} ${contribution.unit}`
                            : '合计不完整，占比不可比'
                          return (
                            <div key={dimension} className="bi-contrib-block">
                              <div className="bi-subhead">
                                <strong>{dim.label || (dimension === 'region' ? '区域' : '渠道')}贡献排行</strong>
                                <span>{totalText}</span>
                              </div>
                              {(dim.entries || []).length === 0 ? (
                                <div className="bi-empty">
                                  {dim.total_status === 'zero'
                                    ? '本期该维度为真实零值切片，无正合计可计算贡献占比'
                                    : dim.total_status === 'missing_data'
                                      ? '本期该维度缺数据（所选月份位于数据覆盖区间之外）'
                                      : '本期该维度暂无可用记录'}
                                </div>
                              ) : (
                                <PlotlyChart
                                  spec={buildContributionFigure(contribution, dimension)}
                                  height={
                                    compactViewport
                                      ? Math.max(96, (dim.entries || []).length * 24 + 32)
                                      : Math.max(138, (dim.entries || []).length * 44 + 44)
                                  }
                                  chartId={`bi-chart-${item}-${dimension}`}
                                  onPointClick={(point) => onContributionClick(item, dimension, point)}
                                />
                              )}
                              {(dim.share_status !== 'ok' || dim.total_complete === false) && (
                                <div className="bi-inline-note">{dim.share_note || '部分输入缺失，贡献占比暂不可比。'}</div>
                              )}
                            </div>
                          )
                        })}
                        {contribution.note && <p className="bi-footnote">{contribution.note}</p>}
                      </div>
                    </section>
                  )
                }
                if (data.kind === 'changes') {
                  const changes = data.value
                  const rows = changeRowsFor(changes)
                  return (
                    <section key={item} className="bi-panel bi-chart-panel bi-col-12" data-chart-id={item} data-chart-type="changes">
                      <div className="bi-panel-head">
                        <div>
                          <h2>{title}</h2>
                          <p>{changes.month || currentSnapshot.scope.month} 较 {changes.previous_month || '上月'} · 单位：{changes.unit} · 共 {rows.length} 个分组（候选 {changes.total_candidates ?? rows.length}）</p>
                        </div>
                        <span className="bi-panel-hint">点击行按该分组联动筛选；仅事实描述，不推断原因</span>
                      </div>
                      {rows.length === 0 ? (
                        <div className="bi-empty">当前筛选下暂无重点变化分组</div>
                      ) : (
                        <div className="bi-table-wrap scroll-thin">
                          <table className="bi-table">
                            <thead>
                              <tr>
                                <th>区域 / 渠道</th>
                                <th className="text-right">本月 {changes.metric_name}</th>
                                <th className="text-right">上月值</th>
                                <th className="text-right">变化额</th>
                                <th className="text-right">环比变化</th>
                                <th>状态</th>
                              </tr>
                            </thead>
                            <tbody>
                              {rows.map((row) => {
                                const selectedRow =
                                  selectedRegions.length === 1 && selectedRegions[0] === row.region &&
                                  selectedChannels.length === 1 && selectedChannels[0] === row.channel
                                return (
                                  <tr
                                    key={row.key}
                                    className={selectedRow ? 'is-selected' : ''}
                                    onClick={() => applyChangeRow(row)}
                                    tabIndex={0}
                                    onKeyDown={(event) => {
                                      if (event.key === 'Enter' || event.key === ' ') {
                                        event.preventDefault()
                                        applyChangeRow(row)
                                      }
                                    }}
                                    title={`点击按 ${row.key} 联动筛选`}
                                  >
                                    <td className="font-medium text-slate-800">{row.key}</td>
                                    <td className="text-right tabular-nums">{row.current_display}</td>
                                    <td className="text-right tabular-nums">{row.previous_display || '—'}</td>
                                    <td className={`text-right tabular-nums ${row.delta_numeric !== null && row.delta_numeric > 0 ? 'text-teal-700' : row.delta_numeric !== null && row.delta_numeric < 0 ? 'text-rose-700' : ''}`}>{row.delta_display || '—'}</td>
                                    <td className={`text-right tabular-nums ${row.mom_status === 'ok' ? 'text-slate-800' : 'text-amber-700'}`} title={row.mom_reason_text || ''}>{row.mom_display || '不可比'}</td>
                                    <td>
                                      <span className={`bi-status ${row.current_status === 'ok' || row.current_status === 'zero' ? (row.current_complete ? 'is-ok' : 'is-warn') : 'is-warn'}`}>
                                        {row.current_status === 'missing_data' ? '缺数据' : row.current_complete ? '完整' : '部分数据'}
                                      </span>
                                    </td>
                                  </tr>
                                )
                              })}
                            </tbody>
                          </table>
                        </div>
                      )}
                      {changes.note && <p className="bi-footnote">{changes.note}</p>}
                    </section>
                  )
                }
                return null
              })}
            </div>

            <div className="bi-insight-grid">
              <section className="bi-panel bi-insight-panel">
                <div className="bi-panel-head">
                  <div>
                    <h2>经营解读 <small>本地模板 · 有据可查</small></h2>
                    <p>仅复述同一冻结快照中的数值与事实性变化，不将相关表述为因果；完整追溯见报告。</p>
                  </div>
                  <span className="bi-panel-hint">叙事版本 {currentSnapshot.narrative_version || 'local-template'}</span>
                </div>
                <ol className="bi-insight-list">
                  {(currentSnapshot.insights || []).map((line, index) => <li key={index}>{line}</li>)}
                </ol>
              </section>
              <section className="bi-panel bi-insight-panel">
                <div className="bi-panel-head">
                  <div>
                    <h2>口径与限制</h2>
                    <p>缺成本/目标/分母不推测指标；缺失、真实零与不可比状态分离。</p>
                  </div>
                </div>
                <ul className="bi-limit-list">
                  {(currentSnapshot.limitations || []).map((line, index) => <li key={index}>{line}</li>)}
                </ul>
                <div className="bi-snapshot-foot">
                  <span>冻结快照 <code>{currentSnapshot.snapshot_id}</code></span>
                  <span>可追溯数字 {currentSnapshot.trace?.length || 0} 条</span>
                  <span>默认导出仅汇总，不含原始行、隐藏字段、密钥或聊天历史</span>
                </div>
              </section>
            </div>
          </>
        )}
      </div>

      {editOpen && currentSpec && meta && (
        <div className="bi-drawer-backdrop" onClick={() => setEditOpen(false)}>
          <aside className="bi-drawer scroll-thin" aria-label="编辑看板" onClick={(event) => event.stopPropagation()}>
            <header className="bi-drawer-head">
              <div>
                <div className="bi-eyebrow">声明式规格编辑</div>
                <h2>编辑看板</h2>
              </div>
              <button className="bi-icon-btn" onClick={() => setEditOpen(false)} aria-label="关闭编辑面板"><X size={17} /></button>
            </header>
            <div className="bi-drawer-body">
              <section className="bi-edit-section">
                <h3>看板名称</h3>
                <input className="bi-input" value={currentSpec.name || ''} maxLength={60} onChange={(event) => editName(event.target.value)} aria-label="看板名称" />
                <p className="bi-edit-tip">名称只影响展示与报告标题；保存后持久化到本地。</p>
              </section>

              <section className="bi-edit-section">
                <h3>指标卡 <span>{currentMetrics.length} / 6</span></h3>
                <p className="bi-edit-tip">勾选增删或替换指标，使用箭头调整卡片顺序；每次修改立即本地重算预览，不调用 LLM。</p>
                <div className="bi-edit-list">
                  {currentMetrics.map((metricId, index) => {
                    const metric = meta.metrics.find((item) => item.id === metricId)
                    return (
                      <div key={metricId} className="bi-edit-row">
                        <label className="bi-edit-check">
                          <input type="checkbox" checked onChange={() => toggleMetric(metricId)} disabled={busy} />
                          <span><strong>{metric?.name || metricId}</strong><small>{metric?.unit}</small></span>
                        </label>
                        <div className="bi-edit-actions">
                          <button onClick={() => moveMetric(metricId, -1)} disabled={busy || index === 0} aria-label={`上移指标 ${metric?.name || metricId}`}><ArrowUp size={13} /></button>
                          <button onClick={() => moveMetric(metricId, 1)} disabled={busy || index === currentMetrics.length - 1} aria-label={`下移指标 ${metric?.name || metricId}`}><ArrowDown size={13} /></button>
                        </div>
                      </div>
                    )
                  })}
                  {meta.metrics.filter((item) => !currentMetrics.includes(item.id)).map((metric) => (
                    <div key={metric.id} className="bi-edit-row is-available">
                      <label className="bi-edit-check">
                        <input type="checkbox" checked={false} onChange={() => toggleMetric(metric.id)} disabled={busy} />
                        <span><strong>{metric.name}</strong><small>{metric.unit} · {metric.formula?.slice(0, 28)}{metric.formula && metric.formula.length > 28 ? '…' : ''}</small></span>
                      </label>
                      <button className="bi-mini-add" onClick={() => toggleMetric(metric.id)} disabled={busy} aria-label={`添加指标 ${metric.name}`}><Plus size={13} /></button>
                    </div>
                  ))}
                </div>
              </section>

              <section className="bi-edit-section">
                <h3>布局重排 <span>{currentSpec.layout?.length || 0} 个区块</span></h3>
                <p className="bi-edit-tip">按顺序上下调整指标卡组与图表组件在首屏的排列。</p>
                <div className="bi-layout-list">
                  {(currentSpec.layout || []).map((itemId: string, index: number) => {
                    const chart = currentSpec.charts.find((candidate: any) => candidate.id === itemId)
                    const label = itemId === 'cards'
                      ? '指标卡组'
                      : `${CHART_TYPES.find((type) => type.id === chart?.type)?.label || chart?.type || '图表'} · ${chart ? defaultChartTitle(chart, meta, currentSnapshot) : itemId}`
                    return (
                      <div key={itemId} className="bi-layout-row">
                        <span className="bi-layout-index">{index + 1}</span>
                        {itemId === 'cards' ? <LayoutDashboard size={14} /> : <BarChart3 size={14} />}
                        <span className="min-w-0 flex-1 truncate text-[11.5px] font-medium text-slate-700">{label}</span>
                        <div className="bi-edit-actions">
                          <button onClick={() => moveLayout(itemId, -1)} disabled={busy || index === 0} aria-label={`上移 ${label}`}><ArrowUp size={13} /></button>
                          <button onClick={() => moveLayout(itemId, 1)} disabled={busy || index === (currentSpec.layout?.length || 0) - 1} aria-label={`下移 ${label}`}><ArrowDown size={13} /></button>
                        </div>
                      </div>
                    )
                  })}
                </div>
              </section>

              <section className="bi-edit-section">
                <div className="flex items-center justify-between gap-2">
                  <h3>图表组件 <span>{currentSpec.charts?.length || 0} / 6</span></h3>
                  <button className="bi-btn bi-btn-ghost bi-btn-sm" onClick={addChart} disabled={busy || (currentSpec.charts?.length || 0) >= 6}>
                    <Plus size={12} /> 新增图表
                  </button>
                </div>
                <p className="bi-edit-tip">支持增删、替换指标与图表类型（月度趋势 / 贡献排行 / 重点变化明细）。图表只声明类型与指标 ID，由通用本地引擎渲染。</p>
                <div className="bi-edit-list">
                  {(currentSpec.charts || []).map((chart: any, index: number) => (
                    <div key={chart.id} className="bi-chart-edit-card">
                      <div className="flex items-center justify-between gap-2">
                        <strong>{defaultChartTitle(chart, meta, currentSnapshot)}</strong>
                        <button
                          className="bi-icon-btn bi-icon-danger"
                          onClick={() => removeChart(chart.id)}
                          disabled={busy || currentSpec.charts.length <= 1}
                          aria-label={`删除图表 ${defaultChartTitle(chart, meta, currentSnapshot)}`}
                          title={(currentSpec.charts.length <= 1 ? '至少保留 1 个图表 · ' : '') + '删除图表'}
                        ><Trash2 size={14} /></button>
                      </div>
                      <div className="bi-chart-edit-grid">
                        <label>
                          <span>图表类型</span>
                          <select className="bi-select" value={chart.type} disabled={busy} onChange={(event) => updateChartType(chart.id, event.target.value)} aria-label={`图表 ${index + 1} 类型`}>
                            {CHART_TYPES.map((type) => <option key={type.id} value={type.id}>{type.label}</option>)}
                          </select>
                        </label>
                        <label>
                          <span>指标 ID</span>
                          <select className="bi-select" value={chart.metric} disabled={busy} onChange={(event) => updateChartMetric(chart.id, event.target.value)} aria-label={`图表 ${index + 1} 指标`}>
                            {meta.metrics.map((metric) => <option key={metric.id} value={metric.id}>{metric.name}</option>)}
                          </select>
                        </label>
                      </div>
                      <div className="bi-chart-id">组件 ID <code>{chart.id}</code></div>
                    </div>
                  ))}
                </div>
              </section>
            </div>
            <footer className="bi-drawer-foot">
              <button className="bi-btn bi-btn-ghost" onClick={abandonEdits} disabled={busy}>
                <RotateCcw size={13} /> 放弃更改
              </button>
              <div className="ml-auto flex items-center gap-2">
                <button className="bi-btn bi-btn-ghost" onClick={() => setEditOpen(false)} disabled={busy}>完成</button>
                <button className="bi-btn bi-btn-save" onClick={() => void saveDashboard()} disabled={busy}>
                  {saving ? <Loader2 size={13} className="animate-spin" /> : <Save size={13} />} 保存看板
                </button>
              </div>
            </footer>
          </aside>
        </div>
      )}

      {remap && (
        <div className="bi-report-overlay" role="dialog" aria-modal="true" aria-label="字段重映射">
          <div className="bi-remap-modal">
            <header className="bi-report-head">
              <div>
                <div className="bi-eyebrow">数据集结构变化 · 执行前校验</div>
                <h2 className="bi-report-heading">重新映射字段</h2>
              </div>
              <span className="bi-local-badge"><AlertTriangle size={12} /> 旧快照未复用</span>
            </header>
            <div className="bi-remap-body scroll-thin">
              <p className="text-[12px] leading-relaxed text-slate-600">
                当前数据集缺少已保存规格所需的字段（可能已重命名或删列）。请为下列语义角色选择当前列；应用后会重新校验字段类型与唯一性、按当前数据版本重算并冻结新快照。
              </p>
              {remap.message && <div className="bi-alert bi-alert-error mt-3"><AlertTriangle size={14} /><span>{remap.message}</span></div>}
              <div className="bi-remap-grid">
                {remap.fields.map((field) => {
                  const options = (schema?.columns || []).map((column) => column.name)
                  const required = Boolean(schema?.roles?.[field.role]?.required)
                  return (
                    <label key={field.role} className="bi-remap-row">
                      <span>
                        <strong>{field.label || field.role}</strong>
                        <small>角色 <code>{field.role}</code>{required ? ' · 必填' : ' · 可选'} · 原映射 {field.mapped || '空'}</small>
                      </span>
                      <select
                        className="bi-select"
                        value={remap.selection[field.role] || ''}
                        disabled={remapping}
                        onChange={(event) => setRemap({ ...remap, selection: { ...remap.selection, [field.role]: event.target.value } })}
                        aria-label={`${field.label || field.role} 映射列`}
                      >
                        <option value="">{required ? '请选择当前列…' : '（不映射）'}</option>
                        {options.map((option) => (
                          <option key={option} value={option}>{option}{(remap.candidates?.[field.role] || []).includes(option) ? '（建议）' : ''}</option>
                        ))}
                      </select>
                    </label>
                  )
                })}
              </div>
              <p className="mt-3 text-[10.5px] leading-relaxed text-slate-500">
                字段映射只保存列名与角色对应关系，不读取、不展示、不外发明细值。若映射后类型不符合口径，校验会再次阻止执行。
              </p>
            </div>
            <footer className="bi-report-foot">
              <div className="flex-1 text-[11px] text-slate-500">不应用重映射也可以取消；取消后不会把旧快照冒充为可用结果。</div>
              <button className="bi-btn bi-btn-ghost" onClick={() => setRemap(null)} disabled={remapping}>暂不处理</button>
              <button className="bi-btn bi-btn-primary" onClick={() => void applyRemap()} disabled={remapping}>
                {remapping ? <Loader2 size={14} className="animate-spin" /> : <Check size={14} />}
                {remapping ? '正在校验并重算…' : '应用重映射并重算'}
              </button>
            </footer>
          </div>
        </div>
      )}

      {reportOpen && currentSnapshot && (
        <BiReportDialog snapshot={currentSnapshot} onClose={() => setReportOpen(false)} />
      )}
    </div>
  )
}

type BiChangesRow = {
  key: string
  region: string
  channel: string
  current_value: number
  current_display: string
  current_status: string
  current_complete: boolean
  previous_value: number | null
  previous_display: string
  previous_status: string
  delta_numeric: number | null
  delta_display: string
  mom_status: string
  mom_display: string
  mom_reason?: string | null
  mom_reason_text?: string | null
  filters: { month: string; regions: string[]; channels: string[] }
}

function metricTextFallback(id: string): string {
  const map: Record<string, string> = {
    net_sales: '金额或退款额为空的行不计入对应求和并标记部分数据；窗内未观测月份显式筛选时按空切片真实零处理，趋势不补点；窗外为缺数据。',
    orders: '有效订单号去重；订单号为空的行计入缺行提示且不猜测订单号；全额退款仍计入订单量。',
    avg_order_value: '去重订单量为零或输入不完整时不可比，不除以零；全额退款稀释客单价并明示。',
    purchasing_customers: '有效客户标识去重；客户标识为空时不猜测，输入不完整会标记并影响增长率可比性。'
  }
  return map[id] || '缺失值不推测；输入不完整或零分母时明确标记不可比及原因。'
}

function formatDraftFilters(filters: unknown): string {
  if (!filters || typeof filters !== 'object') return '全部区域 · 全部渠道'
  const value = filters as Record<string, unknown>
  const parts: string[] = []
  for (const [key, raw] of Object.entries(value)) {
    const labels: Record<string, string> = { regions: '区域', channels: '渠道', month: '月份' }
    parts.push(`${labels[key] || key}：${summaryList(raw)}`)
  }
  return parts.join(' · ') || '全部区域 · 全部渠道'
}
