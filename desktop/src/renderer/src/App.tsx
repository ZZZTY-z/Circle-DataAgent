import { useCallback, useEffect, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { AlertCircle, Coins, FileDown, LayoutDashboard, Loader2, MessageSquarePlus, Printer, RefreshCw, Upload } from 'lucide-react'

import { api, downloadNotebook, restartBackend, streamChat } from './api'
import type {
  Artifact,
  AuditEntry,
  ClarificationAnswer,
  ClarificationRequest,
  CleanReport,
  ConsentGrant,
  ConsentMetrics,
  ConsentRequest,
  Dataset,
  Health,
  Message,
  PrivacyLevel,
  Profile,
  Proposal,
  Settings,
  Usage
} from './types'
import { formatCleanReport, nf, qualityTone, tr, uid } from './lib/utils'
import { TitleBar } from './components/TitleBar'
import { Sidebar } from './components/Sidebar'
import { EmptyState } from './components/EmptyState'
import { MessageRow } from './components/MessageRow'
import { ProposalRail } from './components/ProposalRail'
import { Composer } from './components/Composer'
import { RightPanel } from './components/RightPanel'
import { SettingsModal } from './components/SettingsModal'
import { MemoryPanel } from './components/MemoryPanel'
import { ConsentPanel } from './components/Consent'
import { DataPreview } from './components/DataPreview'
import { Modal } from './components/Modal'
import { ChartCard, TableCard } from './components/ChartCard'
import { DbImportModal } from './components/DbImportModal'
import { ModelRunnerModal } from './components/ModelRunnerModal'
import { BiWorkspace } from './components/bi/BiWorkspace'
import type { CatalogEntry } from './lib/modelCatalog'
import {
  DISCLOSURE_WITHDRAWN,
  linkConversation,
  readConversation,
  removeConversation,
  resolveConversationId,
  unlinkConversation,
  writeConversation
} from './lib/conversationStore'

function asPrivacyLevel(value: string | null | undefined): PrivacyLevel {
  return value === 'L1' || value === 'L2' ? value : 'L0'
}

export default function App() {
  const { t, i18n } = useTranslation()
  const locale = i18n.language

  const [health, setHealth] = useState<Health | null>(null)
  const [appInfo, setAppInfo] = useState<{
    version: string
    build_id: string
    built_at: string
    packaged: boolean
  } | null>(null)
  const [datasets, setDatasets] = useState<Dataset[]>([])
  const [toolCount, setToolCount] = useState(0)
  const [activeId, setActiveId] = useState<string | null>(null)
  const [profile, setProfile] = useState<Profile | null>(null)
  const [insights, setInsights] = useState<{ zh: string[]; en: string[] } | null>(null)
  const [suggestions, setSuggestions] = useState<Proposal[]>([])
  const [messages, setMessages] = useState<Message[]>([])
  const [artifactsMap, setArtifactsMap] = useState<Record<string, Artifact>>({})
  const [usage, setUsage] = useState<Usage | null>(null)
  const [audit, setAudit] = useState<AuditEntry[]>([])
  const [privacyLevel, setPrivacyLevel] = useState<PrivacyLevel>('L0')
  const [consentRequests, setConsentRequests] = useState<ConsentRequest[]>([])
  const [consentGrants, setConsentGrants] = useState<ConsentGrant[]>([])
  const [consentMetrics, setConsentMetrics] = useState<ConsentMetrics | null>(null)

  const [streaming, setStreaming] = useState(false)
  const [loadingDataset, setLoadingDataset] = useState(false)
  const [showProposals, setShowProposals] = useState(true)
  const [refreshingProposals, setRefreshingProposals] = useState(false)
  const [demoBusy, setDemoBusy] = useState(false)
  const [busy, setBusy] = useState(false)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [memoryOpen, setMemoryOpen] = useState(false)
  const [dbOpen, setDbOpen] = useState(false)
  const [biOpen, setBiOpen] = useState(false)
  const [runnerEntry, setRunnerEntry] = useState<CatalogEntry | null>(null)
  const [expanded, setExpanded] = useState<Artifact | null>(null)
  const [toastMsg, setToastMsg] = useState<string | null>(null)
  const [backendError, setBackendError] = useState<string | null>(null)
  const [dragging, setDragging] = useState(false)

  const fileRef = useRef<HTMLInputElement>(null)
  const scrollRef = useRef<HTMLDivElement>(null)
  const abortRef = useRef<AbortController | null>(null)
  const streamingRef = useRef(false)
  const toastTimer = useRef<number | null>(null)
  const bootedRef = useRef(false)
  const createdDatasetRef = useRef<Dataset | null>(null)
  const createdReportRef = useRef<CleanReport | null>(null)
  const messagesRef = useRef<Message[]>([])
  const datasetsRef = useRef<Dataset[]>([])
  const activeIdRef = useRef<string | null>(null)
  const activeConversationIdRef = useRef<string | null>(null)
  const conversationSaveTimerRef = useRef<number | null>(null)
  const datasetLoadSequenceRef = useRef(0)
  const activeGrantIdsRef = useRef<Set<string>>(new Set())
  const consentRefreshSeqRef = useRef(0)

  const flushConversation = useCallback(() => {
    if (conversationSaveTimerRef.current !== null) {
      window.clearTimeout(conversationSaveTimerRef.current)
      conversationSaveTimerRef.current = null
    }
    const conversationId = activeConversationIdRef.current
    if (conversationId) writeConversation(conversationId, messagesRef.current)
  }, [])

  const updateMessages = useCallback((update: Message[] | ((previous: Message[]) => Message[])) => {
    const next = typeof update === 'function' ? update(messagesRef.current) : update
    messagesRef.current = next
    setMessages(next)

    const conversationId = activeConversationIdRef.current
    if (conversationId) {
      if (conversationSaveTimerRef.current !== null) {
        window.clearTimeout(conversationSaveTimerRef.current)
      }
      const snapshot = [...next]
      conversationSaveTimerRef.current = window.setTimeout(() => {
        writeConversation(conversationId, snapshot)
        conversationSaveTimerRef.current = null
      }, 350)
    }
  }, [])

  const updateDatasets = useCallback((update: Dataset[] | ((previous: Dataset[]) => Dataset[])) => {
    const next = typeof update === 'function' ? update(datasetsRef.current) : update
    datasetsRef.current = next
    setDatasets(next)
  }, [])

  /**
   * Pending requests (including their outbound preview) and grants are fetched
   * into React state only. They are deliberately never written to the
   * conversation store, localStorage, audit/trace output or logs.
   */
  const refreshConsent = useCallback(async () => {
    const sequence = ++consentRefreshSeqRef.current
    const [requestsResult, grantsResult, metricsResult] = await Promise.allSettled([
      api.consentRequests(),
      api.consentGrants(),
      api.consentMetrics()
    ])
    // An older pre-approval poll must not overwrite a newer grant snapshot.
    if (sequence !== consentRefreshSeqRef.current) return
    if (requestsResult.status === 'fulfilled') {
      const list = requestsResult.value.requests
      setConsentRequests(Array.isArray(list) ? list : [])
    }
    if (grantsResult.status === 'fulfilled') {
      const list = grantsResult.value.grants
      const normalized = Array.isArray(list)
        ? list.map((grant) => ({ ...grant, id: grant.id || grant.grant_id || '' }))
        : []
      const now = Date.now()
      const activeIds = new Set(
        normalized
          .filter((grant) => !grant.revoked_at && Date.parse(grant.expires_at) > now)
          .map((grant) => grant.id)
      )
      // A grant can disappear by explicit revocation or by server-clock expiry.
      // In either case, erase every memory-only reply that may contain its data.
      const withdrawn = Array.from(activeGrantIdsRef.current).some((id) => !activeIds.has(id))
      activeGrantIdsRef.current = activeIds
      if (withdrawn) {
        updateMessages((previous) =>
          previous.map((message) =>
            message.disclosureDerived
              ? { ...message, content: DISCLOSURE_WITHDRAWN, disclosureDerived: false }
              : message
          )
        )
      }
      setConsentGrants(normalized)
    }
    if (metricsResult.status === 'fulfilled') {
      const next = metricsResult.value.metrics
      setConsentMetrics(next && typeof next === 'object' ? next : null)
    }
  }, [updateMessages])

  useEffect(() => () => flushConversation(), [flushConversation])

  useEffect(() => {
    if (!activeId || !profile) setBiOpen(false)
  }, [activeId, profile])

  const pushToast = useCallback((message: string) => {
    if (toastTimer.current) window.clearTimeout(toastTimer.current)
    setToastMsg(message)
    toastTimer.current = window.setTimeout(() => setToastMsg(null), 3400)
  }, [])

  const loadDataset = useCallback(
    async (id: string) => {
      flushConversation()
      setBiOpen(false)
      const conversationId = resolveConversationId(id, datasetsRef.current)
      const sameConversation = activeConversationIdRef.current === conversationId
      const sequence = datasetLoadSequenceRef.current + 1
      datasetLoadSequenceRef.current = sequence
      activeIdRef.current = id
      activeConversationIdRef.current = conversationId
      setActiveId(id)
      if (!sameConversation) {
        setSuggestions([])
        setArtifactsMap({})
        setProfile(null)
        setInsights(null)
        setUsage(null)
        setAudit([])
        setShowProposals(true)
        updateMessages(
          readConversation(conversationId) ?? [
            { id: uid(), role: 'assistant', kind: 'insights', content: '' }
          ]
        )
      }
      setLoadingDataset(true)
      try {
        const profileResult = await api.profile(id)
        if (sequence !== datasetLoadSequenceRef.current) return
        setProfile(profileResult.profile)
        setInsights(profileResult.insights)

        api
          .suggestions(id, i18n.language)
          .then((suggestionResult) =>
            sequence === datasetLoadSequenceRef.current
              ? setSuggestions(suggestionResult.proposals)
              : undefined
          )
          .catch(() => undefined)

        const relatedIds = new Set(
          datasetsRef.current
            .filter((dataset) => resolveConversationId(dataset.id, datasetsRef.current) === conversationId)
            .map((dataset) => dataset.id)
        )
        relatedIds.add(id)
        const artifactResults = await Promise.all(
          [...relatedIds].map((datasetId) => api.artifacts(datasetId).catch(() => null))
        )
        if (sequence !== datasetLoadSequenceRef.current) return
        setArtifactsMap(
          Object.fromEntries(
            artifactResults
              .flatMap((result) => result?.artifacts || [])
              .map((artifact) => [artifact.id, artifact])
          )
        )
      } catch (error) {
        if (sequence === datasetLoadSequenceRef.current) pushToast((error as Error).message)
      } finally {
        if (sequence === datasetLoadSequenceRef.current) setLoadingDataset(false)
      }
    },
    [flushConversation, i18n.language, pushToast, updateMessages]
  )

  const refreshDatasets = useCallback(async () => {
    const result = await api.datasets()
    updateDatasets(result.datasets)
    return result.datasets
  }, [updateDatasets])

  const [workbook, setWorkbook] = useState<{
    source: File | string
    name: string
    sheets: string[]
  } | null>(null)
  const importing = useRef(false)
  const importSource = useCallback(
    async (source: File | string, sheet?: string) => {
      if (importing.current) return
      importing.current = true
      setBusy(true)
      try {
        const name = typeof source === 'string' ? source.split(/[\\/]/).pop()! : source.name
        if (!sheet && /\.xls[xm]$/i.test(name)) {
          const { sheets } = await api.sheets(source)
          if (sheets.length > 1) {
            setWorkbook({ source, name, sheets })
            return
          }
        }
        const result = typeof source === 'string'
          ? await api.importPath(source, sheet)
          : await api.upload(source, sheet)
        setWorkbook(null)
        await refreshDatasets()
        await loadDataset(result.dataset.id)
        pushToast(t('toast.uploaded'))
      } catch (error) {
        pushToast((error as Error).message)
      } finally {
        importing.current = false
        setBusy(false)
      }
    },
    [loadDataset, pushToast, refreshDatasets, t]
  )

  const pickFile = useCallback(async () => {
    if (window.desktop?.openFile) {
      try {
        const path = await window.desktop.openFile()
        if (path) await importSource(path)
        return
      } catch {
        // fall through to the hidden input
      }
    }
    fileRef.current?.click()
  }, [importSource])

  const boot = useCallback(async () => {
    setBackendError(null)
    try {
      const healthResult = await api.health()
      setHealth(healthResult)
      window.desktop
        ?.appInfo?.()
        .then((info) => setAppInfo(info))
        .catch(() => undefined)
      setPrivacyLevel(asPrivacyLevel(healthResult.privacy_level))
      // Tolerates an older backend: the consent endpoints may still be absent.
      void refreshConsent()
      const [list, tools] = await Promise.all([api.datasets(), api.tools()])
      updateDatasets(list.datasets)
      setToolCount(tools.count)
      api
        .audit(60)
        .then((result) => setAudit(result.entries))
        .catch(() => undefined)
      if (list.datasets.length > 0) {
        await loadDataset(list.datasets[0].id)
      }
    } catch (error) {
      setBackendError((error as Error).message)
    }
  }, [loadDataset, refreshConsent, updateDatasets])

  useEffect(() => {
    if (bootedRef.current) return
    bootedRef.current = true
    void boot()
  }, [boot])

  useEffect(() => {
    const element = scrollRef.current
    if (!element) return
    const nearBottom = element.scrollHeight - element.scrollTop - element.clientHeight < 220
    if (nearBottom || streaming) element.scrollTop = element.scrollHeight
  }, [messages, streaming])

  const uploadFile = useCallback(
    (file: File) => {
      if (workbook) return
      let path: string | undefined
      try {
        path = window.desktop?.getPathForFile?.(file)
      } catch {
        // Browser file inputs can still upload bytes.
      }
      return importSource(path || file)
    },
    [importSource, workbook]
  )

  useEffect(() => {
    const onDragOver = (event: DragEvent) => {
      event.preventDefault()
      if (event.dataTransfer?.types?.includes('Files')) setDragging(true)
    }
    const onDragLeave = (event: DragEvent) => {
      if (!event.relatedTarget) setDragging(false)
    }
    const onDrop = (event: DragEvent) => {
      event.preventDefault()
      setDragging(false)
      const file = event.dataTransfer?.files?.[0]
      if (file) void uploadFile(file)
    }
    window.addEventListener('dragover', onDragOver)
    window.addEventListener('dragleave', onDragLeave)
    window.addEventListener('drop', onDrop)
    return () => {
      window.removeEventListener('dragover', onDragOver)
      window.removeEventListener('dragleave', onDragLeave)
      window.removeEventListener('drop', onDrop)
    }
  }, [uploadFile])

  const createDemo = async () => {
    setDemoBusy(true)
    try {
      const result = await api.demo()
      await refreshDatasets()
      await loadDataset(result.dataset.id)
    } catch (error) {
      pushToast((error as Error).message)
    } finally {
      setDemoBusy(false)
    }
  }

  const removeDataset = async (id: string) => {
    if (!window.confirm(`${t('common.delete')}?`)) return
    try {
      const conversationId = resolveConversationId(id, datasetsRef.current)
      await api.deleteDataset(id)
      unlinkConversation(id)
      const list = await refreshDatasets()
      const conversationStillUsed = list.some(
        (dataset) => resolveConversationId(dataset.id, list) === conversationId
      )
      if (!conversationStillUsed) removeConversation(conversationId)
      if (activeId === id) {
        if (list.length > 0) {
          await loadDataset(list[0].id)
        } else {
          flushConversation()
          activeIdRef.current = null
          activeConversationIdRef.current = null
          datasetLoadSequenceRef.current += 1
          setActiveId(null)
          setProfile(null)
          updateMessages([])
          setSuggestions([])
          setArtifactsMap({})
          setUsage(null)
        }
      }
    } catch (error) {
      pushToast((error as Error).message)
    }
  }

  const send = async (text: string, clarification?: ClarificationAnswer) => {
    if (!activeId || streamingRef.current) return
    const previousUser = [...messages]
      .reverse()
      .find((message) => message.role === 'user' && message.kind !== 'local')?.content
    // A clarification continues the same user request; the visible bubble only
    // shows this answer, while the engine still sees the original question.
    const requestText = clarification && previousUser ? `${previousUser}\n${text}` : text
    const assistantId = uid()
    const hasActiveGrant = consentGrants.some(
      (grant) =>
        grant.dataset_id === activeId &&
        !grant.revoked_at &&
        Date.parse(grant.expires_at) > Date.now()
    )
    const history = messages
      .filter(
        (message) =>
          message.kind !== 'insights' &&
          message.kind !== 'local' &&
          !message.disclosureDerived &&
          !message.pending &&
          !message.error
      )
      .map((message) => ({
        role: message.role,
        content: message.content,
        contains_disclosure: false
      }))

    updateMessages((previous) => [
      ...previous.map((message) =>
        message.choices || message.clarification
          ? { ...message, choices: undefined, clarification: undefined }
          : message
      ),
      { id: uid(), role: 'user', content: text },
      {
        id: assistantId,
        role: 'assistant',
        content: '',
        pending: true,
        disclosureDerived: hasActiveGrant,
        tools: [],
        artifactIds: []
      }
    ])
    setShowProposals(false)
    setStreaming(true)
    streamingRef.current = true
    const controller = new AbortController()
    abortRef.current = controller

    try {
      const conversation = activeConversationIdRef.current || ''
      await streamChat(
        {
          dataset_id: activeId,
          message: requestText,
          history,
          locale,
          ...(conversation && /^[A-Za-z0-9_.:-]+$/.test(conversation)
            ? { conversation_id: conversation }
            : {}),
          ...(clarification ? { clarification } : {})
        },
        (event) => {
          if (event.type === 'token') {
            updateMessages((previous) =>
              previous.map((message) =>
                message.id === assistantId
                  ? { ...message, content: message.content + (event.text || '') }
                  : message
              )
            )
          } else if (event.type === 'tool_start') {
            updateMessages((previous) =>
              previous.map((message) =>
                message.id === assistantId
                  ? {
                      ...message,
                      tools: [
                        ...(message.tools || []),
                        {
                          id: `${event.name}-${Math.random().toString(36).slice(2, 6)}`,
                          name: event.name,
                          title: event.title || event.name,
                          status: 'running'
                        }
                      ]
                    }
                  : message
              )
            )
          } else if (event.type === 'tool_end') {
            updateMessages((previous) =>
              previous.map((message) => {
                if (message.id !== assistantId) return message
                const tools = [...(message.tools || [])]
                for (let index = tools.length - 1; index >= 0; index -= 1) {
                  if (tools[index].name === event.name && tools[index].status === 'running') {
                    tools[index] = {
                      ...tools[index],
                      status: event.ok ? 'done' : 'error',
                      summary: event.summary,
                      tokens: event.tokens
                    }
                    break
                  }
                }
                return { ...message, tools }
              })
            )
          } else if (event.type === 'artifact') {
            const artifact = event.artifact as Artifact
            setArtifactsMap((previous) => ({ ...previous, [artifact.id]: artifact }))
            updateMessages((previous) =>
              previous.map((message) =>
                message.id === assistantId
                  ? { ...message, artifactIds: [...(message.artifactIds || []), artifact.id] }
                  : message
              )
            )
          } else if (event.type === 'dataset_created') {
            const dataset = event.dataset as Dataset
            createdDatasetRef.current = dataset
            createdReportRef.current = (event.clean_report as CleanReport | undefined) || null
            updateDatasets((previous) =>
              previous.some((item) => item.id === dataset.id) ? previous : [dataset, ...previous]
            )
            pushToast(t('toast.datasetCreated', { name: dataset.name }))
          } else if (event.type === 'choices') {
            updateMessages((previous) =>
              previous.map((message) =>
                message.id === assistantId ? { ...message, choices: event.choices } : message
              )
            )
          } else if (event.type === 'usage') {
            setUsage({
              calls: event.calls || 0,
              chars: event.chars || 0,
              estimated_tokens: event.estimated_tokens || 0,
              input_tokens: event.input_tokens || 0,
              output_tokens: event.output_tokens || 0,
              total_tokens: event.total_tokens || 0,
              actual: Boolean(event.actual),
              llm_calls: event.llm_calls || 0
            })
          } else if (event.type === 'clarification') {
            const request = event.clarification as ClarificationRequest | undefined
            if (request && typeof request.id === 'string' && Array.isArray(request.options)) {
              updateMessages((previous) =>
                previous.map((message) =>
                  message.id === assistantId ? { ...message, clarification: request } : message
                )
              )
            }
          } else if (event.type === 'consent_request') {
            const request = event.request as ConsentRequest | undefined
            if (request && typeof request.id === 'string') {
              // From the first request onward, keep this reply out of storage:
              // a later approval may put elevated preview content into tokens.
              updateMessages((previous) =>
                previous.map((message) =>
                  message.id === assistantId
                    ? { ...message, disclosureDerived: true }
                    : message
                )
              )
              setConsentRequests((previous) => [
                request,
                ...previous.filter((item) => item.id !== request.id)
              ])
            }
          } else if (event.type === 'consent_resolved') {
            const nested =
              event.request && typeof event.request === 'object'
                ? (event.request as { id?: unknown })
                : null
            const requestId =
              typeof event.request_id === 'string'
                ? event.request_id
                : typeof nested?.id === 'string'
                  ? nested.id
                  : null
            if (requestId) {
              setConsentRequests((previous) => previous.filter((item) => item.id !== requestId))
            }
            const resolved = event.request as { status?: string } | undefined
            if (resolved?.status === 'approved') {
              updateMessages((previous) =>
                previous.map((message) =>
                  message.id === assistantId
                    ? { ...message, disclosureDerived: true }
                    : message
                )
              )
            }
            void refreshConsent()
          } else if (event.type === 'done') {
            updateMessages((previous) =>
              previous.map((message) =>
                message.id === assistantId
                  ? {
                      ...message,
                      content: event.message || message.content || t('chat.emptyAnswer'),
                      pending: false,
                      disclosureDerived:
                        Boolean(message.disclosureDerived) || Number(event.consent_approved) > 0
                    }
                  : message
              )
            )
            if (event.usage) setUsage(event.usage)
          } else if (event.type === 'error') {
            updateMessages((previous) =>
              previous.map((message) =>
                message.id === assistantId
                  ? { ...message, content: event.message, pending: false, error: true }
                  : message
              )
            )
          }
        },
        controller.signal
      )
    } catch (error) {
      if ((error as Error).name !== 'AbortError') {
        updateMessages((previous) =>
          previous.map((message) =>
            message.id === assistantId
              ? { ...message, content: (error as Error).message, pending: false, error: true }
              : message
          )
        )
      }
    } finally {
      setStreaming(false)
      streamingRef.current = false
      abortRef.current = null
      if (activeId) {
        api
          .artifacts(activeId)
          .then((result) =>
            setArtifactsMap(
              Object.fromEntries(result.artifacts.map((artifact) => [artifact.id, artifact]))
            )
          )
          .catch(() => undefined)
      }
      api
        .audit(60)
        .then((result) => setAudit(result.entries))
        .catch(() => undefined)
      api
        .datasets()
        .then((result) => updateDatasets(result.datasets))
        .catch(() => undefined)
      void refreshConsent()
    }

    const created = createdDatasetRef.current
    if (created) {
      createdDatasetRef.current = null
      const report = createdReportRef.current
      createdReportRef.current = null
      const threadId = activeConversationIdRef.current
      if (threadId) linkConversation(created.id, threadId)
      updateDatasets((previous) =>
        previous.some((item) => item.id === created.id) ? previous : [created, ...previous]
      )
      await loadDataset(created.id)
      const copyPath = report?.copy_file_path
      const extra = copyPath ? `\n\n${t('clean.copyAt', { path: copyPath })}` : ''
      const reportText = report ? `\n\n${formatCleanReport(report, locale)}` : ''
      updateMessages((previous) => [
        ...previous,
        {
          id: uid(),
          role: 'assistant',
          kind: 'local',
          content: `${t('clean.switched', { name: created.name })}${extra}${reportText}`
        }
      ])
    }
  }

  const pickProposal = (proposal: Proposal) => {
    const title = tr(proposal.title, locale)
    const steps = proposal.steps.map((step, index) => `${index + 1}. ${step}`).join('\n')
    const message =
      locale === 'zh'
        ? `请执行这个分析方案：${title}\n\n步骤：\n${steps}\n\n每完成一步后，根据结果判断是否需要调整；最后给出结论、局限和下一步建议。`
        : `Run this analysis plan: ${title}\n\nSteps:\n${steps}\n\nAfter each step, check the result and adapt. Finish with conclusions, limitations and next steps.`
    void send(message)
  }

  const runAnalysis = async (entry: CatalogEntry, values: Record<string, unknown>) => {
    if (!activeId) return
    const title = tr(entry.title, locale)
    const args = { ...(entry.fixed || {}), ...values }
    const result = await api.runTool(activeId, entry.tool, args)
    const resultArtifacts = result.artifacts || []
    if (resultArtifacts.length > 0) {
      setArtifactsMap((previous) => ({
        ...previous,
        ...Object.fromEntries(resultArtifacts.map((artifact) => [artifact.id, artifact]))
      }))
    }
    setShowProposals(false)
    const newDataset = result.ui?.new_dataset as Dataset | undefined
    const copyPath = result.ui?.copy_file_path as string | undefined
    const cleanReport = result.ui?.clean_report as CleanReport | undefined
    if (result.ok && newDataset) {
      const threadId = activeConversationIdRef.current
      if (threadId) linkConversation(newDataset.id, threadId)
      updateDatasets((previous) =>
        previous.some((item) => item.id === newDataset.id) ? previous : [newDataset, ...previous]
      )
      await refreshDatasets()
      await loadDataset(newDataset.id)
    }
    const copyNote = copyPath ? `\n\n${t('clean.copyAt', { path: copyPath })}` : ''
    const reportText = cleanReport ? `\n\n${formatCleanReport(cleanReport, locale)}` : ''
    const content = !result.ok
      ? `${t('analysis.failed')}：${result.summary}`
      : cleanReport && newDataset
        ? `${t('clean.switched', { name: newDataset.name })}${copyNote}${reportText}`
        : newDataset
          ? `${t('analysis.ran', { title, summary: result.summary })}\n\n${t('clean.switched', { name: newDataset.name })}${copyNote}`
          : t('analysis.ran', { title, summary: result.summary })
    updateMessages((previous) => [
      ...previous.map((message) => (message.choices ? { ...message, choices: undefined } : message)),
      {
        id: uid(),
        role: 'assistant',
        kind: 'local',
        content,
        error: !result.ok,
        tools: [
          {
            id: `${entry.tool}-${Date.now()}`,
            name: entry.tool,
            title,
            status: result.ok ? 'done' : 'error',
            summary: result.summary
          }
        ],
        artifactIds: resultArtifacts.map((artifact) => artifact.id)
      }
    ])
    if (!result.ok) pushToast(result.summary)
  }

  const newChat = () => {
    updateMessages([{ id: uid(), role: 'assistant', kind: 'insights', content: '' }])
    setShowProposals(true)
  }

  const refreshProposals = async () => {
    if (!activeId) return
    setRefreshingProposals(true)
    try {
      const result = await api.suggestions(activeId, locale)
      setSuggestions(result.proposals)
      setShowProposals(true)
    } catch (error) {
      pushToast((error as Error).message)
    } finally {
      setRefreshingProposals(false)
    }
  }

  const changeLanguage = (next: string) => {
    void i18n.changeLanguage(next)
    localStorage.setItem('dataagent:lang', next)
    api.updateSettings({ locale: next }).catch(() => undefined)
    if (activeId) {
      api
        .suggestions(activeId, next)
        .then((result) => setSuggestions(result.proposals))
        .catch(() => undefined)
    }
  }

  const handleSettingsSaved = (settings: Settings) => {
    setPrivacyLevel(asPrivacyLevel(settings.privacy_level))
    setSettingsOpen(false)
    api
      .health()
      .then(setHealth)
      .catch(() => undefined)
    if (settings.locale !== i18n.language) {
      void i18n.changeLanguage(settings.locale)
      localStorage.setItem('dataagent:lang', settings.locale)
      if (activeId) {
        api
          .suggestions(activeId, settings.locale)
          .then((result) => setSuggestions(result.proposals))
          .catch(() => undefined)
      }
    }
    pushToast(t('settings.saved'))
  }

  const changePrivacy = (level: PrivacyLevel) => {
    setPrivacyLevel(level)
    api.updateSettings({ privacy_level: level }).catch(() => undefined)
  }

  const stop = () => {
    abortRef.current?.abort()
    setStreaming(false)
    streamingRef.current = false
  }

  const exportNotebook = async () => {
    if (!activeId) return
    try {
      const blob = await downloadNotebook(activeId)
      const url = URL.createObjectURL(blob)
      const anchor = document.createElement('a')
      anchor.href = url
      anchor.download = `${profile?.name || 'analysis'}.ipynb`
      document.body.appendChild(anchor)
      anchor.click()
      anchor.remove()
      URL.revokeObjectURL(url)
    } catch (error) {
      pushToast((error as Error).message)
    }
  }

  const artifactList = Object.values(artifactsMap).sort((a, b) =>
    a.created_at < b.created_at ? 1 : -1
  )
  const proposalsVisible =
    showProposals &&
    suggestions.length > 0 &&
    !streaming &&
    messages.filter((message) => message.kind !== 'local').length <= 1
  const tone = profile ? qualityTone(profile.quality_score) : null

  if (backendError) {
    return (
      <div className="grid h-screen place-items-center bg-canvas px-6">
        <div className="max-w-md text-center">
          <div className="mx-auto grid h-14 w-14 place-items-center rounded-2xl bg-blush-soft text-[#B24B6D]">
            <AlertCircle size={24} />
          </div>
          <h1 className="mt-5 text-[18px] font-semibold text-ink">{t('backend.down')}</h1>
          <p className="mt-2 text-[12px] leading-relaxed text-muted">{t('backend.downHint')}</p>
          <code className="mt-3 inline-block rounded-lg bg-canvas-deep px-3 py-1.5 text-[11px] text-ink-soft">
            uv run python -m dataagent.sidecar
          </code>
          <p className="mt-2 break-all text-[10px] text-muted/70">{backendError}</p>
          <button
            onClick={() => {
              setBackendError(null)
              void restartBackend()
                .then(() => boot())
                .catch((error) => setBackendError((error as Error).message))
            }}
            className="mx-auto mt-5 flex items-center gap-2 rounded-full bg-ink px-5 py-2.5 text-[12px] font-medium text-white"
          >
            <RefreshCw size={13} />
            {t('common.retry')}
          </button>
        </div>
      </div>
    )
  }

  return (
    <div className="app-shell flex h-screen flex-col overflow-hidden bg-canvas text-ink">
      <TitleBar
        health={health}
        locale={locale}
        onSettings={() => setSettingsOpen(true)}
        onToggleLang={() => changeLanguage(locale === 'zh' ? 'en' : 'zh')}
        datasetName={profile?.name}
      />

      <div className="flex min-h-0 flex-1">
        <Sidebar
          datasets={datasets}
          activeId={activeId}
          onSelect={(id) => void loadDataset(id)}
          onNew={() => void pickFile()}
          onDemo={() => void createDemo()}
          onConnectDb={() => setDbOpen(true)}
          onDelete={(id) => void removeDataset(id)}
          onPickModel={setRunnerEntry}
          toolCount={toolCount}
          demoBusy={demoBusy}
          onOpenMemory={() => setMemoryOpen(true)}
          buildLabel={`v${appInfo?.version || health?.version || '?'} · ${
            appInfo?.packaged ? 'desktop' : 'dev'
          } · ${health?.build_id || appInfo?.build_id || 'dev'}`}
        />

        <main className="flex min-w-0 flex-1 flex-col">
          {!activeId || !profile ? (
            loadingDataset ? (
              <div className="grid flex-1 place-items-center">
                <div className="flex flex-col items-center gap-3 text-muted">
                  <Loader2 size={22} className="animate-spin text-accent" />
                  <span className="text-[11.5px]">{t('common.loading')}</span>
                </div>
              </div>
            ) : (
              <EmptyState
                onUpload={() => void pickFile()}
                onDemo={() => void createDemo()}
                demoBusy={demoBusy}
              />
            )
          ) : biOpen ? (
            <BiWorkspace
              key={activeId}
              datasetId={activeId}
              datasetName={profile.name}
              onClose={() => setBiOpen(false)}
            />
          ) : (
            <>
              <div className="flex h-[50px] shrink-0 items-center justify-between gap-3 border-b border-line/70 px-6 print:hidden">
                <div className="flex min-w-0 items-center gap-2.5">
                  <span className="truncate text-[13px] font-medium text-ink">
                    {profile.name}
                  </span>
                  {tone && (
                    <span
                      className={`shrink-0 rounded-full px-2 py-0.5 text-[10px] font-medium ${tone.className}`}
                    >
                      {t(tone.labelKey)} · {profile.quality_score}
                    </span>
                  )}
                  <span className="hidden shrink-0 text-[10.5px] text-muted md:inline">
                    {nf(profile.rows)} × {profile.cols}
                  </span>
                </div>
                <div className="flex shrink-0 items-center gap-1.5">
                  <DataPreview key={activeId} id={activeId} name={profile.name} zh={locale === 'zh'} />
                  <div
                    title={
                      usage
                        ? usage.actual
                          ? locale === 'zh'
                            ? `输入 ${nf(usage.input_tokens)} / 输出 ${nf(usage.output_tokens)} · ${usage.llm_calls || 0} 次模型调用`
                            : `Input ${nf(usage.input_tokens)} / output ${nf(usage.output_tokens)} · ${usage.llm_calls || 0} model calls`
                          : locale === 'zh'
                            ? '按发送字符估算的 token 用量'
                            : 'Token usage estimated from sent characters'
                        : locale === 'zh'
                          ? '发送一条消息后显示 token 用量'
                          : 'Token usage appears after the first message'
                    }
                    className="hidden items-center gap-1 rounded-full border border-line bg-surface px-2.5 py-1.5 text-[10.5px] text-muted sm:flex"
                  >
                    <Coins size={12} />
                    <span className="tabular-nums text-ink-soft">
                      {usage
                        ? `${usage.actual ? '' : '~'}${nf(usage.total_tokens || usage.estimated_tokens)}`
                        : '—'}
                    </span>
                    <span>tokens</span>
                  </div>
                  <button
                    onClick={() => void exportNotebook()}
                    className="flex items-center gap-1.5 rounded-full border border-line bg-surface px-3 py-1.5 text-[11px] text-muted transition hover:text-ink"
                  >
                    <FileDown size={13} />
                    {t('chat.exportNotebook')}
                  </button>
                  <button
                    onClick={() => window.print()}
                    className="flex items-center gap-1.5 rounded-full border border-line bg-surface px-3 py-1.5 text-[11px] text-muted transition hover:text-ink"
                  >
                    <Printer size={13} />
                    {t('chat.exportReport')}
                  </button>
                  <button
                    onClick={newChat}
                    className="flex items-center gap-1.5 rounded-full border border-line bg-surface px-3 py-1.5 text-[11px] text-muted transition hover:text-ink"
                  >
                    <MessageSquarePlus size={13} />
                    {t('nav.newChat')}
                  </button>
                </div>
              </div>

              <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-line/70 bg-accent-soft/55 px-6 py-1.5 print:hidden">
                <div className="flex min-w-0 items-center gap-2 text-[11px] leading-relaxed text-ink-soft">
                  <LayoutDashboard size={13} className="shrink-0 text-accent-deep" />
                  <span className="truncate">
                    {locale === 'zh'
                      ? '交互式 BI 看板与经营报告：口径确认、筛选联动、保存重开与 A4 导出，全部在本地计算。'
                      : 'Interactive BI dashboards and management reports with local calculation, saved views and A4 export.'}
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => setBiOpen(true)}
                  className="flex shrink-0 items-center gap-1.5 rounded-full bg-accent-deep px-3.5 py-1.5 text-[11px] font-medium text-white shadow-sm transition hover:bg-[#2f5fc0]"
                >
                  <LayoutDashboard size={13} />
                  {locale === 'zh' ? '创建看板 / 报表' : 'Create dashboard / report'}
                </button>
              </div>

              <ConsentPanel
                requests={consentRequests}
                grants={consentGrants}
                metrics={consentMetrics}
                privacyLevel={privacyLevel}
                locale={locale}
                onRefresh={refreshConsent}
                onNotice={pushToast}
              />

              <div ref={scrollRef} className="chat-scroll scroll-thin min-h-0 flex-1 overflow-y-auto">
                <div className="mx-auto max-w-[760px] space-y-8 px-7 py-8">
                  <div className="mb-2 hidden border-b border-line pb-4 print:block">
                    <div className="flex items-baseline justify-between">
                      <h1 className="text-[20px] font-semibold text-ink">{t('report.title')}</h1>
                      <span className="text-[11px] text-muted">
                        {new Date().toLocaleDateString()}
                      </span>
                    </div>
                    <p className="mt-1 text-[13px] text-ink-soft">{profile.name}</p>
                    <div className="mt-2 flex gap-6 text-[11.5px] text-muted">
                      <span>
                        {t('panel.rows')}: {nf(profile.rows)}
                      </span>
                      <span>
                        {t('panel.cols')}: {profile.cols}
                      </span>
                      <span>
                        {t('panel.quality')}: {profile.quality_score}/100
                      </span>
                    </div>
                  </div>

                  {messages.map((message) => (
                    <MessageRow
                      key={message.id}
                      message={message}
                      datasetName={profile.name}
                      insights={insights}
                      locale={locale}
                      artifacts={artifactsMap}
                      onExpandArtifact={setExpanded}
                      onChoose={(prompt) => void send(prompt)}
                      onCustom={() => {
                        const element = document.querySelector('textarea')
                        if (element instanceof HTMLTextAreaElement) {
                          element.focus()
                          element.scrollIntoView({ behavior: 'smooth', block: 'center' })
                        }
                      }}
                      onClarify={(request, answer, answerText) => {
                        void send(answerText, answer)
                      }}
                      clarifying={streaming}
                    />
                  ))}

                  {proposalsVisible && (
                    <ProposalRail
                      proposals={suggestions}
                      locale={locale}
                      onPick={pickProposal}
                      onRefresh={() => void refreshProposals()}
                      refreshing={refreshingProposals}
                    />
                  )}
                </div>
              </div>

              <Composer
                streaming={streaming}
                disabled={busy}
                onSend={(text) => void send(text)}
                onStop={stop}
              />
            </>
          )}
        </main>

        {!biOpen && (
          <RightPanel
            profile={profile}
            insights={insights}
            artifacts={artifactList}
            locale={locale}
            privacyLevel={privacyLevel}
            onPrivacyChange={changePrivacy}
            usage={usage}
            audit={audit}
            onExpandArtifact={setExpanded}
            onPickModel={setRunnerEntry}
          />
        )}
      </div>

      {dragging && (
        <div className="pointer-events-none fixed inset-0 z-40 grid place-items-center bg-canvas/80 backdrop-blur-sm">
          <div className="rounded-[32px] border-2 border-dashed border-accent/50 bg-white/80 px-14 py-12 text-center shadow-soft">
            <Upload size={26} className="mx-auto text-accent" />
            <p className="mt-3 text-[13px] font-medium text-ink">{t('upload.drop')}</p>
          </div>
        </div>
      )}

      {workbook && (
        <Modal open width="max-w-md" onClose={() => !busy && setWorkbook(null)}
          title={locale === 'zh' ? '选择要导入的工作表' : 'Choose a worksheet'}>
          <div className="p-5">
            <p className="mb-3 break-all text-xs text-muted">{workbook.name} · {workbook.sheets.length} {locale === 'zh' ? '张工作表' : 'sheets'}</p>
            {workbook.sheets.map((sheet, index) => (
              <button key={sheet} disabled={busy} autoFocus={index === 0}
                onClick={() => void importSource(workbook.source, sheet)}
                className="flex w-full items-center gap-3 rounded-xl px-3 py-3 text-left text-sm text-ink hover:bg-canvas focus-visible:bg-canvas disabled:opacity-50">
                <span className="text-xs tabular-nums text-muted">{index + 1}</span>
                <span className="whitespace-pre-wrap break-all">{sheet}</span>
              </button>
            ))}
          </div>
        </Modal>
      )}
      <SettingsModal
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        onSaved={handleSettingsSaved}
      />
      <MemoryPanel
        open={memoryOpen}
        datasetId={activeId}
        datasetName={profile?.name}
        profile={profile}
        locale={locale}
        onClose={() => setMemoryOpen(false)}
        onRecompute={(prompt) => {
          setMemoryOpen(false)
          void send(prompt)
        }}
        onChanged={() => {
          if (activeId) {
            api
              .suggestions(activeId, locale)
              .then((result) => setSuggestions(result.proposals))
              .catch(() => undefined)
          }
        }}
      />

      <DbImportModal
        open={dbOpen}
        onClose={() => setDbOpen(false)}
        onImported={async (dataset) => {
          await refreshDatasets()
          await loadDataset(dataset.id)
          pushToast(t('toast.uploaded'))
        }}
      />

      <ModelRunnerModal
        entry={runnerEntry}
        profile={profile}
        locale={locale}
        onClose={() => setRunnerEntry(null)}
        onRun={runAnalysis}
      />

      <Modal open={Boolean(expanded)} onClose={() => setExpanded(null)} width="max-w-4xl">
        <div className="p-4">
          {expanded?.kind === 'chart' && expanded.plotly && (
            <ChartCard artifact={expanded} locale={locale} variant="modal" />
          )}
          {expanded?.table && (
            <TableCard artifact={expanded} locale={locale} variant="modal" />
          )}
        </div>
      </Modal>

      {toastMsg && (
        <div className="pointer-events-none fixed bottom-6 left-1/2 z-[60] -translate-x-1/2 rounded-full bg-ink/95 px-4 py-2 text-[11.5px] text-white shadow-lg animate-fade-up print:hidden">
          {toastMsg}
        </div>
      )}

      <input
        ref={fileRef}
        type="file"
        accept=".csv,.tsv,.txt,.xlsx,.xls,.xlsm,.parquet,.json,.jsonl,.ndjson"
        className="hidden"
        onChange={(event) => {
          const file = event.target.files?.[0]
          if (file) void uploadFile(file)
          event.target.value = ''
        }}
      />
    </div>
  )
}
