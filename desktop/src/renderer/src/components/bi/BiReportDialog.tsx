import { useEffect, useState } from 'react'
import {
  AlertTriangle,
  CheckCircle2,
  Eye,
  FileDown,
  Loader2,
  ShieldCheck,
  X
} from 'lucide-react'

import { biApi, errorText, formatTime, type BiReport, type BiSnapshot } from '../../bi'

interface Props {
  snapshot: BiSnapshot
  onClose: () => void
}

interface SaveResult {
  saved: boolean
  canceled?: boolean
  path?: string
  bytes?: number
  snapshotId?: string
}

const POLICY_LABELS: { key: keyof BiReport['policy']; label: string }[] = [
  { key: 'includes_raw_rows', label: '原始记录行' },
  { key: 'includes_hidden_fields', label: '隐藏字段' },
  { key: 'includes_secrets', label: '密钥 / 凭证' },
  { key: 'includes_chat_history', label: '聊天历史' }
]

function summaryText(value: unknown): string {
  if (Array.isArray(value)) return value.map(String).join('、') || '—'
  if (value === null || value === undefined || value === '') return '—'
  if (typeof value === 'object') return JSON.stringify(value)
  return String(value)
}

/**
 * Local A4 report preview and explicit local export. This dialog only calls
 * the local BI engine. Saving happens after the user confirms the scope and
 * the native save dialog; there is no auto-share and no cloud channel.
 */
export function BiReportDialog({ snapshot, onClose }: Props) {
  const [report, setReport] = useState<BiReport | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [exporting, setExporting] = useState(false)
  const [exportError, setExportError] = useState<string | null>(null)
  const [result, setResult] = useState<SaveResult | null>(null)

  useEffect(() => {
    let cancelled = false
    setLoading(true)
    setError(null)
    biApi
      .reportPreview(snapshot.snapshot_id)
      .then((response) => {
        if (!cancelled) setReport(response)
      })
      .catch((reason) => {
        if (!cancelled) setError(errorText(reason))
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [snapshot.snapshot_id])

  useEffect(() => {
    const handler = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && !exporting) onClose()
    }
    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [exporting, onClose])

  const exportPdf = async () => {
    if (!report || exporting || !report.preview) return
    setExporting(true)
    setExportError(null)
    setResult(null)
    try {
      // The backend freezes the snapshot again at export time and rejects an
      // export without explicit confirmation.
      const exported = await biApi.reportExport(report.snapshot_id)
      const savePdf = window.desktop?.saveReportPdf
      if (!savePdf) {
        setExportError('当前运行环境未提供桌面本地另存桥接，未生成 PDF 文件。请在本应用的桌面窗口中执行本地另存。')
        return
      }
      const saved = await savePdf({ html: exported.html, filename: exported.filename })
      if (saved.saved && saved.path) {
        setResult({ ...saved, snapshotId: exported.snapshot_id })
      } else if (saved.canceled) {
        setResult({ saved: false, canceled: true })
      } else {
        setExportError('本地另存未完成，请重试。')
      }
    } catch (reason) {
      setExportError(errorText(reason))
    } finally {
      setExporting(false)
    }
  }

  const summary = report?.scope_summary || {}

  return (
    <div className="bi-report-overlay" role="dialog" aria-modal="true" aria-label="经营分析报告预览与本地导出">
      <div className="bi-report-modal">
        <header className="bi-report-head">
          <div className="min-w-0">
            <div className="bi-eyebrow">导出预览 · 本地独立排版</div>
            <h2 className="bi-report-heading">经营分析报告（A4 独立分页）</h2>
          </div>
          <button className="bi-icon-btn" onClick={onClose} disabled={exporting} aria-label="关闭报告预览">
            <X size={18} />
          </button>
        </header>

        <div className="bi-report-body">
          <aside className="bi-report-side scroll-thin">
            <section className="bi-policy-card">
              <div className="flex items-center gap-2 text-[12px] font-semibold text-slate-800">
                <ShieldCheck size={15} className="text-teal-700" />
                本地导出边界
              </div>
              <p className="mt-1.5 text-[11px] leading-relaxed text-slate-500">
                当前为 <strong>本地查看 → 本地导出文件</strong>，不会发送云端，也不会自动分享。
              </p>
            </section>

            {loading && (
              <div className="bi-report-state">
                <Loader2 size={18} className="animate-spin text-blue-700" />
                <span>正在本地渲染报告与图表…</span>
              </div>
            )}
            {error && (
              <div className="bi-alert bi-alert-error">
                <AlertTriangle size={15} />
                <span>{error}</span>
              </div>
            )}

            {report && (
              <>
                <section className="bi-report-section">
                  <h3>导出范围</h3>
                  <dl className="bi-kv">
                    <div><dt>报告</dt><dd>{summaryText(summary.title)}</dd></div>
                    <div><dt>看板</dt><dd>{summaryText(summary.dashboard)}</dd></div>
                    <div><dt>数据期间</dt><dd>{summaryText(summary.period)}</dd></div>
                    <div><dt>区域</dt><dd>{summaryText(summary.regions)}</dd></div>
                    <div><dt>渠道</dt><dd>{summaryText(summary.channels)}</dd></div>
                    <div><dt>核心指标</dt><dd>{summaryText(summary.metrics)}</dd></div>
                    <div><dt>数据版本</dt><dd className="font-mono text-[10px] break-all">{summaryText(summary.data_version)}</dd></div>
                    <div><dt>冻结快照</dt><dd className="font-mono text-[10px] break-all">{report.snapshot_id}</dd></div>
                  </dl>
                </section>

                <section className="bi-report-section">
                  <h3>默认导出仅含汇总</h3>
                  <div className="grid grid-cols-2 gap-1.5">
                    {POLICY_LABELS.map(({ key, label }) => {
                      const excluded = report.policy[key] === false
                      return (
                        <div key={key} className={`bi-policy-chip ${excluded ? 'is-safe' : 'is-warn'}`}>
                          {excluded ? <CheckCircle2 size={12} /> : <AlertTriangle size={12} />}
                          <span>{label}</span>
                          <b>{excluded ? '不包含' : '请核对'}</b>
                        </div>
                      )
                    })}
                  </div>
                  <p className="mt-2 text-[10.5px] leading-relaxed text-slate-500">
                    包含内容：{(report.policy.includes || []).join('、') || '汇总结果'}。
                    接收方：{report.policy.recipient} · 通道：{report.policy.channel}。
                  </p>
                </section>

                <section className="bi-risk-note">
                  <div className="flex items-center gap-1.5 font-semibold">
                    <AlertTriangle size={13} />
                    接收风险提示
                  </div>
                  <p>{report.risk_notice}</p>
                  <p className="mt-1">保存到本机后即成为外部文件，应用无法远程撤回，也不会自动分享；请自行妥善保管。</p>
                </section>

                <div className="bi-report-meta">
                  <span>模板 {snapshot.report_template_version || 'a4-report'}</span>
                  <span>使用冻结快照 {formatTime(snapshot.generated_at)}</span>
                  <span>
                    {Number(report.llm_calls) === 0
                      ? '本阶段模型调用 0 次（本地模板渲染，不产生提供方用量）'
                      : `本阶段模型调用 ${report.llm_calls} 次（用量统计见任务用量）`}
                  </span>
                </div>
              </>
            )}
          </aside>

          <section className="bi-report-preview">
            {loading && (
              <div className="bi-report-state">
                <Eye size={18} />
                <span>生成预览中…</span>
              </div>
            )}
            {!loading && report && (
              <iframe
                className="bi-report-frame"
                title="A4 经营分析报告预览"
                srcDoc={report.html}
                sandbox=""
                referrerPolicy="no-referrer"
              />
            )}
            {!loading && !report && !error && <div className="bi-report-state">暂无预览</div>}
          </section>
        </div>

        <footer className="bi-report-foot">
          <div className="min-w-0 flex-1 text-[11px] leading-relaxed">
            {exportError && <div className="bi-alert bi-alert-error">{exportError}</div>}
            {result?.saved && (
              <div className="bi-alert bi-alert-success">
                <CheckCircle2 size={15} className="shrink-0" />
                <span className="break-all">
                  已由本地流程另存 PDF（{Math.max(1, Math.round((result.bytes || 0) / 1024))} KB）：
                  <strong>{result.path}</strong>
                  <br />
                  快照 {result.snapshotId}。文件由您本地保管，应用无法远程撤回。
                </span>
              </div>
            )}
            {result && !result.saved && result.canceled && (
              <div className="text-slate-500">已取消另存，本次未生成 PDF 文件。</div>
            )}
            {!result && !exportError && report && (
              <span className="text-slate-500">
                点击“确认范围并另存 PDF”后才会调用系统保存对话框；图表与中文字体就绪后才分页导出。
              </span>
            )}
          </div>
          <button className="bi-btn bi-btn-ghost" onClick={onClose} disabled={exporting}>关闭</button>
          <button
            className="bi-btn bi-btn-primary"
            onClick={() => void exportPdf()}
            disabled={!report || loading || exporting || Boolean(result?.saved)}
          >
            {exporting ? <Loader2 size={14} className="animate-spin" /> : <FileDown size={14} />}
            {exporting ? '正在本地渲染并另存…' : result?.saved ? '已另存 PDF' : '确认范围并另存 PDF'}
          </button>
        </footer>
      </div>
    </div>
  )
}
