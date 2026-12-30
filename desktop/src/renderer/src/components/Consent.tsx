import { useEffect, useState, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { Check, ChevronDown, Eye, Loader2, RefreshCw, ShieldCheck } from 'lucide-react'
import { api } from '../api'
import type { ConsentGrant, ConsentMetrics, ConsentRequest, PrivacyLevel } from '../types'
import { Modal } from './Modal'

interface Props {
  requests: ConsentRequest[]
  grants: ConsentGrant[]
  metrics: ConsentMetrics | null
  privacyLevel: PrivacyLevel
  locale: string
  onRefresh: () => Promise<void>
  onNotice: (message: string) => void
}

type DecisionAction = 'approve' | 'deny'

function formatTime(value: string | null | undefined, locale: string): string {
  if (!value) return '—'
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return value
  return date.toLocaleString(locale === 'zh' ? 'zh-CN' : 'en-US', {
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit'
  })
}

function displayValue(value: unknown): string {
  return value === null || value === undefined || value === '' ? '—' : String(value)
}

function isExpired(expiresAt: string, now: number): boolean {
  const timestamp = new Date(expiresAt).getTime()
  return Number.isFinite(timestamp) && timestamp <= now
}

function Detail({ label, children, wide }: { label: string; children: ReactNode; wide?: boolean }) {
  return (
    <div className={wide ? 'sm:col-span-2' : undefined}>
      <dt className="text-[10px] font-medium text-muted">{label}</dt>
      <dd className="mt-0.5 whitespace-pre-wrap break-words text-[11px] leading-relaxed text-ink-soft">
        {children}
      </dd>
    </div>
  )
}

export function ConsentPanel({
  requests,
  grants,
  metrics,
  privacyLevel,
  locale,
  onRefresh,
  onNotice
}: Props) {
  const { t } = useTranslation()
  const [expanded, setExpanded] = useState(false)
  const [previewId, setPreviewId] = useState<string | null>(null)
  const [busy, setBusy] = useState<{ id: string; action: DecisionAction } | null>(null)
  const [revokingId, setRevokingId] = useState<string | null>(null)
  const [error, setError] = useState<{ id: string; message: string } | null>(null)
  const [refreshing, setRefreshing] = useState(false)
  const [now, setNow] = useState(() => Date.now())

  const pendingCount = requests.length
  const activeGrantCount = grants.filter(
    (grant) => !grant.revoked_at && !isExpired(grant.expires_at, now)
  ).length
  const open = expanded || pendingCount > 0
  const previewRequest = previewId
    ? requests.find((request) => request.id === previewId) ?? null
    : null
  const metricEntries = metrics
    ? Object.entries(metrics)
        .filter(([, value]) => typeof value === 'number' || typeof value === 'boolean')
    : []
  const breakdownEntries = metrics
    ? ['tokens_by_level', 'accuracy_by_level']
        .map((key) => [key, metrics[key]] as const)
        .filter(([, value]) => value && typeof value === 'object' && Object.keys(value as object).length > 0)
    : []

  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 30_000)
    return () => window.clearInterval(timer)
  }, [])

  useEffect(() => {
    if (previewId && !requests.some((request) => request.id === previewId)) {
      setPreviewId(null)
    }
  }, [previewId, requests])

  // Pending requests can arrive while this component is mounted but idle.
  useEffect(() => {
    const timer = window.setInterval(() => {
      void onRefresh()
    }, 30_000)
    return () => window.clearInterval(timer)
  }, [onRefresh])

  const refresh = async () => {
    setRefreshing(true)
    try {
      await onRefresh()
    } finally {
      setRefreshing(false)
    }
  }

  const openPreview = (request: ConsentRequest) => {
    setError(null)
    setPreviewId(request.id)
  }

  const decide = async (request: ConsentRequest, action: DecisionAction) => {
    setBusy({ id: request.id, action })
    setError(null)
    try {
      const result =
        action === 'approve'
          ? await api.approveConsent(request.id, request.preview_sha256)
          : await api.denyConsent(request.id, 'user_denied')
      if (action === 'approve') {
        if (result.approved) {
          setPreviewId(null)
          onNotice(t('consent.approvedToast'))
        } else {
          setError({
            id: request.id,
            message: result.reason || t('consent.approvalNotConfirmed')
          })
        }
      } else {
        setPreviewId((current) => (current === request.id ? null : current))
        onNotice(t('consent.deniedToast'))
      }
      await onRefresh()
    } catch (err) {
      setError({
        id: request.id,
        message: (err as Error).message || t('common.error')
      })
      await onRefresh()
    } finally {
      setBusy(null)
    }
  }

  const revoke = async (grant: ConsentGrant) => {
    setRevokingId(grant.id)
    setError(null)
    try {
      const result = await api.revokeConsentGrant(grant.id)
      if (result.ok) onNotice(t('consent.revokedToast'))
      await onRefresh()
    } catch (err) {
      setError({
        id: `grant:${grant.id}`,
        message: (err as Error).message || t('common.error')
      })
    } finally {
      setRevokingId(null)
    }
  }

  return (
    <>
      <section
        aria-label={t('consent.title')}
        className="shrink-0 border-b border-line/70 bg-surface/70 px-6 py-2.5 print:hidden"
      >
        <div className="mx-auto max-w-[760px]">
          <div className="flex flex-wrap items-center gap-2">
            <span className="flex items-center gap-1.5 text-[11.5px] font-medium text-ink">
              <ShieldCheck size={14} className="text-mint" />
              {t('consent.title')}
            </span>
            <span className="rounded-full border border-line bg-canvas/70 px-2 py-0.5 text-[10px] text-muted">
              {t('consent.currentLevel', { label: t(`privacy.${privacyLevel}`) })}
            </span>
            {pendingCount > 0 && (
              <span className="rounded-full bg-peach-soft px-2 py-0.5 text-[10px] font-medium text-[#B4722F]">
                {t('consent.pendingCount', { count: pendingCount })}
              </span>
            )}
            {activeGrantCount > 0 && (
              <span className="rounded-full bg-canvas-deep px-2 py-0.5 text-[10px] text-muted">
                {t('consent.activeGrants', { count: activeGrantCount })}
              </span>
            )}
            <div className="ml-auto flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => void refresh()}
                disabled={refreshing}
                title={t('consent.refresh')}
                className="flex items-center gap-1 rounded-full border border-line bg-surface px-2.5 py-1 text-[10.5px] text-muted transition hover:text-ink disabled:opacity-60"
              >
                <RefreshCw size={11} className={refreshing ? 'animate-spin' : undefined} />
                {t('consent.refresh')}
              </button>
              {pendingCount === 0 && (
                <button
                  type="button"
                  onClick={() => setExpanded((current) => !current)}
                  aria-expanded={open}
                  className="flex items-center gap-1 rounded-full border border-line bg-surface px-2.5 py-1 text-[10.5px] text-muted transition hover:text-ink"
                >
                  {open ? t('consent.collapse') : t('consent.expand')}
                  <ChevronDown
                    size={12}
                    className={open ? 'rotate-180 transition-transform' : 'transition-transform'}
                  />
                </button>
              )}
            </div>
          </div>

          {open && (
            <div className="scroll-thin mt-2 max-h-[46vh] space-y-3 overflow-y-auto pr-1">
              {pendingCount > 0 ? (
                requests.map((request) => (
                  <RequestCard
                    key={request.id}
                    request={request}
                    now={now}
                    locale={locale}
                    busyAction={busy?.id === request.id ? busy.action : null}
                    error={error?.id === request.id ? error.message : null}
                    onPreview={openPreview}
                    onDeny={(item) => void decide(item, 'deny')}
                  />
                ))
              ) : (
                <p className="rounded-xl border border-line bg-surface px-3 py-2 text-[11px] text-muted">
                  {t('consent.noRequests')}
                </p>
              )}

              <div>
                <div className="mb-1.5 flex items-center gap-2">
                  <h3 className="text-[10.5px] font-medium uppercase tracking-[0.08em] text-muted">
                    {t('consent.grantsTitle')}
                  </h3>
                  <span className="text-[10px] text-muted/80">
                    {t('consent.activeGrants', { count: activeGrantCount })}
                  </span>
                </div>
                {grants.length === 0 ? (
                  <p className="rounded-xl border border-dashed border-line bg-surface/60 px-3 py-2 text-[11px] text-muted">
                    {t('consent.noGrants')}
                  </p>
                ) : (
                  <div className="space-y-2">
                    {grants.map((grant) => (
                      <GrantCard
                        key={grant.id}
                        grant={grant}
                        now={now}
                        locale={locale}
                        revoking={revokingId === grant.id}
                        error={error?.id === `grant:${grant.id}` ? error.message : null}
                        onRevoke={(item) => void revoke(item)}
                      />
                    ))}
                  </div>
                )}
              </div>

              {metricEntries.length > 0 && (
                <div>
                  <h3 className="mb-1.5 text-[10.5px] font-medium text-muted">
                    {t('consent.metricsTitle')}
                  </h3>
                  <div className="flex flex-wrap gap-1.5">
                    {metricEntries.map(([key, value]) => (
                      <span
                        key={key}
                        className="rounded-lg bg-canvas-deep px-2 py-1 font-mono text-[10px] text-muted"
                      >
                        {key}: {String(value)}
                      </span>
                    ))}
                  </div>
                  {breakdownEntries.length > 0 && (
                    <div className="mt-1.5 flex flex-wrap gap-1.5">
                      {breakdownEntries.map(([key, value]) => (
                        <span
                          key={key}
                          className="rounded-lg bg-canvas-deep px-2 py-1 font-mono text-[10px] text-muted"
                        >
                          {key}: {JSON.stringify(value)}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      </section>

      {previewRequest && (
        <Modal
          open
          onClose={() => {
            if (!busy) setPreviewId(null)
          }}
          width="max-w-3xl"
          title={t('consent.previewTitle')}
        >
          <div className="space-y-4 px-6 py-5 print:hidden">
            <div
              className={
                previewRequest.external_api
                  ? 'rounded-xl bg-peach-soft px-3 py-2 text-[#B4722F]'
                  : 'rounded-xl bg-mint-soft px-3 py-2 text-[#1E8C7A]'
              }
            >
              <p className="text-[12px] font-medium">
                {previewRequest.external_api
                  ? t('consent.toExternal')
                  : t('consent.toLocal')}
              </p>
              <p className="mt-1 break-all text-[11px]">
                {t('consent.recipient')}:{' '}
                <span className="font-medium">{displayValue(previewRequest.recipient)}</span>
              </p>
            </div>

            <p className="text-[11px] leading-relaxed text-muted">{t('consent.previewHint')}</p>

            <pre className="scroll-thin max-h-[42vh] overflow-auto whitespace-pre-wrap break-words rounded-2xl border border-line bg-canvas-deep/70 p-3 font-mono text-[10.5px] leading-relaxed text-ink-soft">
              {previewRequest.preview || t('consent.previewEmpty')}
            </pre>

            <div className="rounded-xl bg-canvas/60 px-3 py-2">
              <p className="text-[10px] text-muted">{t('consent.previewSha')}</p>
              <p className="mt-0.5 break-all font-mono text-[10px] text-ink-soft">
                {displayValue(previewRequest.preview_sha256)}
              </p>
            </div>

            {error?.id === previewRequest.id && (
              <p
                role="alert"
                className="rounded-xl bg-blush-soft px-3 py-2 text-[11px] leading-relaxed text-[#B24B6D]"
              >
                {t('consent.actionFailed', { message: error.message })}
              </p>
            )}

            {isExpired(previewRequest.expires_at, now) && (
              <p className="rounded-xl bg-peach-soft px-3 py-2 text-[11px] text-[#B4722F]">
                {t('consent.expiredHint')}
              </p>
            )}

            <div className="flex flex-wrap items-center justify-end gap-2">
              <button
                type="button"
                onClick={() => void decide(previewRequest, 'deny')}
                disabled={Boolean(busy) || isExpired(previewRequest.expires_at, now)}
                className="flex items-center gap-1.5 rounded-full border border-line px-4 py-2 text-[11.5px] text-muted transition hover:text-ink disabled:opacity-60"
              >
                {busy?.action === 'deny' && <Loader2 size={13} className="animate-spin" />}
                {busy?.action === 'deny'
                  ? t('consent.denying')
                  : t('consent.deny')}
              </button>
              <button
                type="button"
                onClick={() => void decide(previewRequest, 'approve')}
                disabled={Boolean(busy) || isExpired(previewRequest.expires_at, now)}
                className="flex items-center gap-1.5 rounded-full bg-ink px-5 py-2 text-[11.5px] font-medium text-white transition hover:bg-ink-soft disabled:opacity-60"
              >
                {busy?.action === 'approve' ? (
                  <Loader2 size={13} className="animate-spin" />
                ) : (
                  <Check size={13} />
                )}
                {busy?.action === 'approve'
                  ? t('consent.approving')
                  : t('consent.approve')}
              </button>
            </div>
          </div>
        </Modal>
      )}
    </>
  )
}

function RequestCard({
  request,
  now,
  locale,
  busyAction,
  error,
  onPreview,
  onDeny
}: {
  request: ConsentRequest
  now: number
  locale: string
  busyAction: DecisionAction | null
  error: string | null
  onPreview: (request: ConsentRequest) => void
  onDeny: (request: ConsentRequest) => void
}) {
  const { t } = useTranslation()
  const expired = isExpired(request.expires_at, now)
  const fields = Array.isArray(request.fields) ? request.fields : []
  const alternatives = Array.isArray(request.alternatives)
    ? request.alternatives.join(locale === 'zh' ? '；' : '; ')
    : request.alternatives
  const busy = Boolean(busyAction)

  return (
    <article className="rounded-2xl border border-[#CFDDF8] bg-surface p-3.5 shadow-sm">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0">
          <h3 className="flex items-center gap-1.5 text-[12px] font-medium text-ink">
            <ShieldCheck size={13} className="text-accent" />
            {t('consent.requestHeading')}
          </h3>
          <p className="mt-1 break-all text-[10.5px] text-muted">
            {displayValue(request.dataset_name || request.dataset_id)}
            {request.version !== undefined && request.version !== null && request.version !== '' && (
              <> · {t('consent.version')} {String(request.version)}</>
            )}
          </p>
        </div>
        {expired && (
          <span className="rounded-full bg-canvas-deep px-2 py-0.5 text-[10px] text-muted">
            {t('consent.expired')}
          </span>
        )}
      </div>

      <div
        className={
          request.external_api
            ? 'mt-2 rounded-xl bg-peach-soft px-3 py-2 text-[#B4722F]'
            : 'mt-2 rounded-xl bg-mint-soft px-3 py-2 text-[#1E8C7A]'
        }
      >
        <p className="text-[11.5px] font-medium">
          {request.external_api ? t('consent.toExternal') : t('consent.toLocal')}
        </p>
        <p className="mt-1 break-all text-[11px]">
          {t('consent.recipient')}:{' '}
          <span className="font-medium">{displayValue(request.recipient)}</span>
        </p>
      </div>

      <dl className="mt-3 grid gap-x-4 gap-y-2 sm:grid-cols-2">
        <Detail label={t('consent.level')}>{displayValue(request.level)}</Detail>
        <Detail label={t('consent.amount')}>{displayValue(request.amount)}</Detail>
        <Detail label={t('consent.rowStart')}>{displayValue(request.row_start)}</Detail>
        <Detail label={t('consent.rowCount')}>{displayValue(request.row_count)}</Detail>
        <Detail label={t('consent.createdAt')}>{formatTime(request.created_at, locale)}</Detail>
        <Detail label={t('consent.expiresAt')}>{formatTime(request.expires_at, locale)}</Detail>
        <Detail label={t('consent.fields')} wide>
          {fields.length > 0 ? (
            <span className="flex flex-wrap gap-1.5">
              {fields.map((field, index) => (
                <span
                  key={`${String(field)}-${index}`}
                  className="rounded-md bg-canvas-deep px-1.5 py-0.5 font-mono text-[10px] text-ink-soft"
                >
                  {String(field)}
                </span>
              ))}
            </span>
          ) : (
            '—'
          )}
        </Detail>
        <Detail label={t('consent.purpose')} wide>
          {displayValue(request.purpose)}
        </Detail>
        <Detail label={t('consent.benefit')} wide>
          {displayValue(request.benefit)}
        </Detail>
        <Detail label={t('consent.impact')} wide>
          {displayValue(request.impact_if_denied)}
        </Detail>
        <Detail label={t('consent.alternatives')} wide>
          {displayValue(alternatives)}
        </Detail>
        <Detail label={t('consent.scope')} wide>
          {displayValue(request.scope)}
        </Detail>
      </dl>

      {error && (
        <p
          role="alert"
          className="mt-3 rounded-xl bg-blush-soft px-3 py-2 text-[11px] leading-relaxed text-[#B24B6D]"
        >
          {t('consent.actionFailed', { message: error })}
        </p>
      )}
      {expired && (
        <p className="mt-3 rounded-xl bg-canvas px-3 py-2 text-[10.5px] leading-relaxed text-muted">
          {t('consent.expiredHint')}
        </p>
      )}

      <div className="mt-3 flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={() => onPreview(request)}
          disabled={busy || expired}
          className="flex items-center gap-1.5 rounded-full bg-ink px-4 py-2 text-[11.5px] font-medium text-white transition hover:bg-ink-soft disabled:opacity-60"
        >
          <Eye size={13} />
          {t('consent.previewBtn')}
        </button>
        <button
          type="button"
          onClick={() => onDeny(request)}
          disabled={busy || expired}
          className="flex items-center gap-1.5 rounded-full border border-line px-4 py-2 text-[11.5px] text-muted transition hover:text-ink disabled:opacity-60"
        >
          {busyAction === 'deny' && <Loader2 size={13} className="animate-spin" />}
          {busyAction === 'deny' ? t('consent.denying') : t('consent.deny')}
        </button>
        <span className="text-[10px] text-muted">{t('consent.previewRequired')}</span>
      </div>
    </article>
  )
}

function GrantCard({
  grant,
  now,
  locale,
  revoking,
  error,
  onRevoke
}: {
  grant: ConsentGrant
  now: number
  locale: string
  revoking: boolean
  error: string | null
  onRevoke: (grant: ConsentGrant) => void
}) {
  const { t } = useTranslation()
  const revoked = Boolean(grant.revoked_at)
  const expired = isExpired(grant.expires_at, now)
  const active = !revoked && !expired
  const fields = Array.isArray(grant.fields) ? grant.fields : []

  return (
    <div
      className={
        active
          ? 'rounded-xl border border-line bg-surface px-3 py-2.5'
          : 'rounded-xl border border-line/60 bg-canvas/40 px-3 py-2.5 opacity-80'
      }
    >
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <p className="break-all text-[11.5px] font-medium text-ink">
            {displayValue(grant.recipient)}
          </p>
          <p className="mt-0.5 break-all text-[10px] text-muted">
            {t('consent.level')}: {displayValue(grant.level)} · {t('consent.grantType')}:{' '}
            {displayValue(grant.grant_type)} · {t('consent.grantDataset')}:{' '}
            {displayValue(grant.dataset_id)}
          </p>
        </div>
        <span
          className={
            active
              ? 'shrink-0 rounded-full bg-mint-soft px-2 py-0.5 text-[10px] text-[#1E8C7A]'
              : 'shrink-0 rounded-full bg-canvas-deep px-2 py-0.5 text-[10px] text-muted'
          }
        >
          {revoked ? t('consent.revoked') : expired ? t('consent.grantExpired') : t('consent.active')}
        </span>
      </div>

      <dl className="mt-2 grid gap-x-4 gap-y-1.5 sm:grid-cols-2">
        <Detail label={t('consent.fields')} wide>
          {fields.length > 0 ? (
            <span className="flex flex-wrap gap-1.5">
              {fields.map((field, index) => (
                <span
                  key={`${String(field)}-${index}`}
                  className="rounded-md bg-canvas-deep px-1.5 py-0.5 font-mono text-[10px] text-ink-soft"
                >
                  {String(field)}
                </span>
              ))}
            </span>
          ) : (
            '—'
          )}
        </Detail>
        <Detail label={t('consent.rowStart')}>{displayValue(grant.row_start)}</Detail>
        <Detail label={t('consent.rowCount')}>{displayValue(grant.row_count)}</Detail>
        <Detail label={t('consent.purpose')} wide>
          {displayValue(grant.purpose)}
        </Detail>
        <Detail label={t('consent.scope')} wide>
          {displayValue(grant.scope)}
        </Detail>
        <Detail label={t('consent.grantedAt')}>{formatTime(grant.created_at, locale)}</Detail>
        <Detail label={t('consent.expiresAt')}>{formatTime(grant.expires_at, locale)}</Detail>
        {revoked && (
          <Detail label={t('consent.revokedAt')} wide>
            {formatTime(grant.revoked_at, locale)}
          </Detail>
        )}
      </dl>

      {error && (
        <p
          role="alert"
          className="mt-2 rounded-xl bg-blush-soft px-3 py-2 text-[11px] leading-relaxed text-[#B24B6D]"
        >
          {t('consent.actionFailed', { message: error })}
        </p>
      )}

      {active && (
        <div className="mt-2.5 flex justify-end">
          <button
            type="button"
            onClick={() => onRevoke(grant)}
            disabled={revoking}
            className="flex items-center gap-1.5 rounded-full border border-line px-3 py-1.5 text-[11px] text-muted transition hover:border-[#F3C6D3] hover:text-[#B24B6D] disabled:opacity-60"
          >
            {revoking && <Loader2 size={12} className="animate-spin" />}
            {revoking ? t('consent.revoking') : t('consent.revoke')}
          </button>
        </div>
      )}
    </div>
  )
}
