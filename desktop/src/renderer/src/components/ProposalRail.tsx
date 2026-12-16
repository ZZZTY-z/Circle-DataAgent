import { useTranslation } from 'react-i18next'
import { ArrowUpRight, Clock3, ListChecks, RefreshCw } from 'lucide-react'
import type { Proposal } from '../types'
import { categoryTone, cx, tr } from '../lib/utils'

interface Props {
  proposals: Proposal[]
  locale: string
  onPick: (proposal: Proposal) => void
  onRefresh: () => void
  refreshing?: boolean
}

export function ProposalRail({ proposals, locale, onPick, onRefresh, refreshing }: Props) {
  const { t } = useTranslation()
  if (proposals.length === 0) return null

  return (
    <div className="mt-5 print:hidden">
      <div className="mb-2.5 flex items-start justify-between gap-3 px-0.5">
        <div>
          <p className="text-[13px] font-medium text-ink">{t('chat.proposals')}</p>
          <p className="mt-0.5 text-[11.5px] text-muted">{t('chat.proposalsHint')}</p>
        </div>
        <button
          onClick={onRefresh}
          disabled={refreshing}
          className="flex shrink-0 items-center gap-1.5 rounded-full border border-line bg-surface px-2.5 py-1.5 text-[11px] text-muted transition hover:text-ink disabled:opacity-50"
        >
          <RefreshCw size={12} className={refreshing ? 'animate-spin' : ''} />
          {t('chat.regenerate')}
        </button>
      </div>

      <div className="scroll-thin -mx-1 flex gap-3 overflow-x-auto px-1 pb-2 pt-0.5">
        {proposals.map((proposal) => (
          <button
            key={proposal.id}
            onClick={() => onPick(proposal)}
            className="group flex w-[286px] shrink-0 flex-col rounded-3xl border border-line bg-surface p-4 text-left shadow-soft transition duration-200 hover:-translate-y-0.5 hover:border-[#D9E3F8] hover:shadow-[0_18px_40px_-20px_rgba(91,141,239,0.35)]"
          >
            <span
              className={cx(
                'mb-2.5 inline-flex w-fit items-center rounded-full px-2 py-0.5 text-[10.5px] font-medium',
                categoryTone(proposal.category)
              )}
            >
              {t(`cat.${proposal.category}`, proposal.category)}
            </span>
            <span className="line-clamp-2 text-[13.5px] font-medium leading-snug text-ink">
              {tr(proposal.title, locale)}
            </span>
            <span className="mt-1.5 line-clamp-3 text-[11.5px] leading-relaxed text-muted">
              {tr(proposal.rationale, locale)}
            </span>
            <span className="mt-3 flex items-center gap-3 text-[10.5px] text-muted">
              <span className="flex items-center gap-1">
                <ListChecks size={11} />
                {t('chat.steps', { n: proposal.steps.length })}
              </span>
              <span className="flex items-center gap-1">
                <Clock3 size={11} />
                {t('chat.est', { n: proposal.seconds })}
              </span>
              <span className="ml-auto grid h-7 w-7 place-items-center rounded-full bg-canvas-deep text-ink-soft transition group-hover:bg-accent group-hover:text-white">
                <ArrowUpRight size={14} />
              </span>
            </span>
          </button>
        ))}
      </div>
    </div>
  )
}
