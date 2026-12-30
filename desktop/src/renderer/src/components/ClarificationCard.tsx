import { useEffect, useState } from 'react'
import type { ClarificationAnswer, ClarificationRequest } from '../types'

interface Props {
  request: ClarificationRequest
  locale: string
  disabled?: boolean
  onAnswer: (request: ClarificationRequest, answer: ClarificationAnswer, text: string) => void
}

/**
 * Neutral clarification choices.  None is preselected; answering only carries
 * a semantic choice and can never change privacy level, consent or grants.
 */
export function ClarificationCard({ request, locale, disabled, onAnswer }: Props) {
  const [custom, setCustom] = useState('')
  const zh = locale !== 'en'
  useEffect(() => setCustom(''), [request.id])

  const answer = (value: ClarificationAnswer, text: string) => {
    onAnswer(request, { ...value, question_id: request.id }, text)
  }

  return (
    <section className="mt-3 rounded-2xl border border-[#DCE4F2] bg-surface p-3">
      <p className="text-[12.5px] font-medium text-ink">{request.question}</p>
      <p className="mt-1 text-[10.5px] leading-relaxed text-muted">{request.why}</p>
      <div className="mt-2.5 flex flex-wrap gap-2">
        {request.options.map((option) => (
          <button
            key={option.id}
            type="button"
            disabled={disabled}
            title={option.description}
            onClick={() => answer({ action: 'option', option_id: option.id }, option.label)}
            className="rounded-xl border border-line bg-canvas px-2.5 py-1.5 text-left text-[11px] text-ink-soft transition hover:border-[#CFDDF8] disabled:opacity-50"
          >
            {option.label}
          </button>
        ))}
      </div>
      {request.allow_custom && (
        <div className="mt-2 flex gap-2">
          <input
            value={custom}
            maxLength={200}
            disabled={disabled}
            onChange={(event) => setCustom(event.target.value)}
            placeholder={zh ? '其他口径（可选）' : 'Other definition (optional)'}
            className="min-w-0 flex-1 rounded-xl border border-line bg-canvas px-2.5 py-1.5 text-[11px] outline-none focus:border-[#CFDDF8]"
          />
          <button
            type="button"
            disabled={disabled || !custom.trim()}
            onClick={() => answer({ action: 'custom', text: custom.trim() }, custom.trim())}
            className="rounded-xl border border-line px-2.5 py-1.5 text-[11px] text-ink-soft disabled:opacity-40"
          >
            {zh ? '提交' : 'Submit'}
          </button>
        </div>
      )}
      <div className="mt-2 flex gap-2">
        {request.allow_skip && (
          <button
            type="button"
            disabled={disabled}
            onClick={() => answer({ action: 'skip' }, zh ? '跳过口径确认，仅作探索性描述' : 'Skip confirmation; exploratory description only')}
            className="text-[10.5px] text-muted underline disabled:opacity-50"
          >
            {zh ? '跳过' : 'Skip'}
          </button>
        )}
        {request.allow_reject && (
          <button
            type="button"
            disabled={disabled}
            onClick={() => answer({ action: 'reject' }, zh ? '拒绝确认口径' : 'Reject confirmation')}
            className="text-[10.5px] text-muted underline disabled:opacity-50"
          >
            {zh ? '拒绝' : 'Reject'}
          </button>
        )}
      </div>
    </section>
  )
}
