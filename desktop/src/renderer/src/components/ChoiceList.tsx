import { useTranslation } from 'react-i18next'
import { PenLine } from 'lucide-react'
import type { Choices } from '../types'

interface Props {
  choices: Choices
  onChoose: (prompt: string) => void
  onCustom: () => void
}

export function ChoiceList({ choices, onChoose, onCustom }: Props) {
  const { t } = useTranslation()
  if (!choices.options.length) return null

  return (
    <div className="mt-4 rounded-3xl border border-line bg-surface p-4 shadow-soft">
      <p className="text-[10px] font-medium uppercase tracking-[0.14em] text-muted">
        {t('chat.nextStep')}
      </p>
      <p className="mt-1 text-[12px] leading-relaxed text-ink-soft">{choices.question}</p>

      <div className="mt-3 space-y-1.5">
        {choices.options.map((option) => (
          <button
            key={option.letter}
            onClick={() => onChoose(option.prompt)}
            className="group flex w-full items-start gap-3 rounded-2xl border border-line bg-canvas/40 px-3 py-2.5 text-left transition hover:border-[#CFDDF8] hover:bg-accent-soft/40"
          >
            <span className="mt-0.5 grid h-6 w-6 shrink-0 place-items-center rounded-full bg-white text-[10.5px] font-semibold text-accent-deep ring-1 ring-line">
              {option.letter}
            </span>
            <span className="min-w-0 flex-1">
              <span className="block text-[12px] font-medium text-ink">{option.title}</span>
              <span className="mt-0.5 block text-[10.5px] leading-relaxed text-muted">
                {option.description}
              </span>
            </span>
          </button>
        ))}

        <button
          onClick={onCustom}
          className="flex w-full items-center gap-3 rounded-2xl border border-dashed border-line px-3 py-2.5 text-left transition hover:border-[#CFDDF8] hover:bg-accent-soft/30"
        >
          <span className="grid h-6 w-6 place-items-center rounded-full bg-canvas-deep text-[10.5px] font-semibold text-muted">
            D
          </span>
          <span className="flex items-center gap-1.5 text-[11.5px] text-muted">
            <PenLine size={12} />
            {t('chat.writeOwn')}
          </span>
        </button>
      </div>
    </div>
  )
}
