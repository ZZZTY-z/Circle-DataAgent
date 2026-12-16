import { useEffect, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { ArrowUp, ShieldCheck, Square } from 'lucide-react'

interface Props {
  disabled?: boolean
  streaming?: boolean
  onSend: (text: string) => void
  onStop: () => void
  placeholder?: string
}

export function Composer({ disabled, streaming, onSend, onStop, placeholder }: Props) {
  const { t } = useTranslation()
  const [value, setValue] = useState('')
  const ref = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    const element = ref.current
    if (!element) return
    element.style.height = '0px'
    element.style.height = `${Math.min(element.scrollHeight, 168)}px`
  }, [value])

  const submit = () => {
    const text = value.trim()
    if (!text || disabled || streaming) return
    onSend(text)
    setValue('')
  }

  return (
    <div className="px-6 pb-5 pt-2 print:hidden">
      <div className="mx-auto max-w-[760px]">
        <div className="rounded-[26px] border border-line bg-surface p-1.5 shadow-soft transition focus-within:border-[#CFDDF8] focus-within:shadow-[0_18px_44px_-26px_rgba(91,141,239,0.4)]">
          <textarea
            ref={ref}
            rows={1}
            value={value}
            disabled={disabled}
            onChange={(event) => setValue(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && !event.shiftKey) {
                event.preventDefault()
                submit()
              }
            }}
            placeholder={placeholder || t('chat.placeholder')}
            className="scroll-thin w-full resize-none bg-transparent px-4 pb-1 pt-3 text-[13.5px] leading-relaxed text-ink outline-none placeholder:text-muted/80 disabled:opacity-60"
          />
          <div className="flex items-center justify-between gap-3 px-2.5 pb-1.5 pt-1">
            <span className="flex items-center gap-1.5 pl-1.5 text-[10.5px] text-muted">
              <ShieldCheck size={12} className="text-mint" />
              {t('chat.hint')}
            </span>
            {streaming ? (
              <button
                onClick={onStop}
                className="grid h-9 w-9 place-items-center rounded-full bg-ink text-white transition hover:bg-ink-soft"
                title={t('chat.stop')}
              >
                <Square size={13} fill="currentColor" />
              </button>
            ) : (
              <button
                onClick={submit}
                disabled={disabled || !value.trim()}
                className="grid h-9 w-9 place-items-center rounded-full bg-gradient-to-br from-[#6E9BF5] to-[#5B8DEF] text-white shadow-[0_8px_18px_-10px_rgba(91,141,239,0.9)] transition enabled:hover:brightness-105 disabled:cursor-not-allowed disabled:opacity-35"
                title={t('chat.send')}
              >
                <ArrowUp size={17} />
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
