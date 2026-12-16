import { useTranslation } from 'react-i18next'
import { ChevronDown, CircleAlert, CircleCheck, Loader2 } from 'lucide-react'
import type { ToolState } from '../types'
import { cx } from '../lib/utils'

export function ToolTimeline({ tools }: { tools?: ToolState[] }) {
  const { t } = useTranslation()
  if (!tools || tools.length === 0) return null
  const running = tools.some((tool) => tool.status === 'running')

  return (
    <details className="group mb-3 rounded-2xl border border-line/80 bg-canvas/70 px-3.5 py-2.5 print:hidden">
      <summary className="flex cursor-pointer list-none items-center gap-2 text-[11.5px] text-muted">
        <span
          className={cx(
            'h-1.5 w-1.5 rounded-full',
            running ? 'animate-pulse bg-accent' : 'bg-mint'
          )}
        />
        <span>{running ? t('chat.thinking') : t('chat.completed', { count: tools.length })}</span>
        <ChevronDown
          size={13}
          className="ml-auto transition-transform duration-200 group-open:rotate-180"
        />
      </summary>
      <div className="mt-2.5 space-y-1.5">
        {tools.map((tool) => (
          <div key={tool.id} className="flex items-start gap-2 text-[11.5px]">
            <span className="mt-0.5 shrink-0">
              {tool.status === 'running' ? (
                <Loader2 size={12} className="animate-spin text-accent" />
              ) : tool.status === 'error' ? (
                <CircleAlert size={12} className="text-blush" />
              ) : (
                <CircleCheck size={12} className="text-mint" />
              )}
            </span>
            <span className="shrink-0 font-medium text-ink-soft">{tool.title}</span>
            <span className="min-w-0 flex-1 truncate text-muted">{tool.summary || ''}</span>
            {tool.tokens !== undefined && tool.tokens > 0 && (
              <span className="shrink-0 text-[10px] tabular-nums text-muted/70">
                {tool.tokens}t
              </span>
            )}
          </div>
        ))}
      </div>
    </details>
  )
}
