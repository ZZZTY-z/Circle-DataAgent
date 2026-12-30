import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { useTranslation } from 'react-i18next'
import type { Artifact, ClarificationAnswer, ClarificationRequest, Message } from '../types'
import { ChartCard, TableCard } from './ChartCard'
import { ToolTimeline } from './ToolTimeline'
import { ChoiceList } from './ChoiceList'
import { ClarificationCard } from './ClarificationCard'
import { cx } from '../lib/utils'
import appMark from '../assets/app-mark.png'

interface Props {
  message: Message
  datasetName: string
  insights: { zh: string[]; en: string[] } | null
  locale: string
  artifacts: Record<string, Artifact>
  onExpandArtifact: (artifact: Artifact) => void
  onChoose: (prompt: string) => void
  onCustom: () => void
  onClarify?: (
    request: ClarificationRequest,
    answer: ClarificationAnswer,
    text: string
  ) => void
  clarifying?: boolean
}

export function MessageRow({
  message,
  datasetName,
  insights,
  locale,
  artifacts,
  onExpandArtifact,
  onChoose,
  onCustom,
  onClarify,
  clarifying
}: Props) {
  const { t } = useTranslation()

  if (message.role === 'user') {
    return (
      <div className="flex justify-end animate-fade-up">
        <div className="max-w-[76%] whitespace-pre-wrap rounded-[24px] rounded-br-lg border border-[#DCE6FB] bg-accent-soft px-[18px] py-3 text-[13.5px] leading-relaxed text-ink shadow-[0_1px_2px_rgba(24,28,40,0.03)]">
          {message.content}
        </div>
      </div>
    )
  }

  if (message.kind === 'insights') {
    const bullets = insights ? insights[locale as 'zh' | 'en'] || insights.zh : []
    return (
      <div className="flex gap-3 animate-fade-up">
        <AssistantAvatar />
        <div className="min-w-0 flex-1 pt-0.5">
          <p className="text-[13.5px] font-medium text-ink">
            {t('chat.greeting', { name: datasetName })}
          </p>
          <ul className="mt-2.5 space-y-1.5">
            {bullets.map((bullet, index) => (
              <li key={index} className="flex gap-2.5 text-[13px] leading-relaxed text-ink-soft">
                <span className="mt-[8px] h-1.5 w-1.5 shrink-0 rounded-full bg-accent/60" />
                <span>{bullet}</span>
              </li>
            ))}
          </ul>
          <p className="mt-3 text-[11.5px] text-muted">{t('chat.greetingHint')}</p>
        </div>
      </div>
    )
  }

  const attached = (message.artifactIds || [])
    .map((id) => artifacts[id])
    .filter((artifact): artifact is Artifact => Boolean(artifact))

  return (
    <div className="flex gap-3 animate-fade-up">
      <AssistantAvatar />
      <div className="min-w-0 flex-1 pt-0.5">
        <ToolTimeline tools={message.tools} />

        {message.content ? (
          <div className={cx('prose-chat', message.error && 'text-[#B24B6D]')}>
            <ReactMarkdown
              remarkPlugins={[remarkGfm]}
              components={{
                a: ({ children, href }) => (
                  <a href={href} target="_blank" rel="noreferrer" className="text-accent underline">
                    {children}
                  </a>
                )
              }}
            >
              {message.content}
            </ReactMarkdown>
            {message.pending && <span className="caret" />}
          </div>
        ) : message.pending ? (
          <div className="flex items-center gap-1.5 py-1">
            <span className="h-1.5 w-1.5 rounded-full bg-muted/60 dot-1" />
            <span className="h-1.5 w-1.5 rounded-full bg-muted/60 dot-2" />
            <span className="h-1.5 w-1.5 rounded-full bg-muted/60 dot-3" />
          </div>
        ) : null}

        {attached.length > 0 && (
          <div className="mt-4 grid gap-3">
            {attached.map((artifact) =>
              artifact.kind === 'chart' && artifact.plotly ? (
                <ChartCard
                  key={artifact.id}
                  artifact={artifact}
                  locale={locale}
                  onExpand={() => onExpandArtifact(artifact)}
                />
              ) : artifact.table ? (
                <TableCard
                  key={artifact.id}
                  artifact={artifact}
                  locale={locale}
                  onExpand={() => onExpandArtifact(artifact)}
                />
              ) : null
            )}
          </div>
        )}

        {message.choices && (
          <ChoiceList
            choices={message.choices}
            onChoose={onChoose}
            onCustom={onCustom}
          />
        )}
        {message.clarification && onClarify && (
          <ClarificationCard
            request={message.clarification}
            locale={locale}
            disabled={clarifying}
            onAnswer={onClarify}
          />
        )}
      </div>
    </div>
  )
}

function AssistantAvatar() {
  return (
    <img
      src={appMark}
      alt=""
      className="mt-0.5 h-8 w-8 shrink-0 rounded-full object-contain"
    />
  )
}
