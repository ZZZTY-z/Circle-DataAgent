import { useTranslation } from 'react-i18next'
import { Database, Languages, Settings2, ShieldCheck } from 'lucide-react'
import type { Health } from '../types'
import { cx } from '../lib/utils'
import appMark from '../assets/app-mark.png'

interface Props {
  health: Health | null
  locale: string
  onSettings: () => void
  onToggleLang: () => void
  datasetName?: string
}

export function TitleBar({ health, locale, onSettings, onToggleLang, datasetName }: Props) {
  const { t } = useTranslation()
  const isMac = window.desktop?.platform === 'darwin'

  return (
    <header
      className={cx(
        'drag relative z-20 flex h-11 shrink-0 items-center gap-3 bg-canvas/80 backdrop-blur print:hidden',
        isMac ? 'pl-[84px] pr-4' : 'pl-4 pr-[148px]'
      )}
    >
      <div className="flex items-center gap-2.5">
        <img
          src={appMark}
          alt=""
          className="h-7 w-7 rounded-full object-contain"
        />
        <div className="flex items-baseline gap-2">
          <span className="text-[13px] font-semibold tracking-tight text-ink">{t('app.name')}</span>
          <span className="hidden text-[10.5px] text-muted lg:inline">{t('app.tagline')}</span>
        </div>
      </div>

      {datasetName && (
        <div className="no-drag ml-2 hidden min-w-0 items-center gap-1.5 rounded-full border border-line bg-surface/80 px-2.5 py-1 text-[10.5px] text-muted md:flex">
          <Database size={11} />
          <span className="max-w-[220px] truncate">{datasetName}</span>
        </div>
      )}

      <div className="no-drag ml-auto flex items-center gap-1.5">
        <div
          className={cx(
            'hidden items-center gap-1.5 rounded-full border px-2.5 py-1 text-[10.5px] sm:flex',
            health?.model_configured
              ? 'border-[#CFEFE8] bg-mint-soft/70 text-[#1E8C7A]'
              : 'border-[#F3DFC9] bg-peach-soft/70 text-[#B4722F]'
          )}
        >
          <span
            className={cx(
              'h-1.5 w-1.5 rounded-full',
              health?.model_configured ? 'bg-mint' : 'bg-peach'
            )}
          />
          {health?.model_configured ? t('nav.modelReady') : t('nav.modelMissing')}
        </div>

        <div className="hidden items-center gap-1.5 rounded-full border border-line bg-surface/80 px-2.5 py-1 text-[10.5px] text-muted lg:flex">
          <ShieldCheck size={11} className="text-mint" />
          {t('nav.privacy')}
        </div>

        <button
          onClick={onToggleLang}
          className="flex h-7 items-center gap-1 rounded-full px-2 text-[10.5px] text-muted transition hover:bg-canvas-deep hover:text-ink"
          title="Language"
        >
          <Languages size={13} />
          {locale === 'zh' ? 'EN' : '中'}
        </button>

        <button
          onClick={onSettings}
          className="grid h-7 w-7 place-items-center rounded-full text-muted transition hover:bg-canvas-deep hover:text-ink"
          title={t('nav.settings')}
        >
          <Settings2 size={15} />
        </button>
      </div>
    </header>
  )
}
