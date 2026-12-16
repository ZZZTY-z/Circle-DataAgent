import { useTranslation } from 'react-i18next'
import { BarChart3, BrainCircuit, FileSpreadsheet, ShieldCheck, Upload } from 'lucide-react'
import appMark from '../assets/app-mark.png'

interface Props {
  onUpload: () => void
  onDemo: () => void
  demoBusy: boolean
}

export function EmptyState({ onUpload, onDemo, demoBusy }: Props) {
  const { t } = useTranslation()

  return (
    <div className="aurora flex min-h-0 flex-1 items-center justify-center overflow-y-auto px-8 py-10">
      <div className="w-full max-w-[560px] text-center">
        <img
          src={appMark}
          alt=""
          className="mx-auto h-20 w-20 rounded-full object-contain"
        />

        <h1 className="mt-6 text-[27px] font-semibold leading-tight tracking-tight text-ink">
          {t('empty.title')}
        </h1>
        <p className="mx-auto mt-3 max-w-[460px] text-[13px] leading-relaxed text-muted">
          {t('empty.subtitle')}
        </p>

        <div className="mt-7 flex flex-wrap items-center justify-center gap-2.5">
          <button
            onClick={onUpload}
            className="flex items-center gap-2 rounded-full bg-ink px-5 py-2.5 text-[12.5px] font-medium text-white transition hover:bg-ink-soft"
          >
            <Upload size={14} />
            {t('empty.upload')}
          </button>
          <button
            onClick={onDemo}
            disabled={demoBusy}
            className="flex items-center gap-2 rounded-full border border-line bg-surface px-5 py-2.5 text-[12.5px] font-medium text-ink transition hover:border-[#D9E3F8] disabled:opacity-60"
          >
            <FileSpreadsheet size={14} className="text-accent" />
            {demoBusy ? t('common.loading') : t('empty.demo')}
          </button>
        </div>

        <p className="mt-4 text-[11px] text-muted/90">{t('empty.formats')}</p>

        <div className="mx-auto mt-9 grid max-w-[470px] grid-cols-3 gap-2.5">
          {[
            { icon: ShieldCheck, label: t('empty.privacy') },
            { icon: BrainCircuit, label: t('chat.proposals') },
            { icon: BarChart3, label: t('panel.artifacts') }
          ].map(({ icon: Icon, label }) => (
            <div
              key={label}
              className="rounded-2xl border border-white/70 bg-white/60 px-2.5 py-3 text-[10.5px] text-muted backdrop-blur"
            >
              <Icon size={15} className="mx-auto mb-1.5 text-accent/80" />
              {label}
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
