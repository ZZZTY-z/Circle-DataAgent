import { useEffect, type ReactNode } from 'react'
import { X } from 'lucide-react'
import { useTranslation } from 'react-i18next'

interface Props {
  open: boolean
  onClose: () => void
  children: ReactNode
  width?: string
  title?: ReactNode
}

export function Modal({ open, onClose, children, width = 'max-w-2xl', title }: Props) {
  const { t } = useTranslation()

  useEffect(() => {
    if (!open) return
    const handler = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [open, onClose])

  if (!open) return null

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-6">
      <div
        className="absolute inset-0 bg-[#1c1e24]/25 backdrop-blur-[3px]"
        onClick={onClose}
      />
      <div
        className={`relative z-10 w-full ${width} max-h-[88vh] overflow-hidden rounded-[28px] border border-white/60 bg-surface shadow-[0_30px_80px_-30px_rgba(24,28,40,0.4)] animate-fade-up`}
      >
        {title && (
          <div className="flex items-center justify-between border-b border-line px-6 py-4">
            <div className="text-[14px] font-medium text-ink">{title}</div>
            <button
              onClick={onClose}
              className="grid h-8 w-8 place-items-center rounded-full text-muted transition hover:bg-canvas-deep hover:text-ink"
              title={t('common.close')}
            >
              <X size={16} />
            </button>
          </div>
        )}
        <div className="scroll-thin max-h-[calc(88vh-64px)] overflow-y-auto">{children}</div>
      </div>
    </div>
  )
}
