import { useEffect, useState } from 'react'
import { createPortal } from 'react-dom'
import { Table2 } from 'lucide-react'
import { api } from '../api'
import { nf } from '../lib/utils'
import { Modal } from './Modal'

type Props = { id: string; name: string; zh: boolean }
type Preview = Awaited<ReturnType<typeof api.preview>>

export function DataPreview({ id, name, zh }: Props) {
  const [open, setOpen] = useState(false)
  const [data, setData] = useState<Preview | null>(null)
  const [error, setError] = useState('')
  const [query, setQuery] = useState('')
  const [missing, setMissing] = useState(false)

  useEffect(() => {
    if (!open) return
    const controller = new AbortController()
    api.preview(id, controller.signal)
      .then(result => { if (!controller.signal.aborted) setData(result) })
      .catch(err => { if (!controller.signal.aborted) setError(err.message) })
    return () => controller.abort()
  }, [id, open])

  const needle = query.trim().toLowerCase()
  const rows = data?.rows.map((row, index) => ({ row, index })).filter(({ row }) =>
    (!missing || row.includes(null)) &&
    (!needle || row.some(value => String(value ?? '').toLowerCase().includes(needle)))
  )
  const title = zh ? '数据预览' : 'Data preview'

  return (
    <>
      <button title={title} aria-label={title} onClick={() => setOpen(true)}
        className="flex items-center gap-1.5 rounded-full border border-line bg-surface px-3 py-1.5 text-[11px] text-ink-soft hover:text-accent">
        <Table2 size={13} />
        <span className="hidden 2xl:inline">{title}</span>
      </button>
      {open && createPortal(
        <Modal open width="max-w-5xl" title={title} onClose={() => {
          setOpen(false)
          setData(null)
          setError('')
          setQuery('')
          setMissing(false)
        }}>
          <div className="space-y-3 p-5 text-xs text-ink-soft">
            <p className="truncate font-medium text-ink" title={name}>{name}</p>
            {error ? <p role="alert">{error}</p> : !data ? (
              <p>{zh ? '正在读取本地数据…' : 'Reading local data…'}</p>
            ) : (
              <>
                <div className="flex flex-wrap items-center gap-4">
                  <input autoFocus type="search" value={query} onChange={e => setQuery(e.target.value)}
                    placeholder={zh ? '在预览行中搜索' : 'Search preview rows'}
                    className="rounded-xl border border-line bg-canvas px-3 py-2 outline-accent" />
                  <label className="flex items-center gap-2">
                    <input type="checkbox" checked={missing} onChange={e => setMissing(e.target.checked)} />
                    {zh ? '只看含缺失值的行' : 'Rows with missing values'}
                  </label>
                  <span className="ml-auto text-muted" aria-live="polite">
                    {zh ? `共 ${nf(data.total)} 行 · 预览前 ${data.rows.length} 行 · 显示 ${rows?.length} 行`
                      : `${nf(data.total)} total · First ${data.rows.length} rows · ${rows?.length} shown`}
                  </span>
                </div>
                <div className="scroll-thin max-h-[54vh] overflow-auto rounded-xl border border-line">
                  <table className="w-full border-separate border-spacing-0 text-left tabular-nums">
                    <thead className="sticky top-0 z-10 bg-canvas text-ink">
                      <tr>
                        <th className="sticky left-0 bg-canvas px-3 py-2">#</th>
                        {data.columns.map(col => (
                          <th key={col} className="whitespace-nowrap px-3 py-2 font-medium">{col}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {rows?.map(({ row, index }) => (
                        <tr key={index} className="hover:bg-canvas">
                          <th scope="row" className="sticky left-0 border-t border-line bg-canvas px-3 py-2 font-normal text-muted">{index + 1}</th>
                          {row.map((value, i) => (
                            <td key={i} title={String(value ?? '')} className="max-w-72 truncate border-t border-line px-3 py-2">
                              {value === null ? <span className="text-amber-700">{zh ? '缺失' : 'NULL'}</span> : String(value)}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  {!rows?.length && <p className="p-6 text-center text-muted">{zh ? '预览范围内没有匹配的行' : 'No matching rows in this preview'}</p>}
                </div>
              </>
            )}
          </div>
        </Modal>, document.body
      )}
    </>
  )
}
