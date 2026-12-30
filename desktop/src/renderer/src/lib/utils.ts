import type { CleanReport, I18nText } from '../types'

export function cx(...parts: (string | false | null | undefined)[]): string {
  return parts.filter(Boolean).join(' ')
}

export function tr(text: I18nText | string | undefined, locale: string): string {
  if (!text) return ''
  if (typeof text === 'string') return text
  return text[locale as 'zh' | 'en'] || text.zh || text.en || ''
}

export function nf(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  return new Intl.NumberFormat().format(value)
}

export function compact(value: number | null | undefined): string {
  if (value === null || value === undefined) return '—'
  if (Math.abs(value) >= 1_000_000) return `${(value / 1_000_000).toFixed(1)}M`
  if (Math.abs(value) >= 1_000) return `${(value / 1_000).toFixed(1)}k`
  return `${value}`
}

export function uid(): string {
  return Math.random().toString(36).slice(2, 10)
}

export function qualityTone(score: number): { labelKey: string; className: string } {
  if (score >= 90) return { labelKey: 'quality.excellent', className: 'bg-mint-soft text-[#1E8C7A]' }
  if (score >= 75) return { labelKey: 'quality.good', className: 'bg-accent-soft text-accent-deep' }
  if (score >= 55) return { labelKey: 'quality.fair', className: 'bg-peach-soft text-[#B4722F]' }
  return { labelKey: 'quality.poor', className: 'bg-blush-soft text-[#B24B6D]' }
}

export function typeTone(dtype: string): string {
  switch (dtype) {
    case 'numeric':
      return 'bg-accent-soft text-accent-deep'
    case 'categorical':
      return 'bg-mint-soft text-[#1E8C7A]'
    case 'datetime':
      return 'bg-peach-soft text-[#B4722F]'
    case 'boolean':
      return 'bg-blush-soft text-[#B24B6D]'
    default:
      return 'bg-canvas-deep text-muted'
  }
}

export function categoryTone(category: string): string {
  switch (category) {
    case 'quality':
      return 'bg-peach-soft text-[#B4722F]'
    case 'timeseries':
      return 'bg-accent-soft text-accent-deep'
    case 'group':
      return 'bg-mint-soft text-[#1E8C7A]'
    case 'relationship':
      return 'bg-[#EFEBFD] text-[#6C5CD6]'
    case 'categorical':
      return 'bg-blush-soft text-[#B24B6D]'
    case 'distribution':
      return 'bg-[#FBF3DC] text-[#A47B1E]'
    case 'model':
      return 'bg-[#E8ECFB] text-[#4056B8]'
    case 'cluster':
      return 'bg-[#E4F5F1] text-[#1E8C7A]'
    case 'interaction':
      return 'bg-[#F1ECFB] text-[#6C4FB8]'
    default:
      return 'bg-canvas-deep text-muted'
  }
}

export function formatPct(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined) return '—'
  return `${(value * 100).toFixed(digits)}%`
}

export function formatCleanReport(report: CleanReport, locale: string): string {
  const zh = locale !== 'en'
  const gain = report.quality_after - report.quality_before
  const lines: string[] = []
  lines.push(
    zh
      ? `**质量分 ${report.quality_before} → ${report.quality_after}**（${gain >= 0 ? '+' : ''}${gain}）`
      : `**Quality ${report.quality_before} → ${report.quality_after}** (${gain >= 0 ? '+' : ''}${gain})`
  )
  lines.push(
    zh
      ? `行数 ${nf(report.rows_before)} → ${nf(report.rows_after)}；列数 ${report.columns_before} → ${report.columns_after}`
      : `Rows ${nf(report.rows_before)} → ${nf(report.rows_after)}; columns ${report.columns_before} → ${report.columns_after}`
  )
  lines.push(
    zh
      ? `缺失率 ${report.missing_pct_before}% → ${report.missing_pct_after}%；重复行 ${nf(
          report.duplicates_before
        )} → ${nf(report.duplicates_after)}`
      : `Missing ${report.missing_pct_before}% → ${report.missing_pct_after}%; duplicates ${nf(
          report.duplicates_before
        )} → ${nf(report.duplicates_after)}`
  )

  const names = (columns: string[] | undefined) => {
    if (!columns || columns.length === 0) return ''
    const head = columns.slice(0, 4).join(zh ? '、' : ', ')
    return columns.length > 4
      ? zh
        ? `（${head} 等 ${columns.length} 列）`
        : ` (${head} +${columns.length - 4} more)`
      : `（${head}）`
  }

  for (const change of report.changes) {
    const count = nf(change.count)
    switch (change.kind) {
      case 'dedupe':
        lines.push(zh ? `- 删除完全重复行 ${count}` : `- Removed ${count} duplicate rows`)
        break
      case 'dedupe_after_fill':
        lines.push(zh ? `- 填补后再次去重 ${count}` : `- Removed ${count} duplicates created by imputation`)
        break
      case 'fill_missing':
        lines.push(
          zh
            ? `- 填充缺失值 ${count} 个${names(change.columns)}`
            : `- Filled ${count} missing cells${names(change.columns)}`
        )
        break
      case 'drop_constant':
        lines.push(zh ? `- 删除常量列 ${count} 列` : `- Dropped ${count} constant columns`)
        break
      case 'drop_columns':
        lines.push(
          zh
            ? `- 按要求删除特征列 ${count} 列${names(change.columns)}`
            : `- Removed ${count} requested feature columns${names(change.columns)}`
        )
        break
      case 'drop_high_missing':
        lines.push(
          zh
            ? `- 删除高缺失列 ${count} 列（缺失 >60%）${names(change.columns)}`
            : `- Dropped ${count} columns missing >60%${names(change.columns)}`
        )
        break
      case 'drop_missing_rows':
        lines.push(zh ? `- 删除含缺失的行 ${count}` : `- Dropped ${count} rows with missing values`)
        break
      case 'outliers':
        lines.push(
          change.method === 'remove'
            ? zh
              ? `- 删除异常行 ${count}${names(change.columns)}`
              : `- Removed ${count} outlier rows${names(change.columns)}`
            : zh
              ? `- 截断异常值 ${count} 个${names(change.columns)}`
              : `- Clipped ${count} outlier values${names(change.columns)}`
        )
        break
      case 'copy_only':
        lines.push(zh ? '- 数据本身较干净，仅创建副本' : '- Data was already clean; only a copy was created')
        break
      case 'filter':
        lines.push(zh ? `- 按条件筛选：保留子集，未保留 ${count} 行` : `- Filtered rows: kept subset, ${count} rows excluded`)
        break
      case 'select_columns':
        lines.push(zh ? `- 选择保留 ${count} 列${names(change.columns)}` : `- Kept ${count} columns${names(change.columns)}`)
        break
      case 'rename_columns':
        lines.push(zh ? `- 重命名 ${count} 列` : `- Renamed ${count} columns`)
        break
      case 'sort_rows':
        lines.push(zh ? `- 按 ${count} 个键排序` : `- Sorted by ${count} key(s)`)
        break
      case 'compute_column':
        lines.push(zh ? `- 计算新字段${names(change.columns)}` : `- Added computed column${names(change.columns)}`)
        break
      case 'cast_types':
        lines.push(zh ? `- 转换 ${count} 列类型${names(change.columns)}` : `- Converted ${count} column types${names(change.columns)}`)
        break
      case 'bin_column':
        lines.push(zh ? `- 数值分箱 ${count} 箱${names(change.columns)}` : `- Binned into ${count} bins${names(change.columns)}`)
        break
      case 'join':
        lines.push(zh ? `- 多表关联，纳入 ${count} 列` : `- Joined datasets, ${count} columns added`)
        break
      case 'pivot':
        lines.push(zh ? `- 生成透视汇总表（${count} 列）` : `- Built pivot summary (${count} columns)`)
        break
      default:
        lines.push(zh ? `- 数据处理：${change.kind}（${count}）` : `- Data operation: ${change.kind} (${count})`)
        break
    }
  }
  if ((report.superseded_copies_removed || 0) > 0) {
    const removed = nf(report.superseded_copies_removed)
    lines.push(
      zh
        ? `- 已清理旧副本 ${removed} 个，仅保留原始数据集和本次生成的最新副本`
        : `- Removed ${removed} superseded copies; only the original and this latest copy are kept`
    )
  }
  if (report.notes && report.notes.length > 0) {
    const noteText = report.notes.map((note) => {
      const [code, ...parts] = note.split(':')
      const column = parts.join(':')
      const label =
        code === 'skipped_mixed_type'
          ? zh
            ? '数值填补跳过（含非数值内容）'
            : 'Numeric imputation skipped (mixed values)'
          : code === 'skipped_non_numeric'
            ? zh
              ? '数值填补跳过（非数值列）'
              : 'Numeric imputation skipped (non-numeric)'
            : code
      return column ? `${column}: ${label}` : label
    })
    lines.push(
      zh
        ? `- 未自动处理：${noteText.join('；')}`
        : `- Skipped: ${noteText.join('; ')}`
    )
  }
  if (report.high_cardinality_columns && report.high_cardinality_columns.length > 0) {
    const cols = report.high_cardinality_columns
    const head = cols.slice(0, 4).join(zh ? '、' : ', ')
    const tail = cols.length > 4 ? (zh ? ` 等 ${cols.length} 列` : ` +${cols.length - 4} more`) : ''
    lines.push(
      zh
        ? `- 保留高基数字段 ${cols.length} 个（${head}${tail}）：属于建模注意项，未自动删除`
      : `- Kept ${cols.length} high-cardinality columns (${head}${tail}); modeling notes, not auto-dropped`
    )
  }
  if (report.remaining_issues && report.remaining_issues.length > 0) {
    const issueLabels: Record<string, string> = zh
      ? {
          high_missing: '缺失率仍偏高',
          outliers: '仍有异常值',
          constant: '仍有常量列',
          high_cardinality: '高基数字段'
        }
      : {
          high_missing: 'high missingness remains',
          outliers: 'outliers remain',
          constant: 'constant columns remain',
          high_cardinality: 'high-cardinality fields'
        }
    const remaining = report.remaining_issues
      .filter((issue) => issue.code !== 'high_cardinality')
      .map((issue) => {
        const label = issueLabels[issue.code] || issue.code
        return issue.column ? `${issue.column}: ${label}` : label
      })
      .slice(0, 6)
    if (remaining.length > 0) {
      lines.push(
        zh
          ? `- 清洗后仍有质量提示：${remaining.join('；')}`
          : `- Remaining quality notes: ${remaining.join('; ')}`
      )
    }
  }
  return lines.join('\n')
}
