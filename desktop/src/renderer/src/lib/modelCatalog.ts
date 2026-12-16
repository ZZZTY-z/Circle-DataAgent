import type { Profile } from '../types'

export interface I18n {
  zh: string
  en: string
}

export type FieldKind = 'column' | 'columns' | 'number' | 'boolean' | 'select'
export type Accept = 'numeric' | 'categorical' | 'datetime' | 'any'

export interface CatalogField {
  key: string
  label: I18n
  kind: FieldKind
  accept?: Accept
  allowPii?: boolean
  optional?: boolean
  options?: { value: string; label: I18n }[]
  min?: number
  max?: number
  step?: number
  hint?: I18n
}

export interface CatalogEntry {
  id: string
  tool: string
  category: 'linear' | 'nonlinear' | 'timeseries' | 'unsupervised' | 'chart' | 'data' | 'stats'
  title: I18n
  description: I18n
  fields: CatalogField[]
  fixed?: Record<string, unknown>
  menuOnly?: boolean
  defaults: (profile: Profile) => Record<string, unknown>
  recommendation?: (profile: Profile, values: Record<string, unknown>) => I18n
}

const L = (zh: string, en: string): I18n => ({ zh, en })

const numeric = (p: Profile) => p.columns.filter((c) => c.dtype === 'numeric' && !c.is_pii)
const categorical = (p: Profile) =>
  p.columns.filter((c) => (c.dtype === 'categorical' || c.dtype === 'boolean') && !c.is_pii)
const datetimes = (p: Profile) => p.columns.filter((c) => c.dtype === 'datetime' && !c.is_pii)
const allColumns = (p: Profile) => p.columns.filter((c) => !c.is_pii)

const firstTarget = (p: Profile) =>
  p.target_candidates[0] || numeric(p)[0]?.name || allColumns(p)[0]?.name || ''
const firstNumeric = (p: Profile) => numeric(p)[0]?.name || ''
const firstCat = (p: Profile) => categorical(p)[0]?.name || ''
const firstTime = (p: Profile) => p.time_column || datetimes(p)[0]?.name || ''
const firstBinary = (p: Profile) => {
  const binary = p.columns.find(
    (c) =>
      !c.is_pii &&
      c.unique === 2 &&
      (c.dtype === 'numeric' || c.dtype === 'boolean' || c.dtype === 'categorical')
  )
  return binary?.name || firstCat(p) || firstNumeric(p)
}
const topFeatures = (p: Profile, k = 4) =>
  numeric(p)
    .filter((c) => c.name !== firstTarget(p))
    .slice(0, k)
    .map((c) => c.name)

const targetField = (accept: Accept = 'any'): CatalogField => ({
  key: 'target',
  label: L('目标变量（因变量）', 'Target (dependent variable)'),
  kind: 'column',
  accept
})

const featuresField = (): CatalogField => ({
  key: 'features',
  label: L('特征变量（自变量）', 'Features (independent variables)'),
  kind: 'columns',
  accept: 'any',
  optional: true,
  hint: L('可多选；留空时使用全部数值特征', 'Multi-select; empty uses all numeric features')
})

const featureDefaults = (p: Profile) => ({ target: firstTarget(p), features: topFeatures(p) })

const treeRecommendation = (p: Profile, values: Record<string, unknown>): I18n => {
  const depth = Number(values.max_depth) || 4
  const leaf = Number(values.min_samples_leaf) || 3
  return L(
    `数据量 ${p.rows.toLocaleString()} 行，建议最大深度 ${depth}、叶节点最少 ${leaf} 个样本；先在测试集上对比准确率/R²。`,
    `${p.rows.toLocaleString()} rows: start with depth ${depth} and at least ${leaf} samples per leaf; compare test accuracy/R².`
  )
}

const mgmt = (p: Profile) => {
  const n = p.rows
  return {
    trees: n < 5000 ? 200 : 400,
    depth: n < 2000 ? 4 : 6,
    leaf: Math.max(2, Math.min(20, Math.round(n / 1000)))
  }
}

export const CATALOG: CatalogEntry[] = [
  {
    id: 'ols',
    tool: 'fit_regression',
    category: 'linear',
    title: L('线性回归（OLS）', 'Linear regression (OLS)'),
    description: L('量化每个自变量对目标的影响，含 VIF、异方差与残差诊断', 'Quantify effects with VIF, heteroskedasticity and residual diagnostics'),
    fixed: { model_type: 'ols' },
    fields: [targetField('numeric'), featuresField(), { key: 'diagnostics', label: L('生成诊断图', 'Diagnostic charts'), kind: 'boolean' }],
    defaults: (p) => ({ ...featureDefaults(p), diagnostics: true }),
    recommendation: (p) =>
      L(`将用 ${p.rows.toLocaleString()} 行样本估计系数，并输出残差四联图。`, `Estimate coefficients on ${p.rows.toLocaleString()} rows and render 4 diagnostic panels.`)
  },
  {
    id: 'ridge',
    tool: 'fit_regression',
    category: 'linear',
    title: L('岭回归（Ridge）', 'Ridge regression'),
    description: L('带 L2 正则的线性回归，适合特征共线或特征多于样本的情况', 'L2-regularized regression for collinear or wide feature sets'),
    fixed: { model_type: 'ridge' },
    fields: [targetField('numeric'), featuresField(), { key: 'alpha', label: L('正则强度 α', 'Regularization α'), kind: 'number', min: 0.0001, max: 100, step: 0.1 }],
    defaults: (p) => ({ ...featureDefaults(p), alpha: 1 }),
    recommendation: () => L('α 越大，系数收缩越强；先用 1.0 作为基线。', 'Larger α shrinks coefficients more; start with 1.0.')
  },
  {
    id: 'lasso',
    tool: 'fit_regression',
    category: 'linear',
    title: L('Lasso 回归', 'Lasso regression'),
    description: L('L1 正则可把部分系数压到 0，适合做特征筛选', 'L1 regularization zeroes out weak features, useful for selection'),
    fixed: { model_type: 'lasso' },
    fields: [targetField('numeric'), featuresField(), { key: 'alpha', label: L('正则强度 α', 'Regularization α'), kind: 'number', min: 0.0001, max: 10, step: 0.05 }],
    defaults: (p) => ({ ...featureDefaults(p), alpha: 0.1 }),
    recommendation: () => L('系数为 0 的特征会被自动剔除；α 越大保留的特征越少。', 'Features with zero coefficients are dropped; larger α keeps fewer features.')
  },
  {
    id: 'logit',
    tool: 'fit_regression',
    category: 'linear',
    title: L('逻辑回归', 'Logistic regression'),
    description: L('二分类目标的影响因素分析，输出优势比 OR 与显著性', 'Binary outcome model with odds ratios and significance'),
    fixed: { model_type: 'logit' },
    fields: [targetField('any'), featuresField()],
    defaults: (p) => ({ target: p.target_candidates.find((t) => p.columns.find((c) => c.name === t)?.unique === 2) || firstTarget(p), features: topFeatures(p) }),
    recommendation: () => L('目标必须是二分类；输出可直接解释为「每增加 1 单位，发生比变为原来的多少倍」。', 'The target must be binary; coefficients become odds ratios.')
  },
  {
    id: 'tree',
    tool: 'train_tree',
    category: 'nonlinear',
    title: L('决策树', 'Decision tree'),
    description: L('自动寻找非线性与交互，输出可读规则和树结构图', 'Find non-linearity and interactions with readable rules and a tree diagram'),
    fields: [
      targetField('any'),
      featuresField(),
      { key: 'max_depth', label: L('最大深度', 'Max depth'), kind: 'number', min: 1, max: 10, step: 1 },
      { key: 'min_samples_leaf', label: L('叶节点最少样本', 'Min samples per leaf'), kind: 'number', min: 1, max: 100, step: 1 }
    ],
    defaults: (p) => ({ ...featureDefaults(p), max_depth: mgmt(p).depth, min_samples_leaf: mgmt(p).leaf, task: 'auto' }),
    recommendation: treeRecommendation
  },
  {
    id: 'forest',
    tool: 'train_forest',
    category: 'nonlinear',
    title: L('随机森林', 'Random forest'),
    description: L('多棵树投票/平均，通常比单棵树更稳；输出 OOB 与特征重要性', 'Many trees bagged together; OOB score and feature importance'),
    fields: [
      targetField('any'),
      featuresField(),
      { key: 'n_estimators', label: L('树的数量', 'Number of trees'), kind: 'number', min: 10, max: 1000, step: 10 },
      { key: 'max_depth', label: L('最大深度', 'Max depth'), kind: 'number', min: 1, max: 30, step: 1 },
      { key: 'min_samples_leaf', label: L('叶节点最少样本', 'Min samples per leaf'), kind: 'number', min: 1, max: 100, step: 1 }
    ],
    defaults: (p) => {
      const m = mgmt(p)
      return { ...featureDefaults(p), n_estimators: m.trees, max_depth: m.depth, min_samples_leaf: m.leaf, task: 'auto' }
    },
    recommendation: (p, v) => {
      const m = mgmt(p)
      return L(
        `数据量 ${p.rows.toLocaleString()} 行，建议 ${m.trees} 棵树、最大深度 ${m.depth}、叶节点最少 ${m.leaf} 个样本。树越多越稳但更慢。`,
        `${p.rows.toLocaleString()} rows: ${m.trees} trees, depth ${m.depth}, at least ${m.leaf} samples per leaf. More trees are steadier but slower.`
      )
    }
  },
  {
    id: 'mlp',
    tool: 'train_mlp',
    category: 'nonlinear',
    title: L('神经网络（MLP）', 'Neural network (MLP)'),
    description: L('两层隐藏层拟合复杂非线性，输出训练损失与测试指标', 'Two hidden layers for complex non-linearity, with loss curve and test metrics'),
    fields: [
      targetField('any'),
      featuresField(),
      { key: 'alpha', label: L('L2 正则 α', 'L2 α'), kind: 'number', min: 0.00001, max: 1, step: 0.0001 },
      { key: 'max_iter', label: L('最大迭代', 'Max iterations'), kind: 'number', min: 50, max: 2000, step: 50 }
    ],
    defaults: (p) => ({ ...featureDefaults(p), alpha: 0.001, max_iter: 400, task: 'auto' }),
    recommendation: () => L('先跑随机森林作为基线；MLP 需要更多样本，解释性较弱。', 'Use a random forest as baseline first; MLP needs more data and is harder to explain.')
  },
  {
    id: 'arima',
    tool: 'train_timeseries',
    category: 'timeseries',
    title: L('ARIMA / SARIMA', 'ARIMA / SARIMA'),
    description: L('自动定阶、平稳性检验、预测区间与回测误差', 'Auto order selection, stationarity test, forecast interval and backtest'),
    fixed: { model: 'arima' },
    fields: [
      { key: 'time_column', label: L('时间列', 'Time column'), kind: 'column', accept: 'datetime' },
      { key: 'value_column', label: L('数值列', 'Value column'), kind: 'column', accept: 'numeric' },
      { key: 'horizon', label: L('预测步数', 'Forecast horizon'), kind: 'number', min: 1, max: 60, step: 1 },
      { key: 'seasonal_period', label: L('季节周期（可空）', 'Seasonal period (optional)'), kind: 'number', min: 2, max: 365, step: 1, optional: true },
      { key: 'aggregate', label: L('聚合方式', 'Aggregation'), kind: 'select', options: [{ value: 'mean', label: L('均值', 'Mean') }, { value: 'sum', label: L('求和', 'Sum') }] }
    ],
    defaults: (p) => ({ time_column: firstTime(p), value_column: firstNumeric(p), horizon: 12, aggregate: 'mean' }),
    recommendation: (p) => L(`使用 ${p.rows.toLocaleString()} 行数据；建议先看分解图，再决定季节周期。`, `Using ${p.rows.toLocaleString()} rows; check the decomposition before setting the seasonal period.`)
  },
  {
    id: 'ets',
    tool: 'train_timeseries',
    category: 'timeseries',
    title: L('ETS / Holt-Winters', 'ETS / Holt-Winters'),
    description: L('指数平滑，适合趋势与季节性明显的序列', 'Exponential smoothing for series with trend and seasonality'),
    fixed: { model: 'ets' },
    fields: [
      { key: 'time_column', label: L('时间列', 'Time column'), kind: 'column', accept: 'datetime' },
      { key: 'value_column', label: L('数值列', 'Value column'), kind: 'column', accept: 'numeric' },
      { key: 'horizon', label: L('预测步数', 'Forecast horizon'), kind: 'number', min: 1, max: 60, step: 1 },
      { key: 'seasonal_period', label: L('季节周期（可空）', 'Seasonal period (optional)'), kind: 'number', min: 2, max: 365, step: 1, optional: true }
    ],
    defaults: (p) => ({ time_column: firstTime(p), value_column: firstNumeric(p), horizon: 12 }),
    recommendation: () => L('月度数据常用周期 12，周度用 7；没有季节性就留空。', 'Use 12 for monthly, 7 for weekly; leave blank if there is no seasonality.')
  },
  {
    id: 'kmeans',
    tool: 'cluster',
    category: 'unsupervised',
    title: L('KMeans 聚类', 'KMeans clustering'),
    description: L('按数值特征分群，输出轮廓系数与每群画像', 'Segment by numeric features with silhouette and cluster profiles'),
    fields: [
      featuresField(),
      { key: 'k', label: L('簇数 k', 'Number of clusters k'), kind: 'number', min: 2, max: 12, step: 1 }
    ],
    defaults: (p) => ({ features: topFeatures(p, 4), k: 3 }),
    recommendation: (p) => L(`数据量 ${p.rows.toLocaleString()} 行；建议先试 k=3，再用「聚类诊断」比较 k=2..8。`, `${p.rows.toLocaleString()} rows; try k=3, then compare k=2..8 with cluster diagnostics.`)
  },
  {
    id: 'pca',
    tool: 'pca_analysis',
    category: 'unsupervised',
    title: L('主成分分析（PCA）', 'PCA'),
    description: L('降维看整体结构，输出碎石图、双标图与载荷', 'Dimensionality reduction with scree plot, biplot and loadings'),
    fields: [
      featuresField(),
      { key: 'color_by', label: L('按类别着色（可空）', 'Color by (optional)'), kind: 'column', accept: 'categorical', optional: true },
      { key: 'n_components', label: L('保留主成分', 'Components'), kind: 'number', min: 2, max: 10, step: 1 }
    ],
    defaults: (p) => ({ features: topFeatures(p, 5), n_components: 5 }),
    recommendation: () => L('先看前两个主成分解释了多少方差；低于 40% 时谨慎解读双标图。', 'Check the variance explained by PC1/PC2; be careful below 40%.')
  },

  {
    id: 'histogram',
    tool: 'plot_histogram',
    category: 'chart',
    title: L('直方图', 'Histogram'),
    description: L('看单变量分布形状、偏态与多峰', 'Distribution shape, skew and multiple modes'),
    fields: [
      { key: 'column', label: L('数值列', 'Numeric column'), kind: 'column', accept: 'numeric' },
      { key: 'group_by', label: L('分组（可空）', 'Group by (optional)'), kind: 'column', accept: 'categorical', optional: true },
      { key: 'bins', label: L('分箱数', 'Bins'), kind: 'number', min: 5, max: 120, step: 1 },
      { key: 'kde', label: L('叠加密度曲线', 'Overlay KDE'), kind: 'boolean' }
    ],
    defaults: (p) => ({ column: firstNumeric(p), bins: Math.min(50, Math.max(15, Math.round(Math.sqrt(p.rows)))), kde: true })
  },
  {
    id: 'scatter',
    tool: 'plot_scatter',
    category: 'chart',
    title: L('散点图', 'Scatter plot'),
    description: L('两个数值变量的关系、离群点与拟合方向', 'Relationship, outliers and trend between two numeric variables'),
    fields: [
      { key: 'x', label: L('X 轴', 'X axis'), kind: 'column', accept: 'numeric' },
      { key: 'y', label: L('Y 轴', 'Y axis'), kind: 'column', accept: 'numeric' },
      { key: 'color_by', label: L('按类别着色（可空）', 'Color by (optional)'), kind: 'column', accept: 'categorical', optional: true },
      { key: 'trendline', label: L('显示拟合线', 'Show trend line'), kind: 'boolean' }
    ],
    defaults: (p) => ({ x: numeric(p)[0]?.name || '', y: numeric(p)[1]?.name || firstNumeric(p), trendline: true })
  },
  {
    id: 'box',
    tool: 'plot_box',
    category: 'chart',
    title: L('箱线图', 'Box plot'),
    description: L('按组看中位数、四分位距与异常值', 'Median, IQR and outliers by group'),
    fields: [
      { key: 'value_column', label: L('数值列', 'Value column'), kind: 'column', accept: 'numeric' },
      { key: 'group_column', label: L('分组列', 'Group column'), kind: 'column', accept: 'categorical' }
    ],
    defaults: (p) => ({ value_column: firstNumeric(p), group_column: firstCat(p) })
  },
  {
    id: 'violin',
    tool: 'plot_violin',
    category: 'chart',
    title: L('小提琴图', 'Violin plot'),
    description: L('比箱线图更完整地展示分组分布', 'Full group distributions, richer than a box plot'),
    fields: [
      { key: 'value_column', label: L('数值列', 'Value column'), kind: 'column', accept: 'numeric' },
      { key: 'group_column', label: L('分组列', 'Group column'), kind: 'column', accept: 'categorical' }
    ],
    defaults: (p) => ({ value_column: firstNumeric(p), group_column: firstCat(p) })
  },
  {
    id: 'qq',
    tool: 'plot_qq',
    category: 'chart',
    title: L('Q-Q 图', 'Q-Q plot'),
    description: L('检查是否接近正态，判断该用参数还是非参数检验', 'Check normality and choose parametric vs non-parametric tests'),
    fields: [
      { key: 'column', label: L('数值列', 'Numeric column'), kind: 'column', accept: 'numeric' },
      { key: 'group_by', label: L('分组（可空）', 'Group by (optional)'), kind: 'column', accept: 'categorical', optional: true }
    ],
    defaults: (p) => ({ column: firstNumeric(p) })
  },
  {
    id: 'pp',
    tool: 'plot_pp',
    category: 'chart',
    title: L('P-P 图', 'P-P plot'),
    description: L('经验累积概率 vs 理论累积概率', 'Empirical vs theoretical cumulative probability'),
    fields: [
      { key: 'column', label: L('数值列', 'Numeric column'), kind: 'column', accept: 'numeric' },
      { key: 'group_by', label: L('分组（可空）', 'Group by (optional)'), kind: 'column', accept: 'categorical', optional: true }
    ],
    defaults: (p) => ({ column: firstNumeric(p) })
  },
  {
    id: 'mean_ci',
    tool: 'plot_mean_ci',
    category: 'chart',
    title: L('均值与置信区间', 'Mean with CI'),
    description: L('分组均值 + 95% 置信区间，适合汇报组间差异', 'Group means with 95% CI, ideal for reporting differences'),
    fields: [
      { key: 'value_column', label: L('数值列', 'Value column'), kind: 'column', accept: 'numeric' },
      { key: 'group_column', label: L('分组列', 'Group column'), kind: 'column', accept: 'categorical' },
      { key: 'kind', label: L('图形样式', 'Style'), kind: 'select', options: [{ value: 'bar', label: L('柱状', 'Bar') }, { value: 'point', label: L('点图', 'Point') }] },
      { key: 'confidence', label: L('置信水平', 'Confidence'), kind: 'number', min: 0.5, max: 0.999, step: 0.01 }
    ],
    defaults: (p) => ({ value_column: firstNumeric(p), group_column: firstCat(p), kind: 'bar', confidence: 0.95 })
  },
  {
    id: 'grouped_means',
    tool: 'plot_grouped_means',
    category: 'chart',
    title: L('分组均值对比', 'Grouped means'),
    description: L('两个分类维度的组合均值，直观定位交互作用', 'Cell means across two categorical dimensions'),
    fields: [
      { key: 'value_column', label: L('数值列', 'Value column'), kind: 'column', accept: 'numeric' },
      { key: 'x_column', label: L('横轴分组', 'X category'), kind: 'column', accept: 'categorical' },
      { key: 'group_column', label: L('颜色分组', 'Color category'), kind: 'column', accept: 'categorical' }
    ],
    defaults: (p) => ({ value_column: firstNumeric(p), x_column: categorical(p)[0]?.name || '', group_column: categorical(p)[1]?.name || '' })
  },
  {
    id: 'correlation',
    tool: 'correlation_matrix',
    category: 'chart',
    title: L('相关性矩阵', 'Correlation matrix'),
    description: L('多变量两两相关，快速发现共线与候选关系', 'Pairwise correlations to spot collinearity and candidate relationships'),
    fields: [
      { key: 'columns', label: L('数值列（可空）', 'Numeric columns (optional)'), kind: 'columns', accept: 'numeric', optional: true },
      { key: 'method', label: L('相关系数', 'Method'), kind: 'select', options: [{ value: 'pearson', label: L('Pearson', 'Pearson') }, { value: 'spearman', label: L('Spearman', 'Spearman') }] }
    ],
    defaults: (p) => ({ columns: numeric(p).slice(0, 8).map((c) => c.name), method: 'pearson' })
  },
  {
    id: 'residual',
    tool: 'plot_residual',
    category: 'chart',
    title: L('残差诊断', 'Residual diagnostics'),
    description: L('四联图检查线性、正态、同方差与异常点', 'Four panels: linearity, normality, equal variance and outliers'),
    fields: [targetField('numeric'), featuresField()],
    defaults: (p) => featureDefaults(p)
  },
  {
    id: 'line',
    tool: 'plot_line',
    category: 'chart',
    title: L('趋势线', 'Trend line'),
    description: L('随时间或有序轴的变化，可按类别拆分', 'Change over time or an ordered axis, optionally split by group'),
    fields: [
      { key: 'x', label: L('X 轴（时间/序号）', 'X axis (time/index)'), kind: 'column', accept: 'any' },
      { key: 'y', label: L('Y 轴', 'Y axis'), kind: 'column', accept: 'numeric' },
      { key: 'group_by', label: L('分组（可空）', 'Group by (optional)'), kind: 'column', accept: 'categorical', optional: true }
    ],
    defaults: (p) => ({ x: firstTime(p) || allColumns(p)[0]?.name || '', y: firstNumeric(p) })
  },
  {
    id: 'acf',
    tool: 'plot_acf_pacf',
    category: 'chart',
    title: L('ACF / PACF', 'ACF / PACF'),
    description: L('判断时间序列的自相关结构与 ARIMA 阶数', 'Autocorrelation structure and ARIMA order hints'),
    fields: [
      { key: 'column', label: L('数值列', 'Numeric column'), kind: 'column', accept: 'numeric' },
      { key: 'lags', label: L('滞后阶数', 'Lags'), kind: 'number', min: 5, max: 120, step: 1 }
    ],
    defaults: (p) => ({ column: firstNumeric(p), lags: 40 })
  },
  {
    id: 'decomposition',
    tool: 'plot_decomposition',
    category: 'chart',
    title: L('时间序列分解', 'Time series decomposition'),
    description: L('拆成趋势、季节和残差，判断是否需要季节项', 'Split into trend, seasonality and residual'),
    fields: [
      { key: 'time_column', label: L('时间列', 'Time column'), kind: 'column', accept: 'datetime' },
      { key: 'value_column', label: L('数值列', 'Value column'), kind: 'column', accept: 'numeric' },
      { key: 'period', label: L('周期（可空）', 'Period (optional)'), kind: 'number', min: 2, max: 365, step: 1, optional: true },
      { key: 'model', label: L('分解方式', 'Model'), kind: 'select', options: [{ value: 'additive', label: L('加法', 'Additive') }, { value: 'multiplicative', label: L('乘法', 'Multiplicative') }] }
    ],
    defaults: (p) => ({ time_column: firstTime(p), value_column: firstNumeric(p), model: 'additive' })
  },
  {
    id: 'roc',
    tool: 'plot_roc',
    category: 'chart',
    title: L('ROC 曲线', 'ROC curve'),
    description: L('二分类模型的 AUC 与取舍曲线', 'AUC and trade-off curve for a binary classifier'),
    fields: [targetField('any'), featuresField(), { key: 'model', label: L('模型', 'Model'), kind: 'select', options: [{ value: 'tree', label: L('决策树', 'Tree') }, { value: 'logit', label: L('逻辑回归', 'Logit') }] }, { key: 'max_depth', label: L('树深度', 'Tree depth'), kind: 'number', min: 1, max: 10, step: 1 }],
    defaults: (p) => ({ ...featureDefaults(p), model: 'tree', max_depth: 4 })
  },
  {
    id: 'pr',
    tool: 'plot_pr',
    category: 'chart',
    title: L('PR 曲线', 'Precision-recall curve'),
    description: L('类别不平衡时比 ROC 更敏感', 'More informative than ROC under class imbalance'),
    fields: [targetField('any'), featuresField(), { key: 'model', label: L('模型', 'Model'), kind: 'select', options: [{ value: 'tree', label: L('决策树', 'Tree') }, { value: 'logit', label: L('逻辑回归', 'Logit') }] }, { key: 'max_depth', label: L('树深度', 'Tree depth'), kind: 'number', min: 1, max: 10, step: 1 }],
    defaults: (p) => ({ ...featureDefaults(p), model: 'tree', max_depth: 4 })
  },
  {
    id: 'calibration',
    tool: 'plot_calibration',
    category: 'chart',
    title: L('校准曲线', 'Calibration curve'),
    description: L('预测概率是否可信，附 Brier 分数', 'Are predicted probabilities trustworthy? Includes Brier score'),
    fields: [targetField('any'), featuresField(), { key: 'model', label: L('模型', 'Model'), kind: 'select', options: [{ value: 'tree', label: L('决策树', 'Tree') }, { value: 'logit', label: L('逻辑回归', 'Logit') }] }],
    defaults: (p) => ({ ...featureDefaults(p), model: 'logit' })
  },
  {
    id: 'gain',
    tool: 'plot_gain_lift',
    category: 'chart',
    title: L('增益 / 提升曲线', 'Gain / lift'),
    description: L('精准营销常用：前 10%/20% 能覆盖多少正例', 'How many positives the top 10%/20% captures'),
    fields: [targetField('any'), featuresField(), { key: 'model', label: L('模型', 'Model'), kind: 'select', options: [{ value: 'tree', label: L('决策树', 'Tree') }, { value: 'logit', label: L('逻辑回归', 'Logit') }] }],
    defaults: (p) => ({ ...featureDefaults(p), model: 'tree' })
  },
  {
    id: 'pdp',
    tool: 'plot_pdp',
    category: 'chart',
    title: L('部分依赖（PDP/ICE）', 'Partial dependence (PDP/ICE)'),
    description: L('看单个特征如何影响预测，并识别异质效应', 'How one feature affects predictions, with ICE heterogeneity'),
    fields: [targetField('any'), featuresField(), { key: 'feature', label: L('分析特征', 'Feature to inspect'), kind: 'column', accept: 'numeric' }],
    defaults: (p) => ({ ...featureDefaults(p), feature: topFeatures(p, 1)[0] || firstNumeric(p) })
  },
  {
    id: 'permutation',
    tool: 'plot_permutation_importance',
    category: 'chart',
    title: L('排列重要性', 'Permutation importance'),
    description: L('打乱特征后模型性能下降多少，比不纯度重要性更可信', 'Performance drop when a feature is shuffled; more trustworthy than impurity importance'),
    fields: [targetField('any'), featuresField(), { key: 'n_repeats', label: L('重复次数', 'Repeats'), kind: 'number', min: 3, max: 30, step: 1 }],
    defaults: (p) => ({ ...featureDefaults(p), n_repeats: 8 })
  },
  {
    id: 'cluster_diag',
    tool: 'plot_cluster_diagnostics',
    category: 'chart',
    title: L('聚类诊断', 'Cluster diagnostics'),
    description: L('肘部法则 + 轮廓系数，帮助选择 k', 'Elbow and silhouette to choose k'),
    fields: [featuresField(), { key: 'k_max', label: L('最大 k', 'Max k'), kind: 'number', min: 2, max: 12, step: 1 }],
    defaults: (p) => ({ features: topFeatures(p, 4), k_max: 8 })
  },
  {
    id: 'influence',
    tool: 'plot_influence',
    category: 'chart',
    title: L('影响点诊断', 'Influence plot'),
    description: L('杠杆值与 Cook 距离，找出扭曲回归的点', 'Leverage vs Cook’s distance to find distorting observations'),
    fields: [targetField('numeric'), featuresField()],
    defaults: (p) => featureDefaults(p)
  },
  {
    id: 'mosaic',
    tool: 'plot_mosaic',
    category: 'chart',
    title: L('马赛克图', 'Mosaic plot'),
    description: L('两个分类变量的列联结构', 'Contingency structure of two categorical variables'),
    fields: [
      { key: 'a', label: L('分类变量 A', 'Categorical A'), kind: 'column', accept: 'categorical' },
      { key: 'b', label: L('分类变量 B', 'Categorical B'), kind: 'column', accept: 'categorical' }
    ],
    defaults: (p) => ({ a: categorical(p)[0]?.name || '', b: categorical(p)[1]?.name || '' })
  },
  {
    id: 'sankey',
    tool: 'plot_sankey',
    category: 'chart',
    title: L('桑基图', 'Sankey diagram'),
    description: L('两个分类维度之间的数值流向', 'Numeric flow between two categorical dimensions'),
    fields: [
      { key: 'source', label: L('来源维度', 'Source'), kind: 'column', accept: 'categorical' },
      { key: 'target', label: L('目标维度', 'Target'), kind: 'column', accept: 'categorical' },
      { key: 'value_column', label: L('数值列（可空）', 'Value (optional)'), kind: 'column', accept: 'numeric', optional: true },
      { key: 'agg', label: L('聚合', 'Aggregation'), kind: 'select', options: [{ value: 'sum', label: L('求和', 'Sum') }, { value: 'mean', label: L('均值', 'Mean') }] }
    ],
    defaults: (p) => ({ source: categorical(p)[0]?.name || '', target: categorical(p)[1]?.name || '', value_column: firstNumeric(p), agg: 'sum' })
  },
  {
    id: 'calendar',
    tool: 'plot_calendar',
    category: 'chart',
    title: L('日历热力图', 'Calendar heatmap'),
    description: L('按天看指标节律、周末与节假日效应', 'Daily rhythm, weekday and holiday effects'),
    fields: [
      { key: 'time_column', label: L('时间列', 'Time column'), kind: 'column', accept: 'datetime' },
      { key: 'value_column', label: L('数值列', 'Value column'), kind: 'column', accept: 'numeric' },
      { key: 'agg', label: L('聚合', 'Aggregation'), kind: 'select', options: [{ value: 'sum', label: L('求和', 'Sum') }, { value: 'mean', label: L('均值', 'Mean') }, { value: 'count', label: L('计数', 'Count') }] }
    ],
    defaults: (p) => ({ time_column: firstTime(p), value_column: firstNumeric(p), agg: 'sum' })
  },
  {
    id: 'seasonal',
    tool: 'plot_seasonal_subseries',
    category: 'chart',
    title: L('季节子序列', 'Seasonal subseries'),
    description: L('每个月的多年走势，判断季节模式是否稳定', 'Month-by-month history to see whether seasonality is stable'),
    fields: [
      { key: 'time_column', label: L('时间列', 'Time column'), kind: 'column', accept: 'datetime' },
      { key: 'value_column', label: L('数值列', 'Value column'), kind: 'column', accept: 'numeric' },
      { key: 'agg', label: L('聚合', 'Aggregation'), kind: 'select', options: [{ value: 'mean', label: L('均值', 'Mean') }, { value: 'sum', label: L('求和', 'Sum') }] }
    ],
    defaults: (p) => ({ time_column: firstTime(p), value_column: firstNumeric(p), agg: 'mean' })
  },
  {
    id: 'lag',
    tool: 'plot_lag',
    category: 'chart',
    title: L('滞后散点图', 'Lag plot'),
    description: L('x(t) 与 x(t-lag) 的关系，快速判断序列相关', 'x(t) vs x(t-lag) to check serial dependence'),
    fields: [
      { key: 'column', label: L('数值列', 'Numeric column'), kind: 'column', accept: 'numeric' },
      { key: 'lag', label: L('滞后期', 'Lag'), kind: 'number', min: 1, max: 60, step: 1 }
    ],
    defaults: (p) => ({ column: firstNumeric(p), lag: 1 })
  },
  {
    id: 'ecdf',
    tool: 'plot_ecdf',
    category: 'chart',
    title: L('ECDF', 'ECDF'),
    description: L('经验累积分布，比较分位数与整体分布', 'Empirical CDF for quantiles and distribution comparison'),
    fields: [
      { key: 'column', label: L('数值列', 'Numeric column'), kind: 'column', accept: 'numeric' },
      { key: 'group_by', label: L('分组（可空）', 'Group by (optional)'), kind: 'column', accept: 'categorical', optional: true }
    ],
    defaults: (p) => ({ column: firstNumeric(p) })
  },
  {
    id: 'raincloud',
    tool: 'plot_raincloud',
    category: 'chart',
    title: L('雨云图', 'Raincloud plot'),
    description: L('半小提琴 + 箱线 + 原始点，信息量最大', 'Half violin + box + raw points'),
    fields: [
      { key: 'value_column', label: L('数值列', 'Value column'), kind: 'column', accept: 'numeric' },
      { key: 'group_column', label: L('分组列', 'Group column'), kind: 'column', accept: 'categorical' }
    ],
    defaults: (p) => ({ value_column: firstNumeric(p), group_column: firstCat(p) })
  },
  {
    id: 'ridgeline',
    tool: 'plot_ridgeline',
    category: 'chart',
    title: L('山脊图', 'Ridgeline plot'),
    description: L('多组分布叠放，适合比较很多类别', 'Stacked densities for comparing many groups'),
    fields: [
      { key: 'value_column', label: L('数值列', 'Value column'), kind: 'column', accept: 'numeric' },
      { key: 'group_column', label: L('分组列', 'Group column'), kind: 'column', accept: 'categorical' }
    ],
    defaults: (p) => ({ value_column: firstNumeric(p), group_column: firstCat(p) })
  },
  {
    id: 'quality',
    tool: 'quality_report',
    category: 'data',
    menuOnly: true,
    title: L('数据质量报告', 'Data quality report'),
    description: L('检查缺失、重复、常量列、异常值与高基数字段', 'Missingness, duplicates, constants, outliers and high cardinality'),
    fields: [],
    defaults: () => ({}),
    recommendation: (p) =>
      L(
        `将扫描 ${p.rows.toLocaleString()} 行 × ${p.cols} 列，输出问题清单与质量分。`,
        `Scans ${p.rows.toLocaleString()} rows × ${p.cols} columns and returns issues plus a quality score.`
      )
  },
  {
    id: 'preview',
    tool: 'preview_rows',
    category: 'data',
    menuOnly: true,
    title: L('数据预览', 'Preview rows'),
    description: L('查看前几行原始数据，只在本地展示，不发给模型', 'Inspect the first rows locally; nothing is sent to the model'),
    fields: [{ key: 'limit', label: L('行数', 'Rows'), kind: 'number', min: 5, max: 100, step: 5 }],
    defaults: () => ({ limit: 20 })
  },
  {
    id: 'missing',
    tool: 'plot_missing',
    category: 'data',
    menuOnly: true,
    title: L('缺失值分布', 'Missing values'),
    description: L('逐列缺失率条形图，快速定位需要清洗的字段', 'Per-column missing-rate chart to spot fields that need cleaning'),
    fields: [{ key: 'top_n', label: L('显示列数', 'Columns shown'), kind: 'number', min: 5, max: 60, step: 5 }],
    defaults: () => ({ top_n: 20 })
  },
  {
    id: 'clean',
    tool: 'clean_data',
    category: 'data',
    menuOnly: true,
    title: L('清洗数据（生成副本）', 'Clean data (copy)'),
    description: L('处理缺失与重复，结果写成源目录下副本并自动切换', 'Fix missing/duplicates, write a copy beside the source and switch to it'),
    fields: [
      {
        key: 'missing',
        label: L('缺失值处理', 'Missing values'),
        kind: 'select',
        options: [
          { value: 'auto', label: L('自动（中位数/众数）', 'Auto (median/mode)') },
          { value: 'none', label: L('不处理', 'Leave as is') },
          { value: 'median', label: L('数值用中位数', 'Median for numeric') },
          { value: 'mean', label: L('数值用均值', 'Mean for numeric') },
          { value: 'mode', label: L('用众数', 'Mode') },
          { value: 'drop_rows', label: L('删除含缺失的行', 'Drop rows with missing') }
        ]
      },
      { key: 'duplicates', label: L('删除完全重复行', 'Drop duplicate rows'), kind: 'boolean' },
      { key: 'drop_constant', label: L('删除常量列', 'Drop constant columns'), kind: 'boolean' },
      {
        key: 'outlier',
        label: L('异常值处理', 'Outliers'),
        kind: 'select',
        options: [
          { value: 'none', label: L('保留', 'Keep') },
          { value: 'clip', label: L('截断到 ±3σ', 'Clip to ±3σ') },
          { value: 'remove', label: L('删除异常行（推荐）', 'Remove outlier rows (recommended)') }
        ]
      },
      {
        key: 'columns',
        label: L('只清洗这些列（可空）', 'Only these columns (optional)'),
        kind: 'columns',
        accept: 'any',
        optional: true,
        hint: L('留空表示清洗全部列', 'Empty cleans every column')
      }
    ],
    defaults: () => ({
      missing: 'auto',
      duplicates: true,
      drop_constant: true,
      outlier: 'remove',
      columns: []
    }),
    recommendation: (p) =>
      L(
        `当前 ${p.rows.toLocaleString()} 行。会自动填补缺失、删除重复与高缺失列、删除异常行，另存为源文件旁的「原文件名（副本）」，原始数据不改动。`,
        `${p.rows.toLocaleString()} rows. Imputes missing values, removes duplicates, high-missing columns and outlier rows, then saves beside the source as “original (copy)”.`
      )
  },
  {
    id: 'drop_columns',
    tool: 'drop_columns',
    category: 'data',
    menuOnly: true,
    title: L('删除指定列/特征（生成副本）', 'Drop selected columns (copy)'),
    description: L(
      '只移除你勾选的字段，生成新副本并继续当前对话；原数据集保持不变',
      'Remove only the selected fields into a new copy; keep this conversation and the original dataset'
    ),
    fields: [
      {
        key: 'columns',
        label: L('要删除的列/特征', 'Columns/features to remove'),
        kind: 'columns',
        accept: 'any',
        allowPii: true,
        hint: L('仅删除勾选项，至少保留一列', 'Only checked columns are removed; keep at least one column')
      }
    ],
    defaults: () => ({ columns: [] }),
    recommendation: (p) =>
      L(
        `数据集当前有 ${p.cols} 列；会准确删除勾选的列、保留所有行，并生成一个新的数据副本。`,
        `The dataset has ${p.cols} columns. Only the checked columns will be dropped; rows are preserved in a new copy.`
      )
  },
  {
    id: 'aggregate',
    tool: 'aggregate',
    category: 'data',
    menuOnly: true,
    title: L('分组汇总', 'Group aggregation'),
    description: L('按一个或多个分类列聚合数值列，生成汇总表', 'Aggregate numeric columns by one or more categorical columns'),
    fields: [
      { key: 'group_by', label: L('分组列', 'Group by'), kind: 'columns', accept: 'categorical' },
      {
        key: 'value_columns',
        label: L('数值列（可空）', 'Value columns (optional)'),
        kind: 'columns',
        accept: 'numeric',
        optional: true
      },
      {
        key: 'agg',
        label: L('聚合方式', 'Aggregation'),
        kind: 'select',
        options: [
          { value: 'mean', label: L('均值', 'Mean') },
          { value: 'sum', label: L('求和', 'Sum') },
          { value: 'median', label: L('中位数', 'Median') },
          { value: 'count', label: L('计数', 'Count') },
          { value: 'min', label: L('最小值', 'Min') },
          { value: 'max', label: L('最大值', 'Max') }
        ]
      }
    ],
    defaults: (p) => ({
      group_by: firstCat(p) ? [firstCat(p)] : [],
      value_columns: numeric(p).slice(0, 3).map((c) => c.name),
      agg: 'mean'
    })
  },
  {
    id: 'outliers',
    tool: 'outlier_scan',
    category: 'data',
    menuOnly: true,
    title: L('异常值扫描', 'Outlier scan'),
    description: L('按 IQR、Z 分数或 MAD 统计异常值数量', 'Count outliers with IQR, z-score or MAD rules'),
    fields: [
      { key: 'column', label: L('数值列', 'Numeric column'), kind: 'column', accept: 'numeric' },
      {
        key: 'method',
        label: L('判定方法', 'Method'),
        kind: 'select',
        options: [
          { value: 'iqr', label: L('IQR（四分位距）', 'IQR') },
          { value: 'zscore', label: L('Z 分数', 'Z-score') },
          { value: 'mad', label: L('MAD（稳健）', 'MAD (robust)') }
        ]
      }
    ],
    defaults: (p) => ({ column: firstNumeric(p), method: 'iqr' })
  },
  {
    id: 'column_profile',
    tool: 'describe_column',
    category: 'stats',
    menuOnly: true,
    title: L('单列画像', 'Column profile'),
    description: L('单列分布、正态性检验、常见取值与缺失', 'Distribution, normality test, top values and missingness for one column'),
    fields: [{ key: 'column', label: L('列', 'Column'), kind: 'column', accept: 'any' }],
    defaults: (p) => ({ column: firstNumeric(p) || allColumns(p)[0]?.name || '' })
  },
  {
    id: 'distribution',
    tool: 'distribution_fit',
    category: 'stats',
    menuOnly: true,
    title: L('分布拟合', 'Distribution fit'),
    description: L('正态性检验并比较正态、对数正态、Gamma、Weibull', 'Normality tests plus normal/lognormal/gamma/Weibull fits'),
    fields: [{ key: 'column', label: L('数值列', 'Numeric column'), kind: 'column', accept: 'numeric' }],
    defaults: (p) => ({ column: firstNumeric(p) })
  },
  {
    id: 'relationship',
    tool: 'test_relationship',
    category: 'stats',
    menuOnly: true,
    title: L('关系检验', 'Relationship test'),
    description: L('数值用相关检验，分类用卡方，自动选择方法', 'Correlation for numeric pairs, chi-square for categorical, auto-selected'),
    fields: [
      { key: 'x', label: L('变量 X', 'Variable X'), kind: 'column', accept: 'any' },
      { key: 'y', label: L('变量 Y', 'Variable Y'), kind: 'column', accept: 'any' },
      {
        key: 'method',
        label: L('方法', 'Method'),
        kind: 'select',
        options: [
          { value: 'auto', label: L('自动', 'Auto') },
          { value: 'pearson', label: L('Pearson', 'Pearson') },
          { value: 'spearman', label: L('Spearman', 'Spearman') },
          { value: 'kendall', label: L('Kendall', 'Kendall') },
          { value: 'chi2', label: L('卡方', 'Chi-square') }
        ]
      }
    ],
    defaults: (p) => ({
      x: numeric(p)[0]?.name || firstCat(p),
      y: numeric(p)[1]?.name || firstCat(p),
      method: 'auto'
    })
  },
  {
    id: 'groups',
    tool: 'compare_groups',
    category: 'stats',
    menuOnly: true,
    title: L('组间比较', 'Compare groups'),
    description: L('自动选择 t / Welch / 方差分析 / 非参数检验', 'Automatically picks t / Welch / ANOVA / non-parametric tests'),
    fields: [
      { key: 'value_column', label: L('数值列', 'Numeric column'), kind: 'column', accept: 'numeric' },
      { key: 'group_column', label: L('分组列', 'Group column'), kind: 'column', accept: 'categorical' },
      {
        key: 'method',
        label: L('检验方法', 'Method'),
        kind: 'select',
        options: [
          { value: 'auto', label: L('自动', 'Auto') },
          { value: 'ttest', label: L('t 检验', 't-test') },
          { value: 'welch', label: L('Welch t', 'Welch t') },
          { value: 'mannwhitney', label: L('Mann-Whitney', 'Mann-Whitney') },
          { value: 'anova', label: L('方差分析', 'ANOVA') },
          { value: 'kruskal', label: L('Kruskal-Wallis', 'Kruskal-Wallis') }
        ]
      },
      { key: 'alpha', label: L('显著性水平 α', 'α'), kind: 'number', min: 0.01, max: 0.2, step: 0.01 }
    ],
    defaults: (p) => ({
      value_column: firstNumeric(p),
      group_column: firstCat(p),
      method: 'auto',
      alpha: 0.05
    })
  },
  {
    id: 'anova2',
    tool: 'two_way_anova',
    category: 'stats',
    menuOnly: true,
    title: L('双因素方差分析', 'Two-way ANOVA'),
    description: L('两个分类因素的主效应与交互作用', 'Main effects and interaction of two categorical factors'),
    fields: [
      { key: 'value_column', label: L('数值列', 'Numeric column'), kind: 'column', accept: 'numeric' },
      { key: 'factor_a', label: L('因素 A', 'Factor A'), kind: 'column', accept: 'categorical' },
      { key: 'factor_b', label: L('因素 B', 'Factor B'), kind: 'column', accept: 'categorical' }
    ],
    defaults: (p) => ({
      value_column: firstNumeric(p),
      factor_a: categorical(p)[0]?.name || '',
      factor_b: categorical(p)[1]?.name || ''
    })
  },
  {
    id: 'abtest',
    tool: 'ab_test',
    category: 'stats',
    menuOnly: true,
    title: L('A/B 实验检验', 'A/B test'),
    description: L('比较两组的转化率，输出 z 检验、p 值与置信区间', 'Compare conversion rates with a z-test, p-value and confidence interval'),
    fields: [
      { key: 'group_column', label: L('分组列', 'Group column'), kind: 'column', accept: 'categorical' },
      { key: 'success_column', label: L('转化标记列', 'Success column'), kind: 'column', accept: 'any' },
      { key: 'alpha', label: L('显著性水平 α', 'α'), kind: 'number', min: 0.01, max: 0.2, step: 0.01 }
    ],
    defaults: (p) => ({
      group_column: firstCat(p),
      success_column: firstBinary(p),
      alpha: 0.05
    }),
    recommendation: () =>
      L(
        '转化列需为 0/1、是/否或恰好两类；分组列至少包含两组。',
        'The success column should be 0/1, yes/no or exactly two classes; the group column needs at least two groups.'
      )
  },
  {
    id: 'power',
    tool: 'power_analysis',
    category: 'stats',
    menuOnly: true,
    title: L('功效与样本量', 'Power & sample size'),
    description: L('给定效应量计算所需样本量，或反推当前样本的功效', 'Required sample size for an effect size, or achieved power'),
    fields: [
      {
        key: 'test',
        label: L('检验类型', 'Test'),
        kind: 'select',
        options: [
          { value: 'ttest', label: L('两独立样本 t', 'Two-sample t') },
          { value: 'anova', label: L('方差分析', 'ANOVA') },
          { value: 'proportion', label: L('比例检验', 'Proportion') }
        ]
      },
      { key: 'effect_size', label: L('效应量', 'Effect size'), kind: 'number', min: 0.01, max: 2, step: 0.05 },
      { key: 'alpha', label: L('显著性水平 α', 'α'), kind: 'number', min: 0.01, max: 0.2, step: 0.01 },
      { key: 'power', label: L('目标功效', 'Target power'), kind: 'number', min: 0.5, max: 0.99, step: 0.01 },
      { key: 'groups', label: L('组数（ANOVA）', 'Groups (ANOVA)'), kind: 'number', min: 2, max: 6, step: 1 }
    ],
    defaults: () => ({ test: 'ttest', effect_size: 0.5, alpha: 0.05, power: 0.8, groups: 2 }),
    recommendation: () =>
      L(
        '不知道效应量时，t 检验先用 0.5（中等）；比例检验需填 Cohen h（0.2 小、0.5 中）。',
        'Start with 0.5 (medium) for a t-test; for proportions, Cohen h of 0.2 is small and 0.5 is medium.'
      )
  },
  {
    id: 'vif',
    tool: 'vif_report',
    category: 'stats',
    menuOnly: true,
    title: L('共线性诊断（VIF）', 'Collinearity (VIF)'),
    description: L('方差膨胀因子，VIF > 10 提示严重共线', 'Variance inflation factors; VIF > 10 signals serious collinearity'),
    fields: [
      {
        key: 'features',
        label: L('自变量（可空）', 'Features (optional)'),
        kind: 'columns',
        accept: 'numeric',
        optional: true
      }
    ],
    defaults: (p) => ({ features: topFeatures(p, 5) })
  },
  {
    id: 'categorical',
    tool: 'plot_categorical',
    category: 'chart',
    title: L('分类频数图', 'Category frequencies'),
    description: L('最常见类别的计数与占比', 'Counts and shares of the most frequent categories'),
    fields: [
      { key: 'column', label: L('分类列', 'Categorical column'), kind: 'column', accept: 'categorical' },
      { key: 'top_n', label: L('显示类别数', 'Categories shown'), kind: 'number', min: 3, max: 30, step: 1 }
    ],
    defaults: (p) => ({ column: firstCat(p), top_n: 12 })
  },
  {
    id: 'hexbin',
    tool: 'plot_hexbin',
    category: 'chart',
    title: L('二维密度图（Hexbin）', 'Hexbin density'),
    description: L('大样本散点的密度结构，避免点重叠', 'Density structure for large scatters without overplotting'),
    fields: [
      { key: 'x', label: L('X 轴', 'X axis'), kind: 'column', accept: 'numeric' },
      { key: 'y', label: L('Y 轴', 'Y axis'), kind: 'column', accept: 'numeric' }
    ],
    defaults: (p) => ({ x: numeric(p)[0]?.name || '', y: numeric(p)[1]?.name || firstNumeric(p) })
  },
  {
    id: 'pairplot',
    tool: 'plot_pairplot',
    category: 'chart',
    title: L('散点矩阵', 'Pair plot'),
    description: L('最多 4 个数值列的两两散点与对角分布', 'Pairwise scatters for up to 4 numeric columns with distributions'),
    fields: [
      {
        key: 'columns',
        label: L('数值列（可空）', 'Numeric columns (optional)'),
        kind: 'columns',
        accept: 'numeric',
        optional: true
      },
      { key: 'color_by', label: L('按类别着色（可空）', 'Color by (optional)'), kind: 'column', accept: 'categorical', optional: true }
    ],
    defaults: (p) => ({ columns: numeric(p).slice(0, 4).map((c) => c.name) })
  },
  {
    id: 'learning',
    tool: 'plot_learning_curve',
    category: 'chart',
    title: L('学习曲线', 'Learning curve'),
    description: L('训练/验证得分随样本量变化，判断过拟合', 'Train/validation score vs sample size to diagnose overfitting'),
    fields: [
      targetField('any'),
      featuresField(),
      {
        key: 'model',
        label: L('模型', 'Model'),
        kind: 'select',
        options: [
          { value: 'tree', label: L('决策树', 'Tree') },
          { value: 'logit', label: L('逻辑回归', 'Logit') }
        ]
      },
      { key: 'max_depth', label: L('树深度', 'Tree depth'), kind: 'number', min: 1, max: 10, step: 1 }
    ],
    defaults: (p) => ({ ...featureDefaults(p), model: 'tree', max_depth: 4 }),
    recommendation: () =>
      L(
        '两条曲线收敛且分数接近时模型稳定；训练高、验证低说明过拟合。',
        'Converged curves with close scores are stable; high train and low validation means overfitting.'
      )
  },
  {
    id: 'optimize',
    tool: 'optimize_selection',
    category: 'data',
    menuOnly: true,
    title: L('预算内优选（0/1 规划）', 'Budgeted selection (0/1)'),
    description: L('在总预算内挑出价值最高的一组行，输出选中清单与成本—价值图', 'Pick rows that maximize total value while staying within a cost budget'),
    fields: [
      { key: 'value_column', label: L('价值 / 收益列', 'Value column'), kind: 'column', accept: 'numeric' },
      { key: 'cost_column', label: L('成本 / 预算列', 'Cost column'), kind: 'column', accept: 'numeric' },
      { key: 'budget', label: L('总预算', 'Total budget'), kind: 'number', min: 1, step: 100 },
      {
        key: 'max_items',
        label: L('最多选择行数（可空）', 'Max rows (optional)'),
        kind: 'number',
        min: 1,
        max: 100000,
        step: 1,
        optional: true
      },
      {
        key: 'label_column',
        label: L('标识列（可空）', 'Label column (optional)'),
        kind: 'column',
        accept: 'any',
        optional: true,
        hint: L('用于在结果中识别被选中的记录', 'Used to identify selected records')
      }
    ],
    defaults: (p) => {
      const valueColumn = firstNumeric(p)
      const costColumn = numeric(p).find((c) => c.name !== valueColumn)?.name || valueColumn
      const costInfo = p.columns.find((c) => c.name === costColumn)
      const estimatedTotal = Math.max(1, Math.round((costInfo?.mean ?? 1) * p.rows))
      const labelColumn = p.columns.find(
        (c) => !c.is_pii && (c.dtype === 'categorical' || c.dtype === 'text')
      )?.name
      return {
        value_column: valueColumn,
        cost_column: costColumn,
        budget: Math.max(1, Math.round(estimatedTotal * 0.3)),
        label_column: labelColumn
      }
    },
    recommendation: (p) =>
      L(
        `默认预算约为「${firstNumeric(p)}」总成本的 30%；求解器会保证选中行的成本合计不超过预算，并尽量放大总价值。`,
        `The default budget is about 30% of the estimated total cost; the solver keeps the selected cost within budget while maximizing value.`
      )
  }
]

export const CATEGORY_LABELS: Record<CatalogEntry['category'], I18n> = {
  linear: L('线性模型', 'Linear models'),
  nonlinear: L('非线性与树模型', 'Non-linear & trees'),
  timeseries: L('时间序列', 'Time series'),
  unsupervised: L('无监督', 'Unsupervised'),
  chart: L('图表', 'Charts'),
  data: L('数据处理', 'Data preparation'),
  stats: L('统计检验', 'Statistical tests')
}
