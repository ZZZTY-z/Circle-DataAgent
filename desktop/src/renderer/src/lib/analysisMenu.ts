import type { I18n } from './modelCatalog'

export interface AnalysisMenuCategory {
  id: string
  label: I18n
  icon:
    | 'boxes'
    | 'descriptive'
    | 'survey'
    | 'composite'
    | 'difference'
    | 'correlation'
    | 'forecast'
    | 'stats'
    | 'econometrics'
    | 'medical'
    | 'classify'
    | 'regress'
    | 'optimization'
    | 'visualization'
    | 'market'
    | 'signal'
  entries: string[]
}

export const ANALYSIS_MENU: AnalysisMenuCategory[] = [
  {
    id: 'data',
    label: { zh: '数据处理', en: 'Data preparation' },
    icon: 'boxes',
    entries: ['quality', 'preview', 'missing', 'clean', 'drop_columns', 'aggregate', 'outliers']
  },
  {
    id: 'descriptive',
    label: { zh: '描述性分析', en: 'Descriptive analysis' },
    icon: 'descriptive',
    entries: ['histogram', 'box', 'violin', 'ecdf', 'categorical', 'distribution', 'missing']
  },
  {
    id: 'survey',
    label: { zh: '问卷分析', en: 'Survey analysis' },
    icon: 'survey',
    entries: ['categorical', 'mosaic', 'groups', 'relationship', 'correlation']
  },
  {
    id: 'composite',
    label: { zh: '综合评价', en: 'Composite scoring' },
    icon: 'composite',
    entries: ['pca', 'kmeans', 'cluster_diag', 'correlation']
  },
  {
    id: 'difference',
    label: { zh: '差异性分析', en: 'Difference tests' },
    icon: 'difference',
    entries: ['groups', 'anova2', 'abtest', 'mean_ci', 'box', 'violin']
  },
  {
    id: 'correlation',
    label: { zh: '相关性分析', en: 'Correlation' },
    icon: 'correlation',
    entries: ['correlation', 'relationship', 'scatter', 'pairplot', 'hexbin']
  },
  {
    id: 'forecast',
    label: { zh: '预测模型', en: 'Predictive models' },
    icon: 'forecast',
    entries: ['ols', 'ridge', 'lasso', 'logit', 'tree', 'forest', 'mlp', 'arima', 'ets']
  },
  {
    id: 'stats',
    label: { zh: '统计建模', en: 'Statistical modeling' },
    icon: 'stats',
    entries: ['ols', 'vif', 'power', 'anova2', 'distribution', 'groups']
  },
  {
    id: 'econometrics',
    label: { zh: '计量经济模型', en: 'Econometric models' },
    icon: 'econometrics',
    entries: ['ols', 'ridge', 'lasso', 'vif', 'influence', 'residual']
  },
  {
    id: 'medical',
    label: { zh: '医学统计模型', en: 'Medical statistics' },
    icon: 'medical',
    entries: ['groups', 'anova2', 'power', 'logit', 'roc', 'calibration', 'distribution']
  },
  {
    id: 'classify',
    label: { zh: '机器学习分类', en: 'ML classification' },
    icon: 'classify',
    entries: ['logit', 'tree', 'forest', 'mlp', 'roc', 'pr', 'calibration', 'gain', 'learning']
  },
  {
    id: 'regress',
    label: { zh: '机器学习回归', en: 'ML regression' },
    icon: 'regress',
    entries: [
      'ols',
      'ridge',
      'lasso',
      'tree',
      'forest',
      'mlp',
      'residual',
      'influence',
      'pdp',
      'permutation',
      'learning'
    ]
  },
  {
    id: 'optimization',
    label: { zh: '规划求解', en: 'Optimization' },
    icon: 'optimization',
    entries: ['optimize']
  },
  {
    id: 'visualization',
    label: { zh: '研究模型可视化', en: 'Model visualization' },
    icon: 'visualization',
    entries: [
      'residual',
      'influence',
      'cluster_diag',
      'learning',
      'pdp',
      'permutation',
      'correlation',
      'pairplot'
    ]
  },
  {
    id: 'market',
    label: { zh: '市场研究模型', en: 'Market research' },
    icon: 'market',
    entries: ['abtest', 'gain', 'kmeans', 'mosaic', 'sankey', 'grouped_means', 'calendar']
  },
  {
    id: 'signal',
    label: { zh: '信号分析', en: 'Signal analysis' },
    icon: 'signal',
    entries: ['decomposition', 'acf', 'lag', 'line', 'calendar', 'seasonal', 'arima', 'ets']
  }
]
