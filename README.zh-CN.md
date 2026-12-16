# DataAgent（Circle-DataAgent）— 初版中文说明

> **说明**：本文件是 0.1.1 初版的中文功能概览，保留作历史参考。当前实现（隐私级别与审计哈希链、62 个工具、领域推断与时间漂移、评测结果与已知限制）以英文 [README.md](README.md) 与 [evaluation/README.md](evaluation/README.md) 为准；文中的工具数量与个别隐私表述已按现状做了最小标注。

**本地数据 · 云端思考。** 一个跑在自己电脑上的数据分析智能体：数据、计算、图表全部留在本机，只把统计摘要发给大模型做推理。

- 编排：LangGraph（本地运行）
- 计算：pandas / polars / DuckDB / scikit-learn / statsmodels / SciPy
- 界面：Electron + React 19 + Tailwind v4 + Plotly，中英双语
- 模型：任意 OpenAI 兼容接口（DeepSeek / OpenAI / Kimi / 通义 / Ollama）

---

## 为什么这样设计

传统方案要把数据上传到云端，既贵又过不了隐私评审。这里反过来：

```
┌────────────────────────── 本地电脑 ──────────────────────────┐
│  Electron 界面                                                │
│      │ SSE                                                   │
│  FastAPI sidecar (127.0.0.1 + 随机 token)                    │
│      ├─ LangGraph 状态机：agent ⇄ tools                       │
│      ├─ 62 个本地工具（pandas / sklearn / statsmodels）        │
│      ├─ Plotly 图表（只回传 JSON，图片本地渲染）               │
│      └─ Privacy Broker ──────► 云端 LLM（无状态）             │
└───────────────────────────────────────────────────────────────┘
```

一次 10 步分析，外发内容通常只有 **几万 token 的统计量**；如果上传原始表，100 万行根本放不进上下文。

**图片永远不发给模型。** 图表在本地渲染，模型只看到图背后的数字（偏度、p 值、R²……），这是省 token 的关键。

---

## 快速开始（Windows）

### 1. 后端

```powershell
cd backend
uv sync --python 3.12
uv run python -m dataagent.sidecar
```

后端只监听 `127.0.0.1:8787`。

### 2. 前端

```powershell
cd desktop
npm install
npm run dev
```

首次启动如果 Electron 二进制没有下载成功（国内网络常见）：

```powershell
$env:ELECTRON_MIRROR="https://npmmirror.com/mirrors/electron/"
node node_modules/electron/install.js
```

或者直接运行 `scripts\dev.ps1`（会同时拉起后端和 Electron）。

### 3. 配置模型

打开右上角「设置」，填写：

| 字段 | 示例 |
|---|---|
| Base URL | `https://api.deepseek.com/v1` |
| 模型 | `deepseek-chat` |
| API Key | `sk-...` |

也可以写在 `backend/.env`（参考 `.env.example`）：

```dotenv
DATAAGENT_LLM_BASE_URL=https://api.deepseek.com/v1
DATAAGENT_LLM_API_KEY=sk-...
DATAAGENT_LLM_MODEL=deepseek-chat
```

**完全离线**：本地跑 Ollama，Base URL 填 `http://127.0.0.1:11434/v1`，模型填 `qwen2.5:14b`，Key 随便填。

### 4. 没有 API Key 也能跑通链路

仓库自带一个 OpenAI 兼容的 mock，用来验证「对话 → 工具 → 图表 → 回答」全流程：

```powershell
cd backend
uv run python scripts/mock_llm.py
# 另开一个终端
$env:DATAAGENT_LLM_BASE_URL="http://127.0.0.1:8899/v1"
$env:DATAAGENT_LLM_API_KEY="mock"
uv run python -m dataagent.sidecar
```

首页点「示例数据」即可得到一份 1,800 行的合成销售数据（含故意设计的「地区 × 性别」交互效应和两个假 PII 字段）。

---

## 隐私边界

| 外发级别 | 发送内容 | 适用 |
|---|---|---|
| **仅结构** `schema` | 列名、类型、行数 | 字段名本身敏感 |
| **统计摘要** `aggregate`（默认） | 分布统计、缺失率、检验结果、模型指标 | 绝大多数场景 |
| **严格** `strict` | 列名全部别名化，数值粗化，只保留定性结论 | 高敏行业演示 |

具体措施：

- **PII 自动识别**：姓名 / 手机 / 邮箱 / 身份证 / 银行卡 / 地址等字段，值永远不会出现在工具返回里，列名在外发时替换为 `f1…fn` 别名，本地再映射回来。
- **最小单元抑制**：`n < 5` 的统计对象直接标记 `suppressed`，防止反推个体。
- **数值扰动**：所有浮点数统一 4 位有效数字。
- **图表不外传**：只发送图背后的统计摘要。
- **审计日志**：`storage/audit/audit-YYYYMMDD.jsonl` 记录每次外发的工具、字段名、字符数与 token 估算，不记录字段值。
- **本地 API 防护**：仅绑定回环地址；打包模式使用每次启动随机 token；SQL 工具只允许 `SELECT/WITH`，禁止 DDL/DML 与文件读取。

> 注意：自由文本里手打的姓名不会被自动识别。PII 防护针对的是数据列，不是聊天输入。

---

## 它自己会提分析建议

打开数据集后，agent 先做本地画像，然后给出建议卡。建议不是让模型瞎想，而是**本地规则引擎 + 统计检验**先算出候选，再由模型排序和写理由：

- 数值列偏态 → 直方图 + Q-Q + P-P + 分布拟合
- 数值 × 分类 → 自动选择 t / Welch / ANOVA / Mann-Whitney / Kruskal，并给效应量与事后检验
- 数值 × 数值 → 散点 + 相关检验 + 回归 + 残差诊断
- 时间列 → STL 分解 + ADF 平稳性 + ARIMA/ETS 预测（含 95% 区间与回测 MAPE）
- **分类 × 分类对数值目标** → 双因素方差分析扫描交互项，显著时直接建议交叉分析
- 有目标变量 → 回归 / 决策树 / MLP 基线对比

例如示例数据会自动报出：

> 检测到「地区」与「性别」对「销售额」存在交互作用（p=3.33e-33，partial η²=0.085），说明两个维度的组合效果不是简单相加，值得做交叉分析。

---

## 清洗会真的生成副本

当用户说“清洗一下”“去重”“补缺失”“生成一份干净数据”时，agent 会直接调用 `clean_data`，而不是只给方案：

- 缺失率 ≤60% 的列自动填补：数值用中位数，低基数分类用众数，高基数分类填「未知」，避免用一个偶然值代替缺失
- 缺失率 >60% 的列无法可靠分析，清洗副本中会删除并在报告里列出
- 删除完全重复的行、删除常量列；填补缺失后如果产生新的重复行，会再执行一次去重，保证副本没有重复
- 默认删除 |z| > 4 的异常行（可在表单里改为截断或保留）
- **永远创建一个新数据集**，命名为「原数据集 · 清洗后」，原始数据一行都不会改
- **副本文件会写到源文件所在目录**，命名为 `原文件名（副本）.csv`（Excel 为 `.xlsx`，Parquet/JSON 同理）；源文件不是本地文件时退回应用数据目录
- 生成后自动切换到副本，右上角质量分和右侧画像会更新为副本的评分；左侧数据集列表也会出现新副本
- 清洗完成后给出一份**清洗报告**：质量分前后对比、行数/列数、缺失率、重复行，以及每项处理涉及的列和数量；同时保留一张明细表
- 高基数字段不会被自动删除（可能是客户名、产品编号），会在报告里标注为建模注意项
- 异常值只处理画像明确标记为存在异常值的列，并且一次固定规则完成；不会再循环反复删尾，也不会把用户 ID、订单 ID 等未标记的列当异常值删掉
- **同一原件谱系只保留原始数据集和最新一次生成的副本**：再次清洗或删列时，上一版副本的数据集记录、Parquet、画像、图表产物及同目录副本文件会自动清理；原始文件始终不动
- 缺失值百分比图固定使用 0–100% 横轴，并在条旁显示数值，避免单列缺失率被放大成“铺满整张卡”
- 即使数据本身很干净，也会创建一个副本

## Token 用量

- 顶部工具栏常驻 token 用量：显示输入+输出的总 token 数，悬停可看「输入 / 输出 / 模型调用次数」
- 优先使用模型返回的真实 usage；流式响应没有返回 usage 时，回退为按发送字符估算并显示 `~`
- 右侧「隐私」面板和审计记录仍保留每次外发的字符数与工具结果 token
- 余额查询因供应商而异，目前统一显示 token 用量，不发起额外网络请求

## 左侧分析工具菜单

左侧数据集下方是常驻的「分析工具」导航，按使用场景分组，点击分类展开模型/图表，点击条目弹出参数表单并在本地运行：

- 数据处理：质量报告、预览、缺失值分布、清洗副本、按指定列删除特征（生成副本）、分组汇总、异常值扫描
- 描述性分析：直方图、箱线、小提琴、ECDF、分类频数、分布拟合、缺失值
- 问卷分析：分类频数、马赛克、组间比较、关系检验、相关性
- 综合评价：PCA、KMeans、聚类诊断、相关性
- 差异性分析：组间比较、双因素方差、A/B 实验、均值 CI、箱线/小提琴
- 相关性分析：相关矩阵、关系检验、散点、散点矩阵、Hexbin
- 预测模型：OLS/Ridge/Lasso/逻辑回归、决策树/随机森林/MLP、ARIMA/ETS
- 统计建模：回归、VIF、功效与样本量、双因素方差、分布拟合、组间比较
- 计量经济模型：OLS、Ridge/Lasso、VIF、影响点、残差诊断
- 医学统计模型：组间比较、双因素方差、功效、逻辑回归、ROC、校准、分布拟合
- 机器学习分类：逻辑回归、树/森林/MLP、ROC/PR/校准、增益、学习曲线
- 机器学习回归：线性/正则回归、树/森林/MLP、残差、影响点、PDP、排列重要性、学习曲线
- 规划求解：预算内优选（0/1 规划）——在预算内挑出总价值最高的一组行，输出选中清单和成本—价值图
- 研究模型可视化：残差、影响点、聚类诊断、学习曲线、PDP、排列重要性、相关矩阵、散点矩阵
- 市场研究模型：A/B 实验、增益/提升、聚类、马赛克、桑基、分组均值、日历热力
- 信号分析：分解、ACF/PACF、滞后、趋势、日历热力、季节子序列、ARIMA/ETS

运行结果直接进入当前对话并生成图表，不经过大模型、不消耗 token；侧栏和右侧「分析」标签共用同一套参数表单。

用户明确要求删除指定列/特征时，agent 调用 `drop_columns`，只移除用户点名的字段并生成新副本；原件不改，当前对话继续使用新副本。若用户只说“删一些特征”但没给列名，agent 会先列候选并请用户确认，不会擅自挑列。

## 右侧分析启动器

右侧「分析」标签是一个本地模型/图表目录，不经过大模型，点选即可运行：

- 线性模型：OLS、Ridge、Lasso、逻辑回归
- 非线性：决策树、随机森林、MLP
- 时间序列：ARIMA/SARIMA、ETS
- 无监督：KMeans、PCA
- 图表：直方图、散点、箱线、小提琴、Q-Q、P-P、均值 CI、分组均值、相关性、残差、趋势、ACF/PACF、分解、ROC/PR/校准、增益、PDP、排列重要性、聚类诊断、影响点、马赛克、桑基、日历、季节子序列、滞后、ECDF、雨云、山脊等

点击后弹出参数表单：因变量、自变量（多选）、树的数量、最大深度、叶节点样本数、正则强度、预测步数等。默认值会根据数据量、目标候选和列类型自动推荐，并在表单顶部说明推荐理由。运行结果直接进入对话并生成图表，不消耗模型 token。

## 选项式交互

每轮分析结束后，回答下方会出现 A/B/C 三个可点击的下一步，以及 D「自己写」：

- A/B/C 由模型的 `offer_choices` 工具生成，每个选项都带完整指令，点击即执行
- 如果模型没有主动调用，后端会用本地建议引擎补 3 个选项，保证交互入口始终存在
- D 会聚焦输入框，让用户自由描述下一步

## 图表与排版

- 图表默认只在当前会话内存中临时展示，分析过程中不会自动写入磁盘；关闭应用后未保存的图表会消失
- 只有点击图表右上角的「保存图表（PNG）」时，才会同时把图表元数据保存到本地产物目录并导出 PNG；已保存图表可在重启后恢复
- 低饱和柔和配色：雾蓝、鼠尾草绿、陶土、藕粉、沙色，避免默认 Plotly 的高饱和色
- 去掉图内重复标题，标题和说明交给卡片；图表画布只留数据和轻量坐标
- 点状浅网格、无轴线、无刻度线；柱状图使用圆角，折线与拟合线使用平滑曲线
- 字体统一为 Segoe UI Variable / 微软雅黑 UI；正文 14px、行高 1.85，卡片标题 13.5px，说明 11.5px
- 图表卡片使用暖白渐变底、24px 圆角和柔和阴影；多面板图（残差、分解、ACF）会按内容自动加高，不会被压扁

## 工具清单（初版 59 个；当前 62 个，新增 `time_drift`、`bootstrap_ci`、`compare_models`）

| 分类 | 工具 |
|---|---|
| 数据（8） | `describe_dataset` `describe_column` `sql_query` `quality_report` `clean_data` `drop_columns` `aggregate` `preview_rows` |
| 统计检验（9） | `compare_groups` `test_relationship` `distribution_fit` `correlation_matrix` `outlier_scan` `two_way_anova` `power_analysis` `vif_report` `ab_test` |
| 建模（7） | `fit_regression` `train_tree` `train_forest` `train_mlp` `train_timeseries` `cluster` `pca_analysis` |
| 图表与可解释性（33） | `plot_histogram` `plot_qq` `plot_pp` `plot_mean_ci` `plot_box` `plot_violin` `plot_ridgeline` `plot_raincloud` `plot_ecdf` `plot_scatter` `plot_hexbin` `plot_pairplot` `plot_line` `plot_lag` `plot_residual` `plot_acf_pacf` `plot_missing` `plot_grouped_means` `plot_categorical` `plot_mosaic` `plot_sankey` `plot_calendar` `plot_seasonal_subseries` `plot_decomposition` `plot_roc` `plot_pr` `plot_calibration` `plot_gain_lift` `plot_learning_curve` `plot_cluster_diagnostics` `plot_influence` `plot_pdp` `plot_permutation_importance` |
| 规划求解（1） | `optimize_selection` |
| 交互（1） | `offer_choices` |

工具设计成「少而深」：一个 `compare_groups` 覆盖 6 种检验并自动检查前提；一个 `train_timeseries` 同时完成平稳性检验、定阶、预测、回测和两张诊断图；一个 `two_way_anova` 会直接给出交互项的 p 值与偏 η²；`plot_pdp` 用随机森林计算部分依赖与 ICE，`plot_permutation_importance` 提供模型无关的特征重要性。

已自动产出的图表还包括：相关性热力图、决策树结构、特征重要性、混淆矩阵、实际-预测图、聚类 PCA 散点、训练损失曲线、时间序列分解、预测区间图、PCA 碎石图与双标图等，合计 40+ 种视觉形态。

---

## 项目结构

```
data-agent/
├─ backend/
│  ├─ dataagent/
│  │  ├─ agent/          # LangGraph 图、节点、系统提示词
│  │  ├─ tools/          # 注册表 + 数据/统计/建模/图表/可解释性工具
│  │  ├─ charts/         # Plotly 图工厂与统一主题
│  │  ├─ privacy.py      # 别名映射、脱敏、审计
│  │  ├─ profiling.py    # 数据画像、交互作用扫描
│  │  ├─ suggestions.py  # 规则引擎：自动分析建议
│  │  ├─ trace.py        # 工具调用轨迹（用于复现 Notebook）
│  │  ├─ notebook.py     # .ipynb 生成器
│  │  ├─ sidecar.py      # FastAPI + SSE + 数据库导入
│  │  └─ store.py        # Parquet 数据集仓库
│  ├─ scripts/mock_llm.py
│  └─ tests/test_smoke.py
├─ desktop/
│  ├─ src/main/          # Electron 主进程（开发/生产启动后端）
│  ├─ src/preload/
│  └─ src/renderer/      # React + Tailwind + Plotly
├─ scripts/
│  ├─ dev.ps1
│  ├─ build-sidecar.ps1
│  └─ package-app.ps1
└─ storage/              # 数据集、图表产物、审计日志（gitignore）
```

---

## 导出报告与复现

- **导出 PDF**：点右上角「导出 PDF」，布局切换到打印友好模式（隐藏侧栏、输入框和工具时间线，保留报告头、结论、表格与全部图表），在 Electron 打印对话框里另存为 PDF。所有图表本地渲染，不依赖网络。
- **导出 Notebook**：点「导出 Notebook」会下载一个 `.ipynb`，按顺序重放本次会话中执行过的所有本地工具调用（含参数与结果摘要），可在同一台机器上直接运行。工具调用参数记录在 `storage/traces/`，只含列名和参数，不含原始数据。
- **测试模型连接**：设置弹窗里点「测试连接」，会用当前 Base URL / 模型 / Key 发一次最小请求并返回结果，不用先保存。

## 应用图标

应用图标与界面标记统一为白底黑色圆环。运行 `python scripts/make_icon.py` 会生成 Windows 多尺寸 `icon.ico`、兼容旧快捷方式的 `icon-dog.ico`、预览 PNG 和界面用的 `app-mark.png`。

## 数据库接入

侧栏「连接数据库」支持 SQLite / PostgreSQL / MySQL：

```
sqlite:///C:/path/to/database.db
postgresql+psycopg://user:password@localhost:5432/dbname
mysql+pymysql://user:password@localhost:3306/dbname
```

只允许 `SELECT` / `WITH` 查询，最多导入 100 万行，结果写入本地 Parquet，之后与文件数据集完全一样。连接错误会先做密码脱敏再显示。

## 测试

```powershell
cd backend
uv run pytest -q
```

覆盖：画像与 PII 识别、PII 问题列名别名化、交互作用检测、建议生成、SQL 白名单、组间检验、清洗与同目录副本、指定列删除与同轮数据集切换、工具调用预算与合法 JSON 截断、SARIMA 季节回测、33 类图表产物、回归 / 决策树 / 随机森林 / MLP / 时序 / 聚类 / PCA、A/B 检验、功效分析、VIF、数据库导入、Notebook 生成、A/B/C 选项工具、隐私脱敏。

前端类型检查与构建：

```powershell
cd desktop
npm run typecheck
npm run build
```

---

## 打包

```powershell
# 1. 先构建 Python sidecar（PyInstaller one-folder）
powershell -ExecutionPolicy Bypass -File scripts\build-sidecar.ps1

# 2. 默认生成免安装便携 ZIP（解压后双击 DataAgent.exe）
powershell -ExecutionPolicy Bypass -File scripts\package-app.ps1

# 只生成未压缩的 win-unpacked 目录：
powershell -ExecutionPolicy Bypass -File scripts\package-app.ps1 -Dir

# 仅在明确需要安装器时使用：
powershell -ExecutionPolicy Bypass -File scripts\package-app.ps1 -Installer
```

产物在 `desktop/release/`：

- `DataAgent-0.1.1-portable-win-x64.zip`：免安装便携包；解压后双击 `DataAgent.exe`，不需要 Python、Node 或管理员权限
- `win-unpacked\DataAgent.exe`：便携包内的启动程序；不能单独从资源目录中拎出运行
- `-Installer` 生成 NSIS 安装器，常规打包流程默认不生成安装器

程序和数据分开存放：数据集、对话、设置保存在 `%LOCALAPPDATA%\DataAgent`，移动或替换便携 ZIP 不会移动用户数据。解压后的程序目录约 1GB；便携 ZIP 的实际大小以每次构建产物为准。sidecar 日志写到 `%LOCALAPPDATA%\DataAgent\logs\sidecar.log`。

本机已验证：PyInstaller sidecar 能独立启动并执行决策树 / SQL / 图表；Electron 打包后的应用能拉起 sidecar（随机端口）、加载界面并显示工具清单。未签名 exe 在客户机器上可能触发 SmartScreen，正式交付建议购买代码签名证书。

生产模式下 Electron 主进程会自动：

1. 选一个随机端口启动 sidecar；
2. 生成随机访问 token；
3. 轮询 `/api/health`；未就绪时在界面显示启动错误，而不是假报可用；
4. 退出时结束 sidecar 进程。

---

## 已知限制（下一步）

- SHAP 依赖较重（numba/llvmlite），当前用「排列重要性 + PDP/ICE」覆盖模型可解释性；需要精确 Shapley 值时可作为可选扩展安装。
- 数据库通过 SQLAlchemy 接入，SQL Server 需要额外安装 `pyodbc` 与系统 ODBC 驱动。
- Excel 只读取第一个 sheet。
- 300MB 以上文件建议先转 Parquet 或切分。
- 建议排序目前是规则引擎 + 模板文案；接口已预留，可接模型做二次排序。
- 打包已在本机验证（sidecar + 便携 ZIP + 启动界面），仍建议在干净 Windows 用户目录下做一次完整启动验收。

---

## 安全提醒

- 不要把 sidecar 暴露到 `0.0.0.0`。
- 生产打包务必保留随机 token（主进程已实现）。
- `sql_query` 已限制只读，但不要给不可信用户开放任意 SQL 能力。
- 云端模型的 API Key 存在本地 `storage/settings.json`（已尝试设为仅当前用户可读），不会上传。
