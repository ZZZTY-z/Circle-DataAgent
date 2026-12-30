# Circle DataAgent

[English](README.md) · **版本 0.2.1** · 本地优先的桌面 AI 数据分析助手

Circle DataAgent 面向业务人员、数据分析师和非技术用户：在本地完成专业的数据清洗、探索分析、统计检验、机器学习、可视化、商业 BI 看板和经营报告，同时把原始数据尽可能留在本机，只向模型发送受控摘要与结构化收据。

产品运行时采用**单一主 Agent**；开发与验收阶段使用的产品/隐私/Token/红队/发布多 Agent 评审仅为研发流程，不是产品内部多智能体。

> **证据边界**：本仓库所有测试、基准与截图均来自合成数据和隔离临时存储；未调用真实付费模型，未使用真实用户数据。Token 数据是离线 `tiktoken` 代理计数，不是供应商账单。

## 1. 项目简介与核心价值

- **本地优先**：筛选、清洗、关联、透视、统计、建模、图表与导出都在本机 Python 引擎执行；原始行默认不外发。
- **可用且可审计的隐私边界**：保留 L0–L4 披露档位、逐次用户授权、拒绝/撤销、硬保护字段、小样本抑制、别名映射、审计链与 DPAPI 凭据保护。
- **默认 L0 也能实际工作**：本地加工/出图/导出在 L0 可执行，但模型只能看到结构收据（计数、数据集 ID、列名），看不到数据值或统计量。
- **连续分析记忆**：目标、已完成任务、用户决定（如“保留异常/长尾记录”）、结果引用与数据版本本地持久化；自动建议与 AI 主动选项统一经过记忆过滤。
- **受控数据加工**：所有修改通过 `DatasetStore.derive()` 生成新数据集，原表不变；记录处理规则与血缘，支持重复请求复用、失败回滚和关联重复键拒绝。
- **商业 BI 与报告**：声明式看板规格、冻结快照、统一指标口径、确定性管理层摘要和本地 A4 PDF 报告。
- **Token 效率**：紧凑工具面、按需工具发现、分阶段建模绑定、上下文压缩与结果复用/缓存；R14 离线 E7 基准输入 Token 相对归档基线下降 **45.78%（cl100k）/ 43.13%（o200k）**。
- **可维护交付**：构建标识包含源码内容指纹；提供发布、校验、安装与回滚脚本，支持自定义正式运行目录。

## 2. 产品界面及实际功能展示

以下截图均使用合成示例数据与隔离存储生成：

| 首页 / 数据工作区 | 示例数据已加载 | 项目记忆面板 |
|---|---|---|
| ![首页](docs/screenshots/app-home.png) | ![示例数据](docs/screenshots/app-demo.png) | ![项目记忆](docs/screenshots/project-memory.png) |

主要功能：

- **数据导入**：CSV/TSV/TXT、Excel、Parquet、JSON/JSONL、本地数据库查询、合成示例数据。
- **数据体检**：字段画像、质量分、缺失/重复/异常发现、清洗报告与前后质量变化。
- **分析工具**：描述统计、分组汇总与组间比较、相关/关系检验、时间漂移、分布拟合、Bootstrap 置信区间、OLS/正则回归、树/森林/MLP、聚类、时序及模型比较。
- **可视化**：本地 Plotly 交互图（直方图、箱线图、散点图、残差图、ROC/PR 等）；图表默认只存在于当前会话内存，点击保存才落盘或导出 PNG。
- **BI 看板与报告**：草稿/规格校验、KPI 与同环比、趋势/贡献图、快照与追溯表、管理层摘要和本地 PDF 导出。
- **项目记忆**：查看/编辑/删除/清空目标、任务、决定与结果引用，支持过期标记和主动重算。
- **数据加工**：条件筛选保存子集、选列/删列/重命名、排序、计算字段、类型转换、分箱、多表关联、透视、本地 CSV/XLSX 导出。

## 3. 整体系统架构图

```mermaid
flowchart LR
    subgraph Desktop["Electron 桌面端（React + TypeScript）"]
        UI["对话 / 选项卡片"]
        MemoryUI["项目记忆与进度面板"]
        BI["BI 工作区与报告预览"]
        Preload["Preload 桥（appInfo / backend / PDF 保存）"]
    end

    subgraph Sidecar["本地 Python Sidecar（FastAPI）"]
        API["REST / SSE API"]
        Agent["LangGraph 分析 Agent"]
        R12["R12 运行时：计划、合同、质量门、复用缓存"]
        Privacy["隐私代理 + 授权管理器"]
        Tools["工具注册表（数据/统计/ML/图表/加工/元工具）"]
        Memory["项目记忆存储"]
        BIEngine["BI 服务：规格、引擎、快照、报告渲染"]
        Store["DatasetStore（Polars/Pandas + 元数据 + 血缘）"]
        Audit["审计日志 + Trace"]
        Vault["DPAPI 凭据库 + 本地设置"]
    end

    subgraph Local["本地资源"]
        Data["本地数据集与产物"]
        Model["可选 OpenAI 兼容 LLM 端点（外部，受控出口）"]
    end

    Desktop <-->|"本机 token 保护 API"| API
    API --> Agent
    Agent --> R12
    R12 --> Tools
    Tools --> Store
    Tools --> Privacy
    R12 --> Memory
    API --> BIEngine
    BIEngine --> Store
    API --> Audit
    API --> Vault
    Agent -->|"仅脱敏摘要/结构收据"| Model
    Tools --> Data
    Privacy --> Data
```

关键模块：

| 路径 | 职责 |
|---|---|
| `backend/dataagent/sidecar.py` | FastAPI 入口、SSE 对话流、数据集/BI/授权/记忆 API |
| `backend/dataagent/agent/` | LangGraph 图、R12 运行时/合同/声明/质量门、提示词、LLM 封装 |
| `backend/dataagent/tools/` | 受控工具注册与实现（数据、统计、模型、图表、加工、授权、选项） |
| `backend/dataagent/privacy.py`、`consent.py`、`levels.py` | 隐私代理、别名映射、授权同意、L0–L4 档位 |
| `backend/dataagent/memory.py` | 本地项目记忆、决定解析、派生继承、建议/选项过滤 |
| `backend/dataagent/store.py` | 数据导入、版本、血缘、派生数据集、副本保留 |
| `backend/dataagent/bi/` | 声明式 BI 规格/引擎、快照、确定性报告与 PDF HTML |
| `backend/dataagent/semantic_profile.py`、`profiling.py` | 语义字段档案（confirmed/inferred）与数据画像/摘要 |
| `desktop/src/main/`、`preload/` | Electron 生命周期、sidecar 启动、构建标识、本地 PDF 保存 |
| `desktop/src/renderer/` | React 界面、对话/选项、侧边栏、记忆面板、BI 工作区/报告、国际化和图表 |
| `scripts/` | 构建标识、PyInstaller sidecar、便携包、发布、校验、安装与回滚脚本 |

## 4. AI Agent 工作流程

```mermaid
flowchart TD
    A["用户问题 / 点击下一步选项"] --> B["任务分类 + 合同预检"]
    B --> C{"需要澄清？"}
    C -- 是 --> C1["展示简洁澄清，不执行工具"]
    C -- 否 --> D["按隐私档位/请求绑定允许工具"]
    D --> E["模型规划并调用有界本地工具"]
    E --> F["隐私代理脱敏工具输出"]
    F --> G["R12 观察：证据、计划步骤、记忆、去重/复用缓存"]
    G --> H{"需要继续工具轮次？"}
    H -- 是 --> E
    H -- 否 --> I["生成草稿回答"]
    I --> J["确定性质量门：数字、引用、统计极性、排名、模型、图表"]
    J --> K{"通过？"}
    K -- 否 --> L["基于结构化反馈修复"]
    L --> M{"剩余修复预算？"}
    M -- 是 --> E
    M -- 否 --> N["安全停止/拒绝，不展示未支持的草稿"]
    K -- 是 --> O["输出最终正文"]
    O --> P["仅在正文验证通过后发送经记忆过滤的选项"]
```

- 计划不是装饰：任务合同与质量门核对引用的数值、工具、artifact 和统计结论是否来自本轮真实工具结果。
- 模型可以提出工具调用、摘要和选项，但执行权限、隐私过滤和最终回答接受由宿主代码决定。
- 缺少必需工具/artifact 或工具失败时诚实说明限制或安全停止，不以替代计算或自报分数冒充完成。

## 5. 本地计算与模型协作机制

- 模型默认只读取精简数据集卡片/摘要、已确认语义字段和脱敏工具结果；未授权的小样本原始行不进入上下文。
- 本地 Python 完成重计算：Polars/Pandas 数据处理、SciPy/statsmodels/sklearn 统计建模、Plotly 图形生成和快照计算。
- 工具输出经 `PrivacyBroker` 处理：分类值别名、L1 精度粗化、L2 受控聚合、小样本组抑制（`min_cell >= 5`）与硬保护字段阻断。
- **本地计算权限与模型披露权限分离**：L0 下模型可调用允许的本地加工/出图/导出工具，但返回给模型的内容被缩减为结构收据（`local_only: true`，仅计数/ID/列名）；详细图表/表格只在本地界面展示。本地 `/run-tool` API 服务于本地桌面 UI，不作为模型披露通道。
- 未配置模型端点时，软件可离线使用本地工具、BI 和报告；配置 OpenAI 兼容端点后才启用聊天模型，请求仅通过受控网关发送脱敏摘要/结构收据。

## 6. 隐私保护与分级授权机制

| 常驻档位 | 模型可见数据 | 本地能力 |
|---|---|---|
| **L0（默认）** | 仅结构/元数据；本地工具调用返回结构收据，不含数据值或统计量 | 结构工具 + 22 个本地加工/出图/导出工具 + aggregate（仅结构收据） |
| **L1** | 受控聚合统计，带值别名/精度粗化 | 本地分析、图表、建模与 BI |
| **L2** | 在既有作用域规则下更精确的统计摘要 | 同上，用于更完整分析 |
| **L3 / L4** | 非常驻，只能逐次用户批准 | 批准后按最小字段/行范围披露 |

保留的安全机制：

- 每个模型请求服务端绑定工具集（`bound_tool_names` ∩ `effective_tool_names`）及单次运行工具预算。
- `sql_query` 永久禁止模型调用（自由 SQL 可探测原始值）；仅内部/本地受控路径可用。
- 披露请求需要用户在本地界面确认预览；拒绝/超时不重复申请相同范围。
- Windows DPAPI 保护凭据；审计日志哈希链；Trace；按主体/数据版本/画像/授权分域的缓存键；派生数据重建别名并失效旧缓存。
- 硬保护字段（密钥/支付安全码等）永不披露；PII 字段只能走显式授权路径。

## 7. Token 优化原理及实验结果

运行时通过以下方式降低提示成本：

- 默认紧凑分析工具面 + `discover_tools` 按需加载工具组；
- 预测建模按阶段收窄工具绑定（流程中 `12 → 26 → 26 → 4`）；
- 精简系统提示与上下文投影，避免重复注入旧版大段规则；
- 脱敏 schema 复用、按作用域缓存和重复工具调用去重；
- 项目记忆只在非空时注入短结构化文本，不重复注入完整聊天历史或原始数据。

**R14 E7 异构多工具离线基准**（6 轮 Q1/Q2/T/M/C/R，17 次请求，脚本化模型，真实本地工具网关）：

| Tokenizer 代理 | 归档 R11 基线 | 本轮配对基线 | R14 final | 相对归档 | 相对配对 |
|---|---:|---:|---:|---:|---:|
| cl100k_base | 158,588 | 166,875 | **85,994** | **-45.78%** | **-48.47%** |
| o200k_base | 137,762 | 145,378 | **78,350** | **-43.13%** | **-46.11%** |

六轮 `runtime.quality.final_status` 均为 `passed`，调用次数与基线一致。以上为离线 `tiktoken` 代理计数（合成任务），**不是真实 API 账单**；真实供应商费用未知（未调用付费模型）。

## 8. 数据清洗、加工与派生数据集

- `quality_report` / `clean_data`：重复处理、有界缺失值处理、常量/高缺失列、异常值规则（`iqr`、`zscore`、`quantile`）及质量前后报告。
- 所有修改操作通过 `DatasetStore.derive()` 生成**新**数据集；原数据集保持不变；元数据记录 `parent_id`、`derived_kind` 和 `derivation_rule` 血缘。
- `filter_rows`：最多 8 个条件的 `and/or` 组合，支持 `eq/ne/gt/gte/lt/lte/between/in/not_in/contains/startswith/endswith/is_null/not_null`；空结果拒绝；相同规则重复请求复用已有子集；失败回滚。
- `select_columns`、`drop_columns`、`rename_columns`、`sort_rows`、`compute_column`、`cast_types`、`bin_column`、`pivot_table`。
- `join_datasets`：本地关联，强制校验右表关联键唯一（`many_to_one`），拒绝重复键以防金额重复累计。
- `export_dataset`：导出到本地存储 `exports/` 的 CSV/XLSX，不联网。
- 副本保留：重复清洗/删列只保留原件与最新受管副本，自动清理被取代的副本记录、Parquet、画像/产物与同目录旧副本文件。

## 9. 项目记忆与连续分析

`ProjectMemoryStore` 为每个数据集保存精简、脱敏的本地文档：

- 项目目标、已完成任务（体检/清洗/筛选/关联等）、结果引用（工具、证据 ID、artifact、数据版本）、用户决定、派生继承与过期结果标记。
- **决定在本地强制执行**：用户明确“保留异常/长尾记录，不删除”后记录 `keep_outliers`；聊天工具路径和直接本地工具路径都会覆盖默认 `clean_data` 异常删除/截断策略。
- **不重复推荐**：自动建议（`filter_suggestions`）与 AI 主动 `offer_choices`（`filter_choice_options`）统一过滤：已完成体检不再推荐体检，已完成清洗或存在保留异常/全部行/跳过清洗决定时不再推荐清洗/删异常选项。
- **过期与重算**：派生数据集继承适用的目标/决定/任务，但标记旧结果为 `stale`；数据版本变化会令旧结果过期，提示词要求说明变化与重算原因。
- **用户可控**：桌面「项目记忆」面板展示当前数据摘要、待解决问题、目标、已完成任务、决定与结果引用，支持新增/编辑/删除/清空及对结果发起主动重算。
- 记忆按数据集 ID/版本隔离，只作上下文，不授予工具或披露权限，不保存原始样本值或原始对话。

## 10. 统计分析、机器学习与可视化

- 描述统计与质量/摘要；分组比较（t/Welch/Mann-Whitney/ANOVA/Kruskal-Wallis，含效应量与事后检验）；相关/关联/关系检验；时间漂移、分布拟合、Bootstrap 置信区间。
- OLS/正则回归诊断、树/森林/MLP、聚类、时序与模型比较，报告训练/测试/CV 指标并提示泄漏与局限。
- 30+ 图表工具（直方图、箱线图、散点、折线、ECDF、QQ、残差、ROC、PR、校准、学习曲线、PDP、置换重要性等），Plotly 本地渲染。
- 确定性质量门阻止无证据数值、无支持因果/统计断言、统计极性反转、粗化并列写成唯一排名、未评估模型上线结论等。
- 图表默认只保存在会话内存；只有点击保存时才写入本地并导出 PNG，分析过程不会自动堆积图表文件。

## 11. 商业 BI 看板及报告导出

- **声明式看板**：`bi/spec.py` 校验看板规格（指标、图表、筛选、粒度、字段映射、报告章节），使用固定指标注册表和明确语义版本。
- **冻结快照**：图表、KPI、同环比、贡献表与追溯信息均来自同一快照，保证看板与导出口径一致。
- **管理层摘要**：本地确定性模板（不调用模型），在报告结论页顶部给出 KPI 数值/增长率、关注要点和限制说明。
- **本地 PDF 导出**：Electron 主进程在隐藏窗口渲染无脚本 A4 HTML 并通过系统保存对话框写入 PDF；显式分页与表格/图表断页控制减少留白和截断。
- **可追溯**：报告包含指标定义、筛选范围、快照 ID、数据版本和追溯行。

## 12. 技术栈与项目目录

**技术栈**：Electron 45 · React 19 · TypeScript · Vite/electron-vite · Tailwind CSS · Plotly.js · Python 3.12 · FastAPI · LangGraph/LangChain · Pydantic · Polars · Pandas · SciPy · statsmodels · scikit-learn · Plotly · DuckDB/PyArrow · PyInstaller · PowerShell 发布脚本。

```text
repo/
├── backend/
│   ├── dataagent/            # FastAPI sidecar、LangGraph Agent、隐私、记忆、工具、BI
│   ├── tests/                # 242 项合成回归测试
│   ├── scripts/              # 离线 mock LLM 与图表预览辅助
│   ├── launcher.py
│   ├── pyproject.toml
│   └── uv.lock
├── desktop/
│   ├── src/main/             # Electron 主进程 + sidecar 生命周期 + PDF 保存
│   ├── src/preload/          # 安全 context bridge
│   ├── src/renderer/         # React 界面、记忆面板、BI、图表、i18n
│   ├── tests/                # 前端 BI 图表/用量测试（node:test）
│   ├── build/icon.ico        # 打包必需图标（已纳入版本管理）
│   ├── electron-builder.yml
│   └── package.json / package-lock.json
├── scripts/                  # 构建标识、打包、校验、发布、安装、回滚脚本
├── docs/                     # 截图与设计资源
├── evaluation/               # 早期合成评测工具与文档
├── showcase/                 # 合成运行展示
├── README.md / README.zh-CN.md
└── CHANGELOG.md
```

仓库卫生：本地数据（`storage/`）、虚拟环境、`node_modules`、构建输出、缓存、生成的 PyInstaller `.spec`、日志、发布 ZIP 和内部评审证据均已忽略，不进入版本库。

## 13. 安装、配置、运行和测试说明

**前置要求**：Windows 10/11（主要桌面目标），Python 3.12–3.13，[`uv`](https://docs.astral.sh/uv/)，Node.js 20+ 与 npm。

### 从源码运行

```powershell
git clone https://github.com/ZZZTY-z/Circle-DataAgent.git
cd Circle-DataAgent

# 后端
cd backend
uv sync --python 3.12
# 可选模型配置：新建 backend/.env（切勿提交）
#   DATAAGENT_LLM_BASE_URL=https://api.deepseek.com/v1
#   DATAAGENT_LLM_API_KEY=your-key
#   DATAAGENT_LLM_MODEL=deepseek-chat
uv run python -m dataagent.sidecar     # http://127.0.0.1:8787

# 桌面端（另开终端）
cd ..\desktop
npm ci
npm run dev
```

不配置 API Key 时桌面可离线启动：本地工具、BI 引擎与报告可用，聊天模型相关功能提示“未配置模型”。

### 测试与生产构建

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -q          # 242 passed（R14 验证）

cd ..\desktop
npm run typecheck
npm run test:bi                                  # 15 passed
npm run build
```

### 打包与发布脚本（Windows）

脚本从仓库位置推导路径，不硬编码个人电脑绝对路径：

```powershell
# 构建标识 + PyInstaller sidecar + 前端构建 + 便携 ZIP + 校验
powershell -ExecutionPolicy Bypass -File scripts\release.ps1

# 自定义运行目录（默认：<项目上级目录>\app）
powershell -ExecutionPolicy Bypass -File scripts\install-local.ps1 -ZipPath <zip> -AppDir <目标app目录>

# 校验发布 ZIP（自动化环境无法正常 GUI 冒烟时用 -SkipGuiSmoke）
powershell -ExecutionPolicy Bypass -File scripts\verify-release.ps1 -ZipPath <zip>

# 回滚到最近 backups\app-* 备份
powershell -ExecutionPolicy Bypass -File scripts\rollback.ps1 [-AppDir <目标app目录>]
```

`release.ps1` 支持 `-SkipTests`、`-SkipBuild`、`-SkipInstall`、`-SkipGuiSmoke` 和 `-AppDir`；`install-local.ps1` 会校验 ZIP/sidecar 版本与构建标识、备份旧 app、失败回滚、更新桌面 `Circle-DataAgent.lnk` 并清理旧桌面 ZIP。也可用环境变量 `DATAAGENT_APP_DIR` 配置正式 app 目录。打包依赖 `desktop/build/icon.ico`（已纳入仓库）。

## 14. 当前限制及未来规划

- **真实模型验证**：CI/验收不调用真实付费模型；语义绑定、提示遵循与选项质量由确定性/脚本化测试和离线探针验证，具体线上模型表现可能不同。
- **桌面 GUI 自动化**：已验证 Electron 启动/健康、构建标识、示例数据加载、项目记忆面板；完整的点击式流程（包括系统另存 PDF 对话框）仍需人工或后续更完整的桌面自动化。自动化 shell 的 Chromium 沙箱启动可能受运行环境影响，正式桌面双击启动建议用户确认。
- **Token 结果口径**：E7 为离线 `tiktoken` 代理基准，不是供应商账单；真实费用未知。
- **数据加工**：尚未单独提供 `split_dataset`（可用条件子集+补集实现）；多表关联目前仅 left/inner 且要求右表键唯一。
- **BI**：看板规格受固定指标注册表约束；自定义指标/云共享按设计不支持。
- **记忆过滤**：建议/选项过滤基于确定性任务类型与关键词/已完成状态，隐晦同义表述可能漏过滤。
- **仓库不含发布二进制**：便携包由发布脚本生成，暂不发布 GitHub Release。

**下一轮优先改进**：验证正常交互桌面启动与完整原生 PDF 流程；用结构化动作 ID 增强选项记忆过滤；补齐拆分工具有关能力与 join 语义；在受控预算/授权环境开展真实模型评估；完善代码签名与升级发布流程。
