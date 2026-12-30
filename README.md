# Circle DataAgent

[中文文档](README.zh-CN.md) · **Version 0.2.1** · Local-first desktop AI data analysis agent

Circle DataAgent is a local-first desktop application for business analysts and non-specialist users who want professional analysis without handing raw datasets to a cloud service. It combines an Electron/React desktop UI, a Python FastAPI/LangGraph analysis engine, local Polars/Pandas computation, and an interactive BI workspace.

The product has one main analysis agent at runtime. A multi-agent review workflow (product, privacy, token-efficiency, red-team and release roles) is used only during development and verification, not inside the shipped application.

> **Evidence boundary:** all tests, benchmarks and screenshots were produced with synthetic data and isolated temporary storage. No real customer data or paid model API was used. Token figures are offline `tiktoken` proxy counts, not provider billing.

## 1. Highlights

- **Local computation first** – filtering, cleaning, joins, pivots, statistics, ML, charts and exports run locally; raw rows stay on the user's machine.
- **Explicit privacy boundaries** – L0–L4 field/value disclosure tiers, per-request user consent, hard-protected fields, small-cell suppression, alias maps, audit trail and DPAPI-protected credentials.
- **L0 is usable, not just read-only** – local processing and plotting are allowed at the default L0 tier, while the model receives only a structural receipt (counts, dataset ids, column names), never data values or statistics.
- **Project memory and continuity** – goals, completed tasks, user decisions (for example “keep outlier rows”), result references and dataset versions persist locally; AI-proposed choices and automatic suggestions are both filtered against memory.
- **Controlled data preparation** – creates new derived datasets via `DatasetStore.derive()` instead of mutating sources, with rule lineage, duplicate-request reuse, rollback and duplicate-key checks for joins.
- **BI dashboards and reports** – declarative dashboard specs, frozen snapshots, consistent metric definitions, deterministic management summary and local A4 PDF report generation.
- **Token-aware agent runtime** – compact tool surfaces, staged tool binding, context reduction, result reuse and cache scoping; the R14 offline E7 benchmark reduces input proxy tokens by **45.78% (cl100k)** and **43.13% (o200k)** versus the archived baseline.
- **Versioned desktop delivery** – build identity includes a source-content fingerprint; reproducible release, verification, installation and rollback scripts are included.

## 2. Product Screens and Capabilities

Synthetic demo data and isolated storage were used for all captures.

| Home / dataset workspace | Demo analysis loaded | Project memory panel |
|---|---|---|
| ![Home](docs/screenshots/app-home.png) | ![Demo workspace](docs/screenshots/app-demo.png) | ![Project memory](docs/screenshots/project-memory.png) |

Implemented product areas:

- **Data import**: CSV/TSV/TXT, Excel workbooks, Parquet, JSON/JSONL, local database queries and a synthetic demo dataset.
- **Data health**: profile, quality score, missingness/duplicate/outlier findings, cleaning report and quality deltas.
- **Analysis**: describe/aggregate, group comparison, correlation/relationship tests, time drift, distribution fit, bootstrap CIs, OLS/regularized/tree/forest/MLP models, clustering, time-series and model comparison.
- **Visualisation**: interactive Plotly charts, residual/ROC/PR/feature-importance diagnostics; charts stay in session memory until the user saves/exports them.
- **BI workspace**: draft dashboards, KPI/filters/comparison previews, snapshots, trend/contribution charts, traceable metric definitions and PDF report export.
- **Project memory**: goals, completed tasks, user decisions, result references, staleness after version changes, edit/delete/clear and memory-filtered next-step options.
- **Data preparation**: row filters and saved subsets, column selection/drop/rename, sorting, computed fields, type casts, binning, joins, pivots and local CSV/XLSX export.

## 3. System Architecture

```mermaid
flowchart LR
    subgraph Desktop["Electron Desktop (React + TypeScript)"]
        UI["Chat / Choice cards"]
        MemoryUI["Project memory & progress panel"]
        BI["BI workspace & report preview"]
        Preload["Preload bridge (appInfo / backend / PDF save)"]
    end

    subgraph Sidecar["Local Python Sidecar (FastAPI)"]
        API["REST / SSE API"]
        Agent["LangGraph analysis agent"]
        R12["R12 runtime: plans, contracts, quality gates, reuse cache"]
        Privacy["Privacy broker + consent manager"]
        Tools["Tool registry (data / stats / ML / charts / transform / meta)"]
        Memory["Project memory store"]
        BIEngine["BI service: spec, engine, snapshots, report renderer"]
        Store["DatasetStore (Polars/Pandas + metadata + lineage)"]
        Audit["Audit log + traces"]
        Vault["DPAPI credential vault + local settings"]
    end

    subgraph Local["Local resources"]
        Data["Local datasets & artifacts"]
        Model["Optional OpenAI-compatible LLM endpoint (external, controlled egress)"]
    end

    Desktop <-->|"localhost token-protected API"| API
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
    Agent -->|"sanitized summaries / structural receipts only"| Model
    Tools --> Data
    Privacy --> Data
```

Key modules:

| Path | Responsibility |
|---|---|
| `backend/dataagent/sidecar.py` | FastAPI entry, SSE chat stream, dataset/BI/consent/memory APIs |
| `backend/dataagent/agent/` | LangGraph graph, R12 runtime/contracts/claims/quality gates, prompts, LLM wrapper |
| `backend/dataagent/tools/` | Controlled tool registry and implementations (data, stats, models, charts, transforms, consent, choices) |
| `backend/dataagent/privacy.py`, `consent.py`, `levels.py` | Privacy broker, alias maps, consent grants/denials, L0–L4 levels |
| `backend/dataagent/memory.py` | Local project memory, decision capture, inheritance, suggestion/choice filtering |
| `backend/dataagent/store.py` | Dataset ingestion, versioning, lineage, derived datasets, copy retention |
| `backend/dataagent/bi/` | Declarative BI spec/engine, snapshots, deterministic report and PDF HTML |
| `backend/dataagent/semantic_profile.py`, `profiling.py` | Semantic field profile with confirmed/inferred status and dataset profile/digest |
| `desktop/src/main/`, `preload/` | Electron lifecycle, sidecar spawning, build identity, local PDF save |
| `desktop/src/renderer/` | React UI, chat/choices, sidebar, memory panel, BI workspace/report dialog, i18n |
| `scripts/` | Build identity, PyInstaller sidecar, packaging, release, verify, install and rollback scripts |

## 4. AI Agent Workflow

```mermaid
flowchart TD
    A["User question / selected next-step option"] --> B["Task classification + contract preflight"]
    B --> C{"Clarification needed?"}
    C -- Yes --> C1["Show concise clarification; no tool execution"]
    C -- No --> D["Bind allowed tools for this level/request"]
    D --> E["Model plans + calls bounded local tools"]
    E --> F["Privacy broker sanitizes tool output"]
    F --> G["R12 observe: evidence, plan steps, memory, dedup/reuse cache"]
    G --> H{"More tool rounds needed?"}
    H -- Yes --> E
    H -- No --> I["Draft answer"]
    I --> J["Deterministic quality gate: numbers, citations, statistical polarity, ranking, models, charts"]
    J --> K{"Passed?"}
    K -- No --> L["Repair loop using structured gate feedback"]
    L --> M{"Within repair budget?"}
    M -- Yes --> E
    M -- No --> N["Safe stop / refusal, no unsupported answer shown"]
    K -- Yes --> O["Emit final answer"]
    O --> P["Emit memory-filtered choices only after the validated body"]
```

- **Plans are not decorations** – task contracts and the quality gate check that cited values, tools, artifacts and statistical conclusions correspond to real local results from the current run.
- **Mode-vs-message boundary** – the model can propose tools, summaries and choices, but execution permissions, privacy filters and final answer acceptance are enforced by host code.
- **No fabricated completion** – a missing tool/artifact or failed tool leads to a limitation or safe stop, not a substitute claim.

## 5. Local Computation and Model Collaboration

- The model receives a compact dataset card/digest, confirmed semantic fields and sanitized tool summaries; raw small-sample rows are never sent by default.
- Heavy computations run locally in Python: Polars/Pandas transformations, SciPy/statsmodels/sklearn statistics and ML, Plotly figure generation and snapshot calculation.
- Tool outputs are sanitized by `PrivacyBroker`: value-label aliases, L1 precision coarsening, L2 allowed aggregates, suppressed small groups (`min_cell >= 5`) and hard-protected field blocking.
- **Local processing vs model disclosure**: at L0 the model can invoke permitted local compute/plot/export tools, but the tool result returned to the model is reduced to a structural receipt (`local_only: true`, counts/ids/column names). Detailed tables/charts remain visible only in the local UI; local API responses are for the local desktop client.
- The model endpoint is optionally configured (OpenAI-compatible); no request is sent when no external endpoint is configured, and offline mode works for local tools, BI and reports.

## 6. Privacy Protection and Tiered Authorization

| Standing level | Model-visible data | Local capabilities |
|---|---|---|
| **L0 (default)** | Structure/metadata only; local tool calls return structural receipts without values/statistics | Structure tools + 22 local processing/plotting/export tools + aggregate (receipt only) |
| **L1** | Controlled aggregate statistics with value aliases / precision coarsening | Local analysis, charts, models and BI |
| **L2** | More precise statistical summaries under existing scoping rules | Same local tools; used for fuller analysis |
| **L3 / L4** | Never standing defaults; per-request user grant only | Minimal field/row disclosure after explicit approval |

Safety mechanisms retained from earlier rounds:

- Server-side tool binding per model request (`bound_tool_names` ∩ `effective_tool_names`) and per-run budgets.
- `sql_query` permanently blocked from model dispatch (free-form SQL can probe raw values).
- Consent requests require explicit preview approval; denials/timeouts are respected and not repeatedly re-requested.
- Credentials encrypted with Windows DPAPI; audit log hash chain; traces; cache keys scoped by principal/dataset version/profile/authorization; derivation rebuilds aliases and invalidates stale results.
- Hard-protected fields (secrets/payment credentials) are never disclosed; PII fields require explicit consent path.

## 7. Token Efficiency and Experimental Results

The runtime reduces prompt overhead by:

- compact default analysis tool surfaces and on-demand `discover_tools` groups;
- staged predictive-model tool binding (`12 → 26 → 26 → 4` tools during a model flow);
- compact system prompts and context projection instead of repeated legacy policy blocks;
- sanitized tool schema reuse, scoped result cache and deduplicated repeated tool calls;
- project memory injected only when non-empty, as short structured text (never the full conversation or raw data).

**R14 E7 heterogeneous offline benchmark** (6 rounds: Q1/Q2/T/M/C/R, 17 requests, scripted model, real local tool gateway):

| Tokenizer proxy | Archived R11 baseline | Paired baseline (R14) | R14 final | vs archived | vs paired |
|---|---:|---:|---:|---:|---:|
| cl100k_base | 158,588 | 166,875 | **85,994** | **-45.78%** | **-48.47%** |
| o200k_base | 137,762 | 145,378 | **78,350** | **-43.13%** | **-46.11%** |

All six rounds reached `runtime.quality.final_status = passed` with the same call counts as baseline. These are offline `tiktoken` proxy measurements on synthetic workloads, **not real API bills**; real provider cost is not measured.

## 8. Data Cleaning, Preparation and Derived Datasets

- `quality_report` / `clean_data`: duplicate removal, bounded missing-value handling, constant/high-missing columns, outlier treatment with explicit rules (`iqr`, `zscore`, `quantile`) and quality-before/after reporting.
- Every modifying operation produces a **new** derived dataset; the source dataset remains unchanged and lineage is stored in metadata (`parent_id`, `derived_kind`, `derivation_rule`).
- `filter_rows`: up to 8 controlled conditions with `and/or`; operators `eq/ne/gt/gte/lt/lte/between/in/not_in/contains/startswith/endswith/is_null/not_null`; empty results are rejected; duplicate identical rules reuse the existing subset; rollback on failure.
- `select_columns`, `drop_columns`, `rename_columns`, `sort_rows`, `compute_column`, `cast_types`, `bin_column`, `pivot_table`.
- `join_datasets`: local dataset joins with right-key uniqueness validation (`many_to_one`) to prevent accidentally duplicating amounts.
- `export_dataset`: local CSV/XLSX files under the app's storage `exports` folder (no network).
- Copy retention: repeated clean/drop operations preserve the original and the newest managed copy, pruning superseded copies, derived files and artifacts.

## 9. Project Memory and Continuous Analysis

`ProjectMemoryStore` persists a small, scrubbed document per dataset:

- project goals; completed tasks (health check, clean, filter, join, etc.); result references (tool, evidence id, artifact ids, dataset version); explicit user decisions; lineage inheritance and stale-result markers.
- **Decisions are enforced locally**: if a user says “keep outlier/long-tail rows, do not delete”, `keep_outliers` is stored and both chat and direct local tool paths override a default `clean_data` outlier removal/clipping policy.
- **No repeated suggestions**: automatic proposals (`filter_suggestions`) and model-proposed `offer_choices` (`filter_choice_options`) both suppress already-completed health checks and cleaning/outlier-removal suggestions when the user kept those records.
- **Staleness**: derived datasets inherit applicable decisions/goals but mark old results stale; a changed dataset version marks previous result references stale, and the prompt instructs explanation/recompute.
- **User control**: the desktop memory panel shows current data summary, open profile issues, goals, completed tasks, decisions and result references; users can add/edit/delete/clear items and trigger an explicit recompute.
- Memory is isolated per dataset id/version; it is never a source of authority or a raw-data store.

## 10. Statistics, Machine Learning and Visualisation

Built-in local tools cover:

- descriptive statistics, quality/digest, group comparisons (t-test/Welch/Mann-Whitney/ANOVA/Kruskal-Wallis with effect sizes and post-hoc tests), correlation/association/relationship tests, time drift, distribution fit, bootstrap confidence intervals;
- OLS/regularised regression diagnostics, tree/forest/MLP models, clustering, time-series and model comparison with train/test/CV reporting and leakage/limitation checks;
- 30+ chart tools (histogram, box, scatter, line, ECDF, QQ, residual, ROC, PR, calibration, learning curve, PDP, permutation importance, etc.) rendered locally with Plotly;
- deterministic quality gates that prevent fabricated numbers, unsupported causal/statistical claims, reversed significance polarity, coarsened unique rankings and unevaluated model claims.

Charts are displayed in the session memory and only written to disk when the user explicitly saves them (PNG export) — analysis never silently litters the disk.

## 11. Business BI Dashboards and Reports

- **Declarative dashboards**: `bi/spec.py` validates dashboard specs (metrics, charts, filters, grain, field map, report sections) with a fixed metric registry and explicit semantics version.
- **Frozen snapshots**: charts, KPIs, comparisons (MoM/YoY), contribution tables and traces are computed from the same snapshot so the dashboard and exported report agree.
- **Management summary**: deterministic local template (no model call) summarises KPIs with growth, highlights and limitations at the top of the report page.
- **Local PDF export**: Electron main process renders a script-free A4 HTML report in a hidden window and uses the native save dialog; the report uses explicit page sheets and CSS page-break/table wrapping rules.
- **Traceability**: report sections include metric definitions, filter scope, snapshot id, data version and trace rows.

## 12. Tech Stack and Repository Layout

**Stack:** Electron 45 · React 19 · TypeScript · Vite/electron-vite · Tailwind CSS · Plotly.js · Python 3.12 · FastAPI · LangGraph/LangChain · Pydantic · Polars · Pandas · SciPy · statsmodels · scikit-learn · Plotly · DuckDB/PyArrow · PyInstaller · PowerShell release scripts.

```text
repo/
├── backend/
│   ├── dataagent/            # FastAPI sidecar, LangGraph agent, privacy, memory, tools, BI
│   ├── tests/                # 242 synthetic regression tests
│   ├── scripts/              # offline mock LLM + chart preview helper
│   ├── launcher.py
│   ├── pyproject.toml
│   └── uv.lock
├── desktop/
│   ├── src/main/             # Electron main process + sidecar lifecycle + PDF save
│   ├── src/preload/          # secure context bridge
│   ├── src/renderer/         # React UI, memory panel, BI workspace, charts, i18n
│   ├── tests/                # frontend BI chart/usage tests (node:test)
│   ├── build/icon.ico        # required packaging icon (tracked)
│   ├── electron-builder.yml
│   └── package.json / package-lock.json
├── scripts/                  # identity, build, package, verify, release, install, rollback
├── docs/                     # screenshots and design assets
├── evaluation/               # earlier synthetic evaluation harness/docs
├── showcase/                 # synthetic run showcase
├── README.md / README.zh-CN.md
└── CHANGELOG.md
```

Repository hygiene: local data (`storage/`), virtualenvs, `node_modules`, build outputs, caches, generated PyInstaller specs, logs, release ZIPs and internal review evidence are ignored and not committed.

## 13. Installation, Configuration, Running and Testing

**Prerequisites:** Windows 10/11 (primary desktop target), Python 3.12–3.13, [`uv`](https://docs.astral.sh/uv/), Node.js 20+ and npm.

### From source

```powershell
git clone https://github.com/ZZZTY-z/Circle-DataAgent.git
cd Circle-DataAgent

# Backend
cd backend
uv sync --python 3.12
# optional model config: create backend/.env (never commit it)
#   DATAAGENT_LLM_BASE_URL=https://api.deepseek.com/v1
#   DATAAGENT_LLM_API_KEY=your-key
#   DATAAGENT_LLM_MODEL=deepseek-chat
uv run python -m dataagent.sidecar     # http://127.0.0.1:8787

# Desktop (separate terminal)
cd ..\desktop
npm ci
npm run dev
```

Without an API key the desktop starts in offline-capable mode: local tools, BI engines and reports work, while model-chat features report “no model configured”.

### Tests and production build

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -q          # 242 passed (R14 verification)

cd ..\desktop
npm run typecheck
npm run test:bi                                  # 15 passed
npm run build
```

### Packaging and release scripts (Windows)

Scripts derive paths from the repository location; no personal machine paths are hard-coded.

```powershell
# Build identity + PyInstaller sidecar + frontend build + portable ZIP + verification
powershell -ExecutionPolicy Bypass -File scripts\release.ps1

# Custom runtime directory (default: <project-root>\app)
powershell -ExecutionPolicy Bypass -File scripts\install-local.ps1 -ZipPath <zip> -AppDir <target-app-dir>

# Verify a release ZIP (add -SkipGuiSmoke only in automation environments)
powershell -ExecutionPolicy Bypass -File scripts\verify-release.ps1 -ZipPath <zip>

# Roll back to the newest backups\app-* backup
powershell -ExecutionPolicy Bypass -File scripts\rollback.ps1 [-AppDir <target-app-dir>]
```

`release.ps1` supports `-SkipTests`, `-SkipBuild`, `-SkipInstall`, `-SkipGuiSmoke` and `-AppDir`; `install-local.ps1` backs up the previous app, verifies the ZIP/sidecar build identity, swaps atomically, updates the desktop `Circle-DataAgent.lnk`, and removes older desktop ZIPs. `DATAAGENT_APP_DIR` can also configure the runtime app directory. Packaging requires `desktop/build/icon.ico` (tracked in this repository).

## 14. Current Limitations and Roadmap

- **Real-model verification**: no paid/real model API is called in CI/verification; semantic binding, prompt-following and choice quality are verified via deterministic/scripted tests and offline probes. Results with a particular online model may differ.
- **Desktop GUI automation**: launch/health, build identity, demo load and project-memory panel are verified in Electron; full click-through flows including native save-PDF dialogs remain manual/limited automation. Chromium sandbox launch in headless automation shells may require an environment-specific workaround; normal interactive desktop startup should be confirmed by the user.
- **Token numbers**: E7 results are offline `tiktoken` proxy measurements on synthetic workloads, not provider bills; real provider cost is unknown.
- **Data preparation**: dedicated `split_dataset` is not implemented (use filtered subset plus complement); joins support local datasets with left/inner semantics and right-key uniqueness validation.
- **BI**: dashboard spec coverage is intentionally bounded by the fixed metric registry; ad-hoc custom metrics/cloud sharing are out of scope by design.
- **Memory filtering**: choice/suggestion suppression uses deterministic task/keyword rules and completed-task state; highly implicit paraphrases may still slip through.
- **No published binaries in this repository**: portable builds are produced by the release scripts; GitHub Releases are intentionally not published yet.

**Next priorities:** verify normal interactive Windows startup and full native PDF workflow; add structured action-id based memory filtering; add dedicated split/export/join coverage; expand real-model evaluation in a consented, budgeted test environment; improve packaged signing/update flow.
