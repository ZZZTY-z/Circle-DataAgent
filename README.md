# Circle-DataAgent

**A local-first AI data-analysis agent for people who cannot upload their data.** Raw rows and PII values stay on your machine; the model sees schema summaries, aggregate statistics and model metrics — and every payload that leaves the machine is logged in a hash-chained audit trail.

`Circle-DataAgent` is a research-grade Windows desktop application: an Electron + React UI talking to a local FastAPI sidecar that runs a LangGraph tool loop (62 local analysis tools over pandas / DuckDB / SciPy / statsmodels / scikit-learn) against a local CSV, Excel, Parquet, JSON or SQLite file. The LLM can be any OpenAI-compatible endpoint — DeepSeek, OpenAI, Kimi, Qwen, or a local Ollama model for a fully offline setup.

![UI preview](docs/ui-preview.png)

> Screenshot from an earlier build (it shows “55 local tools”); the current tool catalog has 62. The app name inside the UI is “DataAgent”; the project is Circle-DataAgent.

## Contents

- [Why this exists](#why-this-exists)
- [How the agent works](#how-the-agent-works)
- [Privacy and audit boundary](#privacy-and-audit-boundary)
- [Analysis capabilities](#analysis-capabilities)
- [Quick start](#quick-start)
- [Using it](#using-it)
- [Evaluation](#evaluation)
- [Showcase: one real run](#showcase-one-real-run)
- [Repository layout](#repository-layout)
- [Development](#development)
- [Known limitations](#known-limitations)
- [Responsible use](#responsible-use)

## Why this exists

Uploading a customer table to a cloud LLM is expensive, often disallowed, and hard to defend in a privacy review. Circle-DataAgent inverts the flow:

- **Data, computation, charts and artifacts stay local.** The model never receives rows; it receives a compact dataset digest, tool results that are aggregates/statistics/metrics, and chart specifications. Charts are rendered locally by Plotly.
- **The model still does the thinking** — choosing which questions to ask, which tests to run, what the numbers mean, and what to recommend — through a bounded tool-calling loop.
- **The boundary is machine-checkable.** Outbound tool payloads are sanitised and audited; the audit log is hash-chained; trace records are hashed; the model’s system prompt is fingerprinted per call by SHA-256.

This is a prototype built and hardened through a multi-round review → fix → re-verify process (see [evaluation/](evaluation/)). It is not a compliance product.

## How the agent works

```
┌────────────────────────────── local machine ──────────────────────────────┐
│  Electron + React UI (desktop/)                                            │
│        │ local HTTP + SSE (127.0.0.1, per-launch random token)            │
│        ▼                                                                   │
│  FastAPI sidecar (backend/dataagent/sidecar.py)                            │
│        ├─ SQLite/JSON dataset store · DuckDB/pandas execution             │
│        ├─ profiling + suggestions (local rule engine + statistical tests)  │
│        └─ LangGraph agent loop (agent/graph.py)                            │
│               agent ⇄ tools (tools/*.py, 62 tools)                        │
│               PrivacyBroker → digest, alias map, sanitising, audit         │
│               AuditLog (hash chain) · TraceStore (hashed) · artifacts      │
└───────────────────────────────────┬───────────────────────────────────────┘
                                    │ only: system prompt with digest,
                                    │ tool results (aggregates / stats / metrics),
                                    │ user question
                                    ▼
                         OpenAI-compatible LLM endpoint
```

One turn of the loop:

1. **Import** a local file (path-based import, workbook sheets, database URL) or click “sample data” (1,800-row synthetic sales table).
2. **Profile locally**: column types, roles, missingness, PII heuristics, distributions, correlations, associations, interaction scans, quality score, target/time candidates. The UI shows suggestions.
3. **Build a level-aware digest** (see below) and a system prompt with analysis discipline rules, then call the LLM with `bind_tools(...)` — tools are filtered by privacy level.
4. **Execute tool calls locally**; sanitise results through the `PrivacyBroker`; write trace + audit records; feed results back.
5. **Repeat** within a budget (`max_steps=16`, `max_tool_calls=18`; the remaining budget is injected into every tool result and into the prompt).
6. **Finish** with a structured answer: domain & confidence, data quality & valid sample, key findings, limitations, executable recommendations, and 3 `offer_choices` next steps.

Safety/quality behaviours are encoded in the prompt and the tools: placeholder/out-of-range values must be excluded from means/correlations/models (with valid `n` reported separately); structural missingness is explained before imputation; leakage/post-hoc fields must be identified and excluded; date columns trigger `time_drift` and time-based validation; imbalanced classification must report positive rate, AUC/AP, per-class precision/recall and a baseline; heavy-tailed numeric columns are described with robust statistics; derived/identity columns must be verified; budgets and unexecuted steps must be reported honestly.

### Privacy levels

The level is set in Settings and applies to the digest, the tool catalog and result sanitisation.

| Level | What the model can receive | Tool surface |
|---|---|---|
| `schema` | Structure only: row/column counts, column names (PII aliased), types, roles, time column, target candidates. No statistics, top values or issues. | Only `describe_dataset`, `describe_column`, `quality_report`, `preview_rows`, `offer_choices` |
| `aggregate` *(default)* | Schema + missingness, numeric summary stats (incl. robust IQR/p5/p95/MAD), anonymised top categories (suppressed below `min_cell=5`), correlations/associations/interactions, quality issues, aggregate tool results | 62 tools |
| `strict` | All column names aliased, numeric values coarsened to 2 significant digits, dataset name masked, no top category values, issues reduced to code/severity, strict string scrubbing | 62 tools |

## Privacy and audit boundary

**What stays local:** raw dataset files, row-level values, cleaned copies, charts/HTML artifacts, traces, audit logs, notebooks, and the full local profile. The desktop app stores data under `%LOCALAPPDATA%\DataAgent` by default.

**What can leave the machine (to the configured LLM endpoint):**

- the system prompt + **dataset digest** (schema, summary statistics, anonymised top categories, correlations, quality issues);
- the user’s question and conversation history;
- **sanitised tool results** — aggregate tables (group counts/means/rates, grouped values), statistical tests, model metrics, chart numbers, and tool error messages;
- names of columns, features and aggregated group labels (e.g. *华东*, *美团*), because they are needed to reason about the results. Small cells (`n < 5`) are suppressed; PII columns are redacted/aliased.

**Protections in the code**

- **PII handling**: heuristic detection (name/phone/ID/bank/email/address/avatar URL/nickname-like fields). In every level, PII columns are aliased (`f1…fn`) on the wire and their values are redacted from descriptions and aggregate results; high-cardinality categorical values are anonymised to `c1…`; small counts are dropped.
- **Row-level SQL gate**: `sql_query` only accepts `SELECT`/`WITH`/`DESCRIBE`/`SHOW`; `OFFSET` paging is blocked; non-aggregate detail queries are blocked; PII columns cannot be used outside aggregate contexts; high-cardinality columns cannot be used for row filtering/grouping (numeric range filters and numeric groups are allowed); `LIMIT` is capped.
- **PII allow-list on analysis tools**: stats, modelling, chart and optimisation tools refuse `ensure_not_pii` columns; `preview_rows` returns column names and a note only.
- **Sanitising layer**: `PrivacyBroker` drops blocked keys, suppresses small-cell stats, rounds floats to 4 significant digits, scrubs phone/ID/bank/email/avatar patterns from strings (strict mode coarsens decimals), limits list lengths and nesting depth.
- **Hash-chained audit log** (`storage/audit/audit-YYYYMMDD.jsonl`): one record per tool call and one per LLM call. Records hold tool name, payload hash, row/value counters, `data_value_touched`, `pii_columns`, SQL hash, `result_sha256`, `args_sha256`, error code, privacy level, and for LLM calls `payload_sha256` / `digest_sha256` / prompt & user-message lengths and the executed-tool list. Every record has `prev_hash` and `record_hash`; `verify_audit_file()` verifies the chain. **Values and prompt text are not written to the audit log** — only hashes, counters and keys.
- **Hashed trace**: `storage/traces/<dataset>.jsonl` keeps arguments (for notebook replay) and summaries, plus `args_sha256`/`result_sha256`/row counters; the full result payload is not stored.
- **Local-only API**: sidecar binds `127.0.0.1`; in packaged mode the desktop app passes a per-launch random token (`x-dataagent-token`); CORS is restricted to the local app origin.
- **Charts never leave**: only the numbers behind a chart are sent; Plotly renders locally.

**What this does *not* guarantee — read before using on sensitive data**

- **Aggregate values do leave the machine.** Group means, rates, counts, top-category shares, correlations and model metrics are sent to your LLM provider. “Raw rows stay local” is the accurate claim; “no data leaves” is not.
- **Aggregate probing can narrow in on small groups.** `min_cell` suppression and the SQL gate reduce this, but a determined sequence of aggregate queries (or several sessions) can still approximate small-group values. There is no differential privacy.
- **PII detection is heuristic.** Free-text PII (e.g. customer names typed into a notes column), unusual column names, or values in non-obvious formats can be missed; conversely business names like store names may be flagged as PII and redacted (the showcase dataset does exactly that).
- **Local files are not encrypted.** Raw data, cleaned copies, traces, artifacts and audit logs live under the app data directory; protect the machine and its disk.
- **The provider sees the prompt and aggregates.** Whether that is acceptable depends on your provider agreement (DPA, retention, region). The audit chain proves local log integrity, not the provider’s handling.
- **Not a compliance certification** (GDPR, HIPAA, 等保, etc.). Treat the audit trail as evidence for your own review, not as a guarantee.

The showcase run demonstrates the mechanics end-to-end: 16 tool calls, 26 audit records, hash chain verified, zero row-level results, `data_value_touched` only on aggregate/group/summary payloads. See [`showcase/evidence.md`](showcase/evidence.md).

## Analysis capabilities

62 local tools, grouped by category (all schemas are sent to the model; see `backend/dataagent/tools/`):

| Category | Count | Tools |
|---|---|---|
| Data | 8 | `describe_dataset`, `describe_column`, `quality_report`, `preview_rows`, `clean_data`, `drop_columns`, `aggregate`, `sql_query` |
| Hypothesis / statistics | 11 | `compare_groups`, `test_relationship`, `correlation_matrix`, `distribution_fit`, `outlier_scan`, `two_way_anova`, `power_analysis`, `ab_test`, `vif_report`, `time_drift`, `bootstrap_ci` |
| Modelling | 8 | `fit_regression` (OLS / logistic / ridge / lasso), `train_tree`, `train_forest`, `train_mlp`, `train_timeseries`, `cluster`, `pca_analysis`, `compare_models` |
| Optimisation | 1 | `optimize_selection` |
| Meta | 1 | `offer_choices` |
| Charts (local render) | 33 | distribution, group, relationship, model-diagnostics and time-series charts (`plot_histogram`, `plot_box`, `plot_raincloud`, `plot_mean_ci`, `plot_scatter`, `plot_hexbin`, `plot_roc`, `plot_pr`, `plot_calibration`, `plot_learning_curve`, `plot_permutation_importance`, `plot_pdp`, `plot_residual`, `plot_qq`, `plot_acf_pacf`, `plot_decomposition`, `plot_missing`, `plot_sankey`, …) |

Highlights added through the review rounds:

- `time_drift` — per-period counts/rates/means, chi-square or Kruskal–Wallis, first-vs-last test, effect size, drift verdict, small-period suppression.
- `compare_models` — same-split comparison of classic models (logit/tree/forest or OLS/tree/forest) with AUC/AP/Brier/best-F1 or R²/RMSE/MAE, baselines and weak-discrimination warnings.
- `bootstrap_ci` — percentile bootstrap confidence intervals for means/medians, two-group differences, with `min_cell` suppression.
- `clean_data` — always writes a **new dataset** (a copy next to the source file when possible); reports per-action rules and evidence; optional outlier methods (`zscore`/`iqr`/`quantile`); original data is never modified.
- `sql_query` — read-only aggregate queries with a policy layer (row-level access blocked, PII restricted, high-cardinality restrictions, capped rows), actionable error messages.
- `offer_choices` — after each substantive section the agent proposes three concrete next steps rather than running unboundedly.

The UI also supports dataset suggestions (local rule engine + statistical pre-checks), chart rendering, table previews, PDF/Notebook export, audit/artifact views, Chinese/English UI.

## Quick start

**Prerequisites:** Windows 10/11, Python 3.12 + [uv](https://docs.astral.sh/uv/), Node.js 20+ (npm), git. Optional: an OpenAI-compatible LLM endpoint and key (or Ollama, or the bundled mock).

### 1. Backend (source)

```powershell
cd backend
uv sync --python 3.12
# configure the model: either in the app's Settings UI, or in backend/.env:
#   DATAAGENT_LLM_BASE_URL=https://api.deepseek.com/v1
#   DATAAGENT_LLM_API_KEY=sk-...
#   DATAAGENT_LLM_MODEL=deepseek-chat
uv run python -m dataagent.sidecar
```

The sidecar listens on `127.0.0.1:8787` by default (in source mode without a token; the desktop app passes a random token in packaged mode). Keep secrets out of version control.

### 2. Desktop UI

```powershell
cd desktop
npm install
npm run dev
```

If the Electron binary download is slow (common in mainland China):

```powershell
$env:ELECTRON_MIRROR="https://npmmirror.com/mirrors/electron/"
node node_modules/electron/install.js
```

Or run `scripts\dev.ps1` to start backend + Electron together.

### 3. Fully offline / no API key

- **Ollama**: start Ollama, set Base URL `http://127.0.0.1:11434/v1`, model e.g. `qwen2.5:14b`, any key.
- **Mock LLM** (verifies the chat → tools → chart → answer path without a key):

```powershell
cd backend
uv run python scripts/mock_llm.py      # terminal 1: OpenAI-compatible mock on 127.0.0.1:8899
$env:DATAAGENT_LLM_BASE_URL="http://127.0.0.1:8899/v1"; $env:DATAAGENT_LLM_API_KEY="mock"
uv run python -m dataagent.sidecar     # terminal 2
```

The first-launch “示例数据 / sample data” button creates a 1,800-row synthetic sales table (including the deliberately planted `地区 × 性别` interaction and two fake PII columns).

### 4. Packaged build (optional)

`scripts/build-sidecar.ps1` builds the PyInstaller sidecar; `scripts/package-app.ps1` builds the Electron app and portable ZIP under `desktop/release/`. Program and data are kept separate: app data lives under `%LOCALAPPDATA%\DataAgent`, so replacing the portable ZIP keeps datasets and settings. Unsigned builds may trigger SmartScreen; sign the binaries for distribution.

## Using it

1. **Import data**: left panel → choose a CSV/XLSX/Parquet/JSON file (or a workbook sheet), connect a SQLite/PostgreSQL/MySQL database via URL (read-only `SELECT`), or use sample data.
2. **Ask a question** in the composer, or click a suggestion card. The agent runs the tool loop and streams its reasoning summary, tool steps and final answer; charts render inline and land in the artifact panel.
3. **Privacy level**: Settings → 隐私级别 (`schema` / `aggregate` / `strict`). Lower levels reduce what leaves the machine and what tools are available.
4. **Audit**: the right panel shows outbound audit records (tool, keys, chars, tokens); artifacts and cleaned copies are listed per dataset.
5. **Clean data**: asking the agent to clean data creates a new dataset copy; the original is untouched.
6. **Export**: export a notebook that replays the session’s local tool calls with arguments and result summaries, or export the conversation as PDF.

**Local API (all `127.0.0.1`):** `GET /api/health`, `GET /api/tools`, `GET /api/datasets`, `POST /api/datasets/from-path`, `POST /api/datasets/from-db`, `POST /api/workbooks/from-path`, `GET /api/datasets/{id}/preview|profile|suggestions|artifacts|notebook`, `POST /api/chat` (SSE), `POST /api/datasets/{id}/run-tool`, `GET /api/audit`. When `DATAAGENT_TOKEN` is set, every `/api` request except `/api/health` must send `x-dataagent-token`.

## Evaluation

A seven-scenario benchmark on five synthetic datasets, scored 0/1/2 against a fixed rubric (82 points) plus eight qualitative dimensions. Full details, ground truth and verbatim answers: [`evaluation/`](evaluation/).

| Round | What changed | Score |
|---|---|---|
| 4 | Baseline (privacy/audit were not yet hardened; independent red-team adjudication) | 62/82 (75.6%) |
| 5 | Privacy levels, PII aliasing, schema-level tool filtering, SQL gate, hash-chained audit, digest logging, trace hashes | 69/82 (84.1%) |
| 6 | Prompt discipline + `time_drift` + imbalance/temporal modelling metrics + CV/time split + larger budget with visibility | **79/82 (96.3%)** |
| 7 | Tool-layer pass: robust stats/heavy-tail, outlier method choice, SQL policy tuning, `compare_models`, `bootstrap_ci`, Brier/calibration/threshold metrics, `_budget` in tool payloads | code + tests landed; **benchmark not re-run** |

Round-6 verification (from the isolated run storage): 152 audit records (57 digest + 95 tool), hash chain verified, 95 trace records aligned 1:1 with tool calls, `sql_query` returned only aggregate results (0–10 rows), row-level/high-cardinality probes blocked. Tests: **49 passing** (`pytest tests -q`).

**Caveats:** same-author scoring for rounds 5–6 (not blind); one run per scenario; one model (`deepseek-flash`); synthetic data with seeded traps; round 7 is unmeasured. Treat the numbers as directional evidence of analytic discipline, not a product quality certificate.

## Showcase: one real run

[`showcase/`](showcase/) holds one end-to-end run on a 17,898 × 19 synthetic food-delivery table (available in [`showcase/dataset/`](showcase/dataset/)): 16 tool calls, 98.5 s, 226,956 tokens, 2,639-character answer.

The short version of the answer: 16.4% of rows are unusable (0 = “not reviewed” placeholder; 19 out-of-range scores); on the valid sample (n=15,552) no observable order/user/store feature explains the score (group differences p≈0.5–0.8, ε²≈0; best regression R² = 0.033); the only strong signal is the same-source review count (ρ=0.631) which is excluded as post-hoc; time drift is statistically visible but immaterial (ε²=0.0024); the actionable lever is the 13% of orders that never produce a review, plus data-pipeline fixes.

Files: [trace + audit evidence](showcase/evidence.md), [tool timeline](showcase/tool-timeline.md), [verbatim answer](showcase/analysis-report.md), [raw JSONL evidence](showcase/evidence/).

## Repository layout

```
backend/
  dataagent/            FastAPI sidecar, agent loop, privacy/audit, profiling, 62 tools
    agent/              graph.py (LangGraph loop), prompts.py, llm.py, history
    tools/              data_tools, stats_tools, model_tools, advanced_tools,
                        explain_tools, chart_tools, optimization_tools, registry
  tests/                49 pytest tests (agent graph, smoke, workbooks, round5, round6)
  scripts/              mock_llm.py, preview_charts.py
  launcher.py, dataagent-sidecar.spec, pyproject.toml, uv.lock, .env.example
desktop/
  src/                  Electron main/preload + React renderer (components, i18n, charts)
  package.json, electron.vite.config.ts, electron-builder.yml, tsconfig.json
docs/                   UI preview and chart-theme images
scripts/                dev.ps1, build-sidecar.ps1, package-app.ps1, make_icon.py
showcase/               one end-to-end run: dataset, answer, tool timeline, audit/trace evidence
evaluation/             benchmark datasets, scenarios, rubric, runner, round-6 responses & verification
README.zh-CN.md         original Chinese overview (0.1.1 snapshot; superseded by this README)
```

## Development

```powershell
cd backend
uv sync --python 3.12
uv run python -m pytest tests -q       # 49 passed
uv run python scripts/mock_llm.py      # optional: local OpenAI-compatible mock
```

- Code layout and conventions follow the existing modules: tools are registered with `@tool(...)` and Pydantic params in `backend/dataagent/tools/`; wire payloads go through `PrivacyBroker.wire_payload`; every tool call is traced and audited in `agent/graph.py`.
- Benchmark re-run on the current code (after round 7):

```powershell
# requires backend/.venv and an LLM config in %LOCALAPPDATA%\DataAgent\settings.json
python evaluation/run_benchmark.py --out evaluation/runs
```

- The review/fix/re-verify loop that produced the privacy and analysis hardening ran as a multi-agent team (six preset-scoped reviewer/fixer roles, read-only material boundaries, default-deny tool surface). Its artifacts live in the development workspace; the public repo keeps the resulting code, tests, benchmark and evidence.

## Known limitations

- **Research prototype.** Optimised for a single analyst on a local machine; no multi-user auth, no server deployment, no horizontal scale. The sidecar holds datasets/traces in local files and a local store.
- **Model-dependent quality.** The benchmark uses one small model and synthetic traps; real data is messier. LLM variance across runs is not measured.
- **Privacy is boundary engineering, not anonymisation.** Aggregate values leave the machine; PII detection is heuristic; aggregate probing is only mitigated, not eliminated; local data is unencrypted.
- **SQL policy is conservative.** It blocks some legitimate queries (high-cardinality non-numeric grouping/filtering, non-aggregate previews) and forces the agent onto other tools; the error messages guide it, but round 6 saw policy over-blocking cost tool calls.
- **Charts render locally in the desktop app; model “sees” only numbers.** Some chart types (e.g. interaction plots) are approximations and not every chart has a numeric companion — the agent is expected to state that.
- **Round-7 changes are tested but not benchmarked**; the 96.3% score is from round-6 code. The static review loop also left some product-config items open (documented in the development workspace).
- **No license file yet** — add a `LICENSE` before redistribution. Datasets in `evaluation/` and `showcase/` are synthetic; the app name and code are the project’s own.

## Responsible use

- Do **not** rely on this prototype for decisions with legal, financial, medical or safety consequences. It is a decision-support analyst that can be wrong in method and interpretation; verify key numbers and methods independently.
- Use `schema`/`aggregate` with a provider you are contractually allowed to share aggregates with; review the audit log and your provider’s data-processing terms before sending anything derived from personal data.
- The synthetic evaluation datasets are free to use for testing; they contain no real people. If you add real data, do not commit it.
- PII heuristics will miss things. Review the PII column flags in the UI/digest before trusting a “safe” run, and prefer local/Ollama models for the most sensitive tables.

---

*Built with LangGraph, FastAPI, DuckDB, pandas, SciPy, statsmodels, scikit-learn, Playwright-free Plotly rendering, Electron, React 19, Tailwind v4.*
