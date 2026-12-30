# Changelog

All notable changes to Circle DataAgent are documented here. Version numbers follow the desktop/backend release metadata.

## [0.2.1] - 2026-12-30

### Added
- **Default-L0 local compute**: `L0_LOCAL_TOOLS` (22 local processing/plot/export tools) and `local_only_receipt` so filtering, cleaning, transformation, aggregation, charting and local export work at the default L0 privacy tier while the model receives only structural receipts (counts, ids, column names — no values/statistics).
- **Unified project-memory choice filtering**: `ProjectMemoryStore.filter_choice_options` filters model-proposed `offer_choices` against completed health checks, completed cleaning and user decisions such as “keep outliers” (in addition to automatic fallback suggestion filtering).
- **Source-fingerprint build identity**: `scripts/write-build-info.ps1` adds a deterministic source-content fingerprint to `build_id` and `source_fingerprint`; health, desktop app info, UI sidebar and packaging checks share the same identity.
- **Release workflow scripts**: `scripts/release.ps1`, `verify-release.ps1`, `install-local.ps1`, `rollback.ps1` with version/build identity checks, ZIP verification, sidecar health smoke, backup/install/rollback, desktop shortcut update, configurable runtime directory (`-AppDir` / `DATAAGENT_APP_DIR`) and release retention.
- **Documentation**: refreshed English/Chinese README with architecture and workflow Mermaid diagrams, screenshots, privacy matrix, token results and usage/limitations; this CHANGELOG.

### Changed
- Release/install scripts no longer assume a machine-specific path; application directory defaults to `<project-root>/app` and can be customized.
- `.gitignore` covers generated PyInstaller specs, caches and test temp dirs while tracking the required `desktop/build/icon.ico` packaging asset.
- Backend package metadata updated to 0.2.1.

### Fixed
- R14 privacy boundary: local compute no longer blocked at L0, without exposing data values/statistics to the model or enabling free SQL.
- Memory consistency for AI-proposed next-step options.
- Reproducible source patches: JSON/script/new-file changes and line endings are preserved; applying the generated patch to the clean baseline reproduces every source file by SHA-256.
- Verified synthetic API acceptance 24/24, backend 242 tests, frontend typecheck/BI tests, E7 token benchmark (cl100k -45.78% / o200k -43.13% vs archived baseline; offline tiktoken proxy, not provider billing).

### Known limitations
- Normal interactive Windows sandboxed launch was not verified in the headless automation environment (both old/new builds exited under the automation job; verification used isolated sidecar + optional automation flag). No insecure flags are added to production shortcuts.
- Real-model conversations and native system save-PDF dialogs are not covered by automated tests.
- No dedicated split tool (filtered subset + complement can express splits); joins support left/inner with right-key uniqueness validation.

## [0.2.0] - 2026-12-30

### Added
- **Interactive BI**: declarative dashboard spec/validation, frozen snapshots, KPI/MoM/YoY comparisons, trend/contribution charts, metric registry/definitions, trace tables, deterministic management summary and local A4 PDF report rendering with reduced whitespace.
- **Project memory**: local scrubbed goals/tasks/results/decisions with dataset versioning, inheritance to derived datasets, stale-result marking, memory API and desktop “Project memory” progress panel; user “keep outliers/all rows” decisions override default cleaning removal.
- **Controlled data preparation**: `filter_rows`, `select_columns`, `rename_columns`, `sort_rows`, `compute_column`, `cast_types`, `bin_column`, `join_datasets`, `pivot_table`, `export_dataset`; source datasets immutable; duplicate filter reuse, duplicate right-join key rejection and rollback on failure.
- **Analysis guidance**: complex analyses explain progress/findings/impact/limitations/recommendation reason before showing 2–4 choices; simple factual questions get direct answers; choices are held until the answer passes deterministic quality gates and are dropped on failure/safe-stop.
- **Consent & semantic profile**: L0–L4 standing/request consent flow, DPAPI credential storage, semantic profile panel with confirmed/inferred/unknown field meanings, clarification cards.
- **Token/runtime**: compact analysis tool surface, on-demand tool discovery, staged predictive tool binding, R12 runtime plans/contracts, scoped result reuse/cache and compact prompts.
- **Quality gates**: R12 contract and R5/R6 fixes for primary-vs-reference metric binding, field-scoped negative codes, statistical polarity/evidence binding, coarsened ranking/ties, model evaluation boundaries and OLS residual diagnostics.

### Changed
- Charts default to in-memory session artifacts and are persisted/exported only when the user explicitly saves them.
- Desktop sidebar shows version/build identity; Electron preload exposes app info; packaged sidecar health includes build/version metadata.
- Cleaned/copy datasets retain original plus latest managed copy; superseded copies and caches are pruned.

### Fixed
- Missing-value overview uses a fixed 0–100% axis with explicit percentage labels.
- Repeated clean no longer progressively shrinks legitimate rows.
- Empty CV arrays no longer count as evaluated model performance.

## [0.1.1] - 2026-12-15

### Added
- Initial public repository snapshot: local-first Electron + FastAPI analysis agent, CSV/Excel/database import, profiling and suggestions, cleaning copies, descriptive statistics, hypothesis tests, regression/ML tools, Plotly chart framework, privacy levels (L0–L2/L3–L4 consent foundations), audit/trace, evaluation scenarios and showcase artifacts.
- Core dataset store, sidecar API, React desktop shell, i18n (Chinese/English), packaging scripts and synthetic tests.
