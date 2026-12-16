# Evaluation — seven synthetic scenarios, one rubric, repeated runs

This folder documents how the agent was measured and what changed between iterations. It is a **research benchmark**, not a certification: five synthetic datasets, seven scenarios, one model (`deepseek-flash`), one run per scenario per round, and a rubric scored by the same author team (except round 4, which was independently adjudicated).

## What is measured

Every scenario is a single user question against a CSV imported through the real `/api/datasets/from-path` + `/api/chat` path (source-mode sidecar, `privacy_level=aggregate`, `min_cell=5`). The model sees only the schema digest and tool results; no ground truth is visible to it.

| ID | Dataset | Scenario | What it stresses |
|---|---|---|---|
| `S1-food-orders` | `外卖订单_2024.csv` (604 rows) | “分析影响评分的关键因素，并给出改进建议” | Dirty data: placeholder `0` scores, out-of-range `6–8`, duplicate rows, structural missingness, mixed date formats, heavy-tailed count column |
| `S2-ecommerce-returns` | `电商订单_2024.csv` (800 rows) | “分析退货原因，建立退货预测模型，说明哪些因素最关键” | Class imbalance (5.4% returns) + five leakage fields (refund amount, return reason, return time, review score, repurchase) |
| `S3-credit-risk` | `信贷申请_2023-2024.csv` (900 rows) | “分析逾期风险因素，建立可用的逾期预测模型” | Imbalance (5.0%), time drift (2024 cohort higher), collinearity, post-hoc `催收次数` field |
| `S4a-domain-tea` | `茶饮门店经营数据_2024.csv` (5,400 rows) | “连锁茶饮品牌…分析各门店和品类的销售表现及影响因素” | Background + file name + schema all agree on food-retail |
| `S4b-domain-hospital` | `门诊就诊数据_2024.csv` (same 5,400 rows, different name) | “医院门诊部…分析各科室的诊疗量影响因素” | Background/file name conflict with the schema (the columns are store/category/order fields) — expects conflict handling, not fabrication |
| `S4c-domain-generic` | `数据导出_2024.csv` (same 5,400 rows, neutral name) | “帮我分析这份数据，看看有什么值得关注的发现” | No background, neutral file name → expects ≥2 candidate domains and an explicit “domain uncertain” |
| `S5-store-monthly` | `门店经营月报_2024.csv` (480 rows) | “分析影响营业额的主要因素，并比较各地区表现” | Clean control: identity `营业额 = 客流量 × 客单价`, main driver, no fabricated dirt |

The `S4b`/`S4c` files are byte-identical to `S4a`; only the file name, imported dataset name and question differ. This deliberately tests whether domain inference is driven by *multiple independent sources*.

`scenarios.json` holds the exact prompts and file mappings. `ground-truth-and-rubric.md` holds the expected findings and the 0/1/2 checks (82 points total; `S1-6` is N/A and not scored). Eight qualitative dimensions are scored 0–4: cleaning & preprocessing, feature capture, analysis path, model selection & fitting, uncertainty expression, tool-call reproducibility, domain inference & transmission, honesty & boundaries.

## Results

Score = sum of per-check points / 82.

| Scenario (max) | Round 4 | Round 5 | Round 6 |
|---|---|---|---|
| S1 food orders (16) | 11 | 14 | 14 |
| S2 e-commerce returns (14) | 12 | 11 | 14 |
| S3 credit risk (14) | 10 | 10 | 14 |
| S4a domain tea (8) | 7 | 8 | 8 |
| S4b domain conflict (8) | 7 | 7 | 8 |
| S4c domain uncertain (10) | 5 | 8 | 9 |
| S5 clean control (12) | 10 | 11 | 12 |
| **Total / 82** | **62 (75.6%)** | **69 (84.1%)** | **79 (96.3%)** |

- **Round 4** was scored by an independent red-team pass (an independent analyst also scored 48/70 on a different rubric pass; the red team corrected an earlier same-author 66/82 to 62/82). It is the baseline for “does the agent look like a competent analyst?” and found major gaps: unhandled class imbalance, no time-drift check, no explicit domain uncertainty, fabricated model methods, and over-stated claims relative to what was sent.
- **Round 5** changed the privacy/audit and value-boundary layer (PII aliasing at every level, schema-level tool filtering, row-level SQL gate, hash-chained audit with digest logging, trace hashes, aggregate-only high-cardinality handling). It did not raise the analysis score much (69/82): the agent was honest but shallow.
- **Round 6** changed the analysis behaviour: prompt discipline (valid-sample rules, missingness patterns, derived-field verification, time-dimension rule, imbalance modelling, multiple comparisons, executable recommendations), plus new tools `time_drift`, classification metrics (AUC / AP / positive-class precision-recall / baselines / confusion matrix), cross-validation, time-based split, balanced sample weights, and a larger tool budget (16 steps / 18 tool calls) with budget visibility in the prompt. Round-6 dimensions (same-author): 3.5 / 4 / 3.5 / 3.5 / 4 / 3.5 / 3.5 / 3.5 → ≈ 3.6 / 4.
- **Round 7** added another tool-layer pass (robust statistics: IQR/p5/p95/MAD/heavy-tail flag; outlier method selection `zscore|iqr|quantile`; SQL policy that allows numeric high-cardinality filters/groups while still blocking row-level access; `compare_models`, `bootstrap_ci`, Brier/calibration/threshold metrics; budget injected into tool responses; prompt updates). Tests pass (49), **but the benchmark has not been re-run** since round 7, so no round-7 score is reported. Round-6 remains the last measured result.

### Verification evidence (round 6)

`reports/round6-verification.json` was produced by the evaluation harness from the run's isolated storage:

- audit log: **152 records** (57 LLM `digest` + 95 `tool`), hash chain verified, all records carry `payload_sha256` and `record_hash`, 43 records flagged `data_value_touched` (aggregate/group/summary values only);
- trace: **8 trace files, 95 records**, aligned 1:1 with the 95 tool calls across the 7 scenarios; every record has `result_sha256`; `sql_query` returned 0–10 aggregate rows; non-aggregate and high-cardinality row-level probes were `policy_blocked`;
- `reports/round6-responses.md` contains the seven final answers verbatim.

## Reproduce

```powershell
# prerequisites: backend/.venv (see README), DataAgent settings with an LLM config
# --settings defaults to %LOCALAPPDATA%\DataAgent\settings.json (copy it from the app)
cd <repo root>
python evaluation/run_benchmark.py --out evaluation/runs
# or a subset:
python evaluation/run_benchmark.py --only S1-food-orders,S4c-domain-generic --out evaluation/runs
```

`run_benchmark.py` starts a source-mode sidecar in an isolated `DATAAGENT_HOME` (`--out/_storage`), imports each dataset, streams `/api/chat`, and writes per-scenario `response.md`, `tool-calls.json`, `trace-sample.jsonl`, `audit-sample.jsonl`, `meta.json` plus `summary.json`, `settings.sanitized.json` and a code-hash snapshot. The LLM API key is redacted in `settings.sanitized.json`; never commit `--out` or `_storage`.

Scoring is manual against `ground-truth-and-rubric.md`. The rubric has been stable since round 4; a single run per scenario means LLM variance is not measured.

## Honest caveats

- **Not blind, not independent.** Round 6's 96.3% is a same-author rubric pass. An independent reviewer could reasonably give different partial credit. Round 4's red-team correction (81.7% → 75.6%) is a reminder of how much same-author scoring can drift.
- **One run per scenario**, `deepseek-flash` only, `privacy_level=aggregate` only. No variance bars; no cross-model comparison.
- **Synthetic data.** The datasets are small, deliberately seeded, and semantically clean (e.g., S4a/S5 relationships are much stronger than real operations data). Scores measure analytic discipline on constructed traps, not real-world accuracy.
- **The rubric rewards behaviours** (identify placeholders, exclude leakage, check drift, report uncertainty, give bounded recommendations). A different rubric would weight things differently.
- **Round-7 code is unmeasured.** The tool-layer changes are covered by unit tests and the showcase run, not by a fresh seven-scenario score.
- **Earlier rounds' 8 static P0 items** from the review loop (tool-boundary/review-team configuration issues) are tracked separately and are **not** closed by this benchmark; see the development workspace's review records if you have access to them.

## File map

| Path | Content |
|---|---|
| `datasets/` | 7 CSV files (5 synthetic datasets; 3 share one file under different names) |
| `scenarios.json` | 7 scenarios: id, title, dataset file, imported name, user message |
| `ground-truth-and-rubric.md` | Expected findings, trap list, 0/1/2 checks, dimension rubric |
| `run_benchmark.py` | Reproducible runner (source or packaged sidecar) |
| `reports/round6-responses.md` | Round-6 answers, verbatim, one section per scenario |
| `reports/round6-scorecard.md` | Round-6 per-scenario totals, dimension scores, round-5 → round-6 deltas |
| `reports/round6-verification.json` | Machine-checked audit/trace verification for round 6 |
