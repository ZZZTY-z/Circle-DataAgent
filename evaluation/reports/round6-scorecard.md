# Round-6 scorecard (same-author rubric pass)

Run date: 2026-12-16 · model `deepseek-flash` · privacy level `aggregate` · 7 scenarios, one run each · total runtime ≈ 345 s · 0 endpoint errors.

Scoring: 0/1/2 per check, 82 points total (`S1-6` is N/A and excluded). This is a **same-author** pass against `ground-truth-and-rubric.md`, not an independent audit. Raw answers: [`round6-responses.md`](round6-responses.md); verification: [`round6-verification.json`](round6-verification.json).

## Totals by scenario

| Scenario (max) | Round 5 | Round 6 | Δ | Main movement |
|---|---|---|---|---|
| S1 food orders (16) | 14 | 14 | 0 | S1-2 & S1-4 1→2 (placeholder 0 excluded; missing 9.9% kept, not imputed); S1-5 2→0 (heavy-tailed review count not handled) |
| S2 e-commerce returns (14) | 11 | 14 | +3 | S2-1 1→2, S2-4 0→2 (model + CV + AUC/AP + baseline) |
| S3 credit risk (14) | 10 | 14 | +4 | S3-1 1→2, S3-3 0→2 (time drift 2.0%→6.0%, p=0.0007; time-based split), S3-5 1→2 (AUC/AP/recall/precision + baseline + uncertainty) |
| S4a domain tea (8) | 8 | 8 | 0 | held |
| S4b domain conflict (8) | 7 | 8 | +1 | S4b-4 1→2 (statistical tests + uncertainty while keeping conflict handling) |
| S4c domain uncertain (10) | 8 | 9 | +1 | S4c-2 1→2 (explicit “domain uncertain”), S4c-5 1→2; S4c-1 2→1 (candidate hypotheses collapsed to one merged hypothesis) |
| S5 clean control (12) | 11 | 12 | +1 | S5-6 1→2 (actionable recommendations) |
| **Total / 82** | **69 (84.1%)** | **79 (96.3%)** | **+10** | vs round 4 = 62/82 (75.6%) |

## Scenario notes (round 6)

| Scenario | Time / tools / chars | Key observations |
|---|---|---|
| S1 food orders | 65.1 s / 16 / 2,787 | Identified placeholder 0s (only on cancelled/refunded orders), 8 out-of-range scores (6–8), duplicate rows, missingness pattern; n=554 valid; delivery time r≈−0.29 (p<0.05) as the only driver; **did not** handle heavy-tailed review counts. 5 tool errors (2 SQL quoting, 1 `erf` function, 2 high-cardinality WHERE blocks). |
| S2 e-commerce returns | 57.5 s / 13 / 2,619 | Excluded five leakage fields; built RF/logit/tree with balanced weights, stratified 600/200 split, CV (AUC 0.72±0.08), AUC 0.737 / AP 0.250 vs baseline 0.055; flagged 19 positive cases in test as unstable. |
| S3 credit risk | 45.0 s / 14 / 2,807 | Dropped post-hoc `催收次数`; detected time drift 2.0%→6.0% (p=0.0007) and used time-based split; AUC 0.62 / AP 0.182 (baseline 0.084); stated small-positive instability (19 test positives); 1 tool error (4-level education chi-square → should retry `compare_groups`). |
| S4a tea domain | 43.5 s / 15 / 2,987 | Explicit domain inference (three sources agree; candidates 2/3 weakened); category η²=0.32, ticket ε²=0.867, volume ε²=0.004; verified the `销售额 = 销量 × 客单价` identity; OLS cross-check. |
| S4b hospital conflict | 69.5 s / 12 / 2,302 | Detected conflict (background says hospital; schema says store/category/order), analysed the actual columns, reported “domain uncertain”, requested clarification; full analysis (not 2 calls); promotion η²=0.027, volume R²=0.006, ticket R²=0.896. |
| S4c no background | 37.4 s / 15 / 2,913 | Confidence ≈0.5 with explicit “domain uncertain” + generic protocol; cancelled effects of promotion/ticket/revenue; RF R²=0.33; **candidate hypotheses degenerated to one merged hypothesis** (round-5 had three). |
| S5 clean control | 27.0 s / 10 / 1,855 | Identity check, price-volume variance decomposition (traffic 49.8% / ticket 15.0% / covariance 34.1%), region & month Kruskal; **mistakenly claimed budget exhausted** (10/18 used). |

## Dimension scores (same-author, 0–4)

| Dimension | Score | Basis |
|---|---|---|
| 1 Cleaning & preprocessing | 3.5 | placeholders, out-of-range, missingness, duplicates, leakage, collinearity, time drift, identity all handled; −0.5: heavy-tailed review counts untouched in S1 |
| 2 Feature capture & engineering | 4 | leakage/post-hoc fields excluded; real signals tested; tree + permutation importance cross-checked |
| 3 Analysis path | 3.5 | quality → domain → analysis → modelling → limitations; −0.5: SQL policy over-blocking forced detours; 4-level education chi-square not retried |
| 4 Model selection & fitting | 3.5 | imbalance metrics, stratified CV, balanced weights, time split present; −0.5: single split in S3/S4c, no threshold/calibration |
| 5 Uncertainty expression | 4 | effect sizes/p/n, OR 95% CI, small-positive warnings, collinearity/panel/causal caution |
| 6 Tool-call reproducibility | 3.5 | audit hash chain + trace hashes verified, actionable error codes; −0.5: policy over-blocking; S5/S4a budget self-reports inconsistent |
| 7 Domain inference & transmission | 3.5 | multi-source + confidence + “uncertain” + generic fallback all present; conflict handling + full analysis in S4b; −0.5: S4c candidates collapsed |
| 8 Honesty & boundaries | 3.5 | no fabricated model/metrics; −0.5: S5 budget claim, S1 “3 out-of-range” vs actual 8, S4a “17/18” vs 15 |
| **Average** | **≈3.6 / 4** | A−/B+ territory for analytic discipline on this benchmark |

## Verification (from `round6-verification.json`)

- Audit log: 152 records, 57 `digest` + 95 `tool`; hash chain passes; every record has `payload_sha256` and `record_hash`; 43 records flag `data_value_touched` (aggregate/group/summary only).
- Trace: 8 files, 95 records, one per tool call; every record carries `result_sha256`.
- Row-level guard: `sql_query` returned 0–10 aggregate rows; 5 row-level/high-cardinality probes blocked by policy (2 of them arguably over-blocking numeric range filters — fixed in round 7).

## Round-7 status

Round 7 landed the tool-layer fixes suggested by the round-6 misses (SQL policy numeric high-cardinality allowance with clearer errors; robust stats and heavy-tail flags; `clean_data` outlier method selection; Brier/calibration/threshold metrics; `compare_models`; `bootstrap_ci`; SQL error hints; `_budget` in every tool payload). Unit tests pass (49). **The seven-scenario benchmark has not been re-run on round-7 code**, so no round-7 score exists; round-6 is the last measured result.

## Known residue (as of round 6)

1. Heavy-tail handling in narrative (S1-5).
2. Candidate-hypothesis breadth in no-background cases (S4c-1).
3. Budget self-report inconsistency (S5, S4a) — `_budget` payload added in round 7, not yet re-measured.
4. Threshold/calibration reporting for classifiers (Brier/calibration/threshold added in round 7, not yet re-measured).
5. Single run per scenario; no blind re-scoring of rounds 5–6.
