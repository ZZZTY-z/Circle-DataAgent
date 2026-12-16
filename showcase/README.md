# Showcase — one full agent run on a real-shaped messy dataset

This folder contains the raw output of **one end-to-end analysis run** of Circle-DataAgent's agent loop, kept as evidence rather than a curated demo.

| | |
|---|---|
| Dataset | [`dataset/外卖平台门店订单数据.csv`](dataset/外卖平台门店订单数据.csv) — synthetic food-delivery order data, 17,898 rows × 19 columns, with placeholder zero ratings, out-of-range ratings, duplicate rows, missing review counts, outlier review counts and mixed date formats |
| Question | “这是我们外卖平台门店的订单数据，帮我分析影响评分的关键因素，并给出改进建议。” |
| Imported dataset name | `外卖平台门店订单数据` |
| Engine | source-mode sidecar (`python -m dataagent.sidecar`), `privacy_level=aggregate`, `min_cell=5` |
| Model | `deepseek-flash` via an OpenAI-compatible endpoint |
| Run | run_id `69a0ec9dd607`, 98.5 s, 16 tool calls, 226,956 tokens, 2,639-character final answer |
| Evidence | 16 trace entries, 26 audit records (10 LLM `digest` records + 16 tool records), audit hash chain verified (26/26) |

## What the agent found (short version)

1. **16.4% of the rows are unusable for score analysis** — 0 is a “not reviewed” placeholder (2,327 rows; 93.3% of them have no review count, versus 1.4% among 1–5 scores) and 19 rows are out of range (6–8). Valid sample: 1–5 scores, n=15,552.
2. **No observable order / user / store feature explains the score.** Group mean differences by platform, membership, payment type, gender and time-of-day are all in the 3.67–3.75 band; Kruskal–Wallis p = 0.77 / 0.52 / 0.13, ε² ≈ 0. In a three-model regression comparison (OLS / tree / forest, 11,620 train / 3,874 test) the best R² is 0.033; tree and forest have negative test R².
3. **The only strong signal is the review count** (Spearman ρ = 0.631; permutation importance 0.870 vs 0.061 for the next feature) — but it is a same-source post-hoc field (cumulative review count), not an actionable lever. The agent excludes it from the main model and flags the leakage.
4. **Time drift is statistically visible but not material**: month means 2.93 → 2.80, Kruskal p = 6.77e-09 but ε² = 0.0024 and first-vs-last p = 0.598 → reported as “no substantive drift”.
5. **Recommendation**: do not treat platform, membership, payment, time-of-day or delivery time as score-improvement levers on this data; the real lever is the 13% of orders that never produce a review. Also flags suspected synthetic/severe contamination (near-uniform price and delivery-time distributions, 78% of rows in one month, 17,525 near-unique store names, float `用户等级` values).

Full answer: [`analysis-report.md`](analysis-report.md) (verbatim agent output, Chinese).

## Files

| File | Content |
|---|---|
| `analysis-report.md` | The assistant's final answer, verbatim |
| `tool-timeline.md` | All 16 tool calls in order, with key arguments, ok/error state and result summary |
| `evidence.md` | Trace / audit evidence: what was sent to the model, what was not, hash chain, code snapshot, privacy checks |
| `evidence/summary.json` | Machine-readable run summary (produced by the run harness) |
| `evidence/tool-calls.json` | Tool calls with arguments and summaries |
| `evidence/trace-full.jsonl` | 16 trace records (one per tool call, both dataset ids) |
| `evidence/audit-full.jsonl` | 26 audit records with `prev_hash` / `record_hash` |
| `evidence/dataset-profile.json` | Profile computed locally for the dataset (the agent sees only the digest derived from this, never rows) |

## Reproduce

```powershell
# 1) start the sidecar locally from the repo (source mode)
cd backend
$env:DATAAGENT_HOME = "$env:TEMP\circle-dataagent-showcase"
$env:DATAAGENT_PORT = "8850"
$env:DATAAGENT_TOKEN = "local-demo-token"
uv run python -m dataagent.sidecar

# 2) in another shell: import the dataset and ask the question
#    (POST /api/datasets/from-path with {"path": "...\showcase\dataset\外卖平台门店订单数据.csv", "name": "外卖平台门店订单数据"})
#    then POST /api/chat with {"dataset_id": "<id>", "message": "..."} and read the SSE stream.
```

The run was executed by a small harness that starts a source-mode sidecar on a random port, imports the CSV via `/api/datasets/from-path`, streams `/api/chat` and saves the events, trace, audit and final answer. The harness lives in the development workspace; the committed evidence is the complete output of the run.

## Honest notes

- One run, one model (`deepseek-flash`), one synthetic dataset. The benchmark (see [`../evaluation/`](../evaluation/)) is the systematic version; this folder is a narrative example.
- The answer's “no significant driver” conclusion is specific to this dataset. The dataset was generated with deliberately weak/contaminated score relationships so that the hard part is refusing to invent signal — not a claim about real delivery data.
- The 0-point placeholder rule (0 = not reviewed) was inferred from the data (0-scores concentrate in cancelled/refunded orders and lack review counts); it is a data-quality judgement, not a ground-truth label.
