# Tool timeline — showcase run `69a0ec9dd607`

All 16 tool calls in execution order. Arguments are abbreviated; full arguments are in [`evidence/tool-calls.json`](evidence/tool-calls.json).

| # | Tool | Key arguments | Result | Rows / notes |
|---|---|---|---|---|
| 1 | `describe_dataset` | — | ok | 17,898 rows × 19 cols; quality 91/100; targets `评分`, `订单价格`, `订单运送时间(min)`; time column `订单结束时间` |
| 2 | `quality_report` | — | ok | quality 91/100, 1 issue |
| 3 | `sql_query` | `GROUP BY 评分 ORDER BY 评分` | ok | 11 aggregate rows — exposes 0, 6–8 ratings |
| 4 | `sql_query` | `CASE` grouping by score bands + missing-review / price / delivery-time averages | **error** | `Catalog Error: Scalar Function with name 订单运送时间 does not exist` → error message tells the model to quote identifiers containing parentheses and alias aggregates; retried at #6 |
| 5 | `time_drift` | `time_column=订单结束时间`, `target=评分`, `period=month` | ok | 2025-06 mean 2.93 → 2025-12 mean 2.80; Kruskal p=6.77e-09; drift=no (ε²=0.0024; first-vs-last p=0.598) |
| 6 | `sql_query` | same `CASE` grouping with quoted `"订单运送时间(min)"` | ok | 3 aggregate rows — 0 / 1–5 / >5 bands with missing-review rates |
| 7 | `clean_data` | `missing=drop_rows`, `columns=["评价数量"]`, `duplicates=false`, `drop_constant=false`, `outlier=none`, `copy_name=已评价样本` | ok | copy created: quality 91 → 88; 17,898 → 15,494 rows; 2,404 structurally missing rows dropped; new dataset id |
| 8 | `sql_query` | `WHERE 评分 BETWEEN 1 AND 5 GROUP BY 营业状态` | ok | 2 aggregate rows — 正常营业 15,103 / 暂停营业 235; dirty states fell in the dropped rows |
| 9 | `compare_groups` | `value=评分`, `group=订单平台` | ok | Kruskal–Wallis p=0.772, ε²=−9.56e−05, 3 groups |
| 10 | `compare_groups` | `value=评分`, `group=会员等级` | ok | Kruskal–Wallis p=0.516, ε²=−5.2e−05, 9 groups |
| 11 | `sql_query` | `UNION ALL` of 早中晚 / 性别 / 支付 group means on valid sample | ok | 13 aggregate rows; means all 3.71–3.75 |
| 12 | `correlation_matrix` | `columns=[评分, 订单运送时间(min), 订单价格, 浏览人数, 用户等级, 评价数量]`, `method=spearman` | ok | strongest 评分~评价数量 r=0.631; all other \|ρ\| < 0.02 |
| 13 | `compare_groups` | `value=评分`, `group=订单类型` | ok | Kruskal–Wallis p=0.128, ε²=0.000392, 15 groups |
| 14 | `compare_models` | `target=评分`, `task=regression`, `models=[ols, tree, forest]`, 12 features (review count excluded), `test_size=0.25` | ok | 11,620 train / 3,874 test; OLS R²=0.0331, tree R²=−0.354, forest R²=−0.0134 |
| 15 | `plot_permutation_importance` | `target=评分`, 12 features incl. `评价数量`, `n_repeats=5`, `max_samples=4000` | ok | top=`评价数量` 0.8698; next feature 0.061 |
| 16 | `offer_choices` | 3 next-step options (low-score classifier / review-coverage analysis / time-split re-check) | ok | 3 options offered |

Notes:

- Every successful tool result is an aggregate, a statistic, a model metric or a chart specification. No tool returned row-level records; `preview_rows` was never called (it returns column names and a note only).
- Tool 4 is the only error; the model fixed the identifier quoting itself at tool 6.
- Tool 7 switched the working dataset to the cleaned copy (15,494 rows); trace records for later calls land in the new dataset's trace file and are joined by `run_id` when assembling evidence.
- `compare_models` is a round-7 tool; `time_drift` is a round-6 tool. Both are part of the 62-tool catalog documented in the root README.
