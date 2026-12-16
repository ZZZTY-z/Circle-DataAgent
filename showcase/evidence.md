# Evidence — what left the machine, and how to check it

This page describes the machine-checkable evidence for showcase run `69a0ec9dd607`. The raw files are in [`evidence/`](evidence/).

## 1. Audit log: 26 records, hash-chained

`evidence/audit-full.jsonl` contains 26 records written by the sidecar's `AuditLog`:

| kind | count | what it records |
|---|---|---|
| `digest` | 10 | one per LLM call: system-prompt hash (`payload_sha256`), digest hash (`digest_sha256`), `system_prompt_chars`, `user_msg_chars`, `user_msg_sha256`, `executed_tool_names` — **hashes, lengths and tool names, not prompt text** |
| `tool` | 16 | one per tool call: tool wire payload hash & metrics (`rows_returned`, `row_count`, `value_cells`, `data_value_touched`, `pii_columns`, `columns_referenced`, `sql_hash`, `result_sha256`, `args_sha256`, `error_code`, `privacy_level`) — **keys and hashes, not values** |

Every record carries `prev_hash` and `record_hash`; the chain was verified by the repo's own `verify_audit_file()`:

```
records=26  chain_ok=True  err=""
audit_kinds = {"digest": 10, "tool": 16}
```

Reproduce:

```powershell
cd backend
uv run python -c "from dataagent.privacy import verify_audit_file; import json,pathlib; p=pathlib.Path(r'..\showcase\evidence\audit-full.jsonl'); print(verify_audit_file(p))"
```

## 2. Row-level values: none returned

From the 16 tool records in `audit-full.jsonl` / `trace-full.jsonl`:

- `sql_rows_returned` = `[10, null, 3, 2, 10]` — the five `sql_query` calls returned aggregate result sets of 10, error, 3, 2 and 10 rows. All are `GROUP BY` / aggregate queries; the SQL policy rejected paging (`OFFSET`) and non-aggregate detail queries.
- `data_value_touched=true` appears only for `compare_groups` (group labels + group statistics), `describe_dataset` (digest summaries), `plot_permutation_importance` (feature names + importances) and `sql_query` (aggregate group values) — i.e. **group-level or summary-level cells, never individual rows**. The audit marks these explicitly instead of claiming “no value ever left”.
- `describe_dataset` / `describe_column` send PII columns as redacted metadata only; high-cardinality categorical values are anonymised to `c1…` / suppressed below `min_cell=5`.
- `preview_rows` was not called; by design it returns column names and a note only.
- `clean_data` created the copy “已评价样本” (new dataset id); trace records for the remaining 9 calls are in the new dataset's trace file and were merged by `run_id`.

## 3. Trace: 16 records, hashed

`evidence/trace-full.jsonl` has one entry per tool call: timestamp, `run_id`, `dataset_id`, tool name, arguments, ok/error, result summary, `args_sha256`, `result_sha256`, `rows_returned`, `row_count`, `error_code`. Trace records keep the arguments (for notebook replay) but not the full result payload. The showcase runner recomputed every `args_sha256` / `result_sha256` during assembly.

## 4. Code snapshot

The run recorded SHA-256 of the eight Python files that define the loop, privacy boundary and tools (`evidence/summary.json → code_snapshot`):

| file | sha256 (prefix) |
|---|---|
| `dataagent/agent/graph.py` | `d01a526796…` |
| `dataagent/agent/prompts.py` | `1bfb48a190…` |
| `dataagent/privacy.py` | `ab0b99514f…` |
| `dataagent/profiling.py` | `1ab54adb0d…` |
| `dataagent/tools/data_tools.py` | `11ee281e03…` |
| `dataagent/tools/stats_tools.py` | `6db6982e26…` |
| `dataagent/tools/model_tools.py` | `89a1034681…` |
| `dataagent/sidecar.py` | `eba58c5cb9…` |

(Full hashes are in `evidence/summary.json`.) The run was taken after the round-7 tool-layer code landed, which is why the 16-call timeline includes `time_drift` (round 6) and `compare_models` (round 7). The eight hashes pin the exact source state of the run; if the current tree's hashes differ, the run is not byte-reproducible from that tree alone.

## 5. What the model actually received

The model never receives rows. Per LLM call it receives:

1. the system prompt with the **dataset digest**: column names/types/roles, missing rates, PII-redacted columns, numeric summaries (count/mean/std/min/median/max/skew/kurtosis, robust iqr/p5/p95/mad for numeric columns), top category values (anonymised for high-cardinality; suppressed counts below `min_cell`), correlation/association summaries, time column and target candidates — plus the executed-tool list and remaining budget (`_budget`);
2. the user's question;
3. tool results (sanitised, aggregate-level as above);
4. hashes only in the audit log.

Each `digest` audit record pins the exact system prompt via `payload_sha256` and `digest_sha256`, so “was a particular digest sent?” can be checked against a reconstructed prompt, while the prompt text itself stays out of the audit log.

## 6. Privacy claims — what this run does and does not prove

**Proven by this run (mechanically):** the audit chain is intact; no tool returned row-level records; row-level data was not sent through tool results; aggregate values, group labels, schema summaries and feature names were sent as designed; PII columns were redacted in the dataset description; the digest was logged by hash, not content.

**Not proven / limits:**

- **Aggregate values do leave the machine.** Group means, counts, top-category shares, correlations, model metrics and (for high-cardinality columns) anonymised category labels are sent to the model provider. “Data never leaves your machine” is too strong; say “raw rows and PII values stay local”.
- **Single-cell inference.** Small groups are suppressed below `min_cell=5`, but aggregates across several calls can still narrow in on a small group. The `sql_query` policy blocks `OFFSET`, non-aggregate queries and PII filters/groupings, but aggregate queries can still be probed in many ways.
- **PII detection is regex + heuristics** (names, phone, ID numbers, bank cards, emails, avatar URLs, `昵称`-like fields). Free-text PII or unusual column names can be missed. The showcase dataset's `店铺名字` column is flagged as PII by the name heuristic and therefore redacted even though it is a business name — false positives are possible too.
- **Local artifacts** (cleaned copies, charts, traces, audit, notebook input) stay on disk under the app data directory and are not encrypted. They may contain raw values (the dataset files certainly do). That is local storage, not an outbound channel, but it matters for shared machines.
- **Provider side:** the model provider sees the aggregate payloads and prompt (system prompt includes the digest). The audit hash chain proves integrity of the local log, not what the provider does with the request.
- **This is a research prototype** — not a compliance certification (GDPR/HIPAA/等保 etc.) and not a substitute for a data-processing agreement with the model provider.

## 7. Verify from the repo

```powershell
cd backend
uv run python -m pytest tests -q        # 49 passed
# audit chain verification (above), plus:
uv run python -c "import json; d=json.load(open(r'..\showcase\evidence\summary.json',encoding='utf-8')); print(d['audit_chain_ok'], d['audit_chain_records'], d['sql_rows_returned'], d['tools_with_data_value_touched'])"
```

Expected:

```text
True 26 [10, None, 3, 2, 10] ['compare_groups', 'describe_dataset', 'plot_permutation_importance', 'sql_query']
```
