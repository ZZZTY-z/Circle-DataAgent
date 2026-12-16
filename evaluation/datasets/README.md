# Benchmark datasets (synthetic)

All seven CSVs in this folder are **synthetic**, generated with a seeded script in the development workspace. They contain no real customers, orders, stores or patients. The committed CSVs are the canonical artifacts: they are what the benchmark runner imports.

| File | Rows × cols | Used by | What is inside |
|---|---|---|---|
| `外卖订单_2024.csv` | 604 × 13 | S1 | Food-delivery orders with 4 duplicate rows, placeholder `0` scores (only on cancelled/refunded orders), out-of-range `6–8` scores (8 rows), 60 missing review counts, 47 slash-format dates, heavy-tailed review counts (up to 65,000), weak score drivers |
| `电商订单_2024.csv` | 800 × 15 | S2 | E-commerce orders; 43/800 returns (5.4%); five target-leakage fields (`退款金额`, `退货原因`, `退货时间`, `评价分数`, `是否复购`), with reason/time structurally empty for non-returns; real signal in category, delivery days, order amount, customer tier |
| `信贷申请_2023-2024.csv` | 900 × 11 | S3 | Consumer-credit applications; 45/900 delinquent (5.0%); 2024 cohort has a higher delinquency baseline (time drift); collinear `月收入`↔`授信额度` and `年龄`↔`工作年限`; post-hoc `催收次数`; real signals in debt ratio, past delinquency, income, credit limit, education |
| `茶饮门店经营数据_2024.csv` | 5,400 × 11 | S4a | Chain tea-drink store operations: store, month, city, category (drinks/snacks/combos/desserts/retail), channel, promotion, membership orders, volume, revenue, average ticket, rating. Background + file name + schema agree on food retail |
| `门诊就诊数据_2024.csv` | 5,400 × 11 | S4b | **Byte-identical content to the tea file**, only the name suggests a hospital outpatient clinic — tests multi-source conflict (background/file vs schema) and refusal to fabricate `科室`/patients |
| `数据导出_2024.csv` | 5,400 × 11 | S4c | **Byte-identical content**, neutral file name, no background — expects ≥2 candidate domains and an explicit “domain uncertain” |
| `门店经营月报_2024.csv` | 480 × 6 | S5 | Clean control: region, month, store count, foot traffic, average ticket, revenue; `营业额 ≈ 客流量 × 客单价` within ±6%; traffic is the main driver, East China highest, summer peak |

## Design notes

- **Trap-first, not realism-first.** Each dataset is deliberately seeded with the failure modes the rubric checks (placeholders, out-of-range values, leakage, imbalance, time drift, collinearity, a domain-conflict case and a clean control). Relationships are stronger and cleaner than real operations data.
- **S4a/S4b/S4c share one file.** The file name and imported dataset name are the only domain hints that change; the columns are the same. This isolates how the agent combines user background, file/table name and schema evidence.
- **Ground truth is separate.** Expected findings and the point-by-point rubric live in [`../ground-truth-and-rubric.md`](../ground-truth-and-rubric.md); nothing in this folder or in `scenarios.json` is shown to the agent.
- **CSV encoding** is UTF-8 with BOM so Excel and pandas both read the Chinese headers cleanly.
- The showcase dataset ([`../../showcase/dataset/`](../../showcase/dataset/)) is a **different, larger** synthetic food-delivery table (17,898 rows × 19 columns); it is not one of the benchmark datasets.
- The generation script is not shipped; if you need it for audit, ask the maintainers. Regenerating with the same seed is not guaranteed to be byte-identical across library versions, so use the committed CSVs for comparability.
