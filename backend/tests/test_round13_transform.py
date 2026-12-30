"""R13 R13-03/R13-06 controlled data-processing regressions (synthetic, local)."""
from __future__ import annotations

import asyncio

import pandas as pd
import pytest

from dataagent.artifacts import ArtifactStore
from dataagent.privacy import PrivacyBroker, build_alias_map
from dataagent.store import DatasetStore
from dataagent.tools.registry import ToolContext, execute


def _frame() -> pd.DataFrame:
    rows = []
    for region in ("华东", "华北", "华南"):
        for i in range(20):
            rating = 4.0 + (i % 6) * 0.2
            reviews = 200 + i * 80
            rows.append({
                "商家": f"{region}-{i:02d}",
                "地区": region,
                "评价数量": reviews if i != 19 else None,
                "评分": round(rating, 1),
                "客单价": 30 + i * 5,
                "成本": 10 + i * 2,
            })
    return pd.DataFrame(rows)


@pytest.fixture()
def ctx(tmp_path) -> ToolContext:
    store = DatasetStore(tmp_path / "datasets")
    artifacts = ArtifactStore(tmp_path / "artifacts")
    meta = store.ingest_frame(_frame(), "商家数据")
    profile = store.get_profile(meta.id, refresh=True)
    broker = PrivacyBroker("aggregate", alias_map=build_alias_map(profile, "aggregate"))
    return ToolContext(dataset_id=meta.id, store=store, artifacts=artifacts, broker=broker, locale="zh")


def _run(ctx: ToolContext, tool_name: str, **args):
    return asyncio.run(execute(tool_name, args, ctx))


def test_r13_filter_saves_subset_reuses_duplicate_and_keeps_source(ctx: ToolContext):
    args = {
        "conditions": [
            {"column": "评价数量", "op": "gt", "value": 1000},
            {"column": "评分", "op": "gt", "value": 4.5},
        ],
        "logic": "and",
        "name": "高价值商家",
    }
    first = _run(ctx, "filter_rows", **args)
    assert first.ok, first.error
    assert first.ui["new_dataset"]["name"] == "高价值商家"
    child_id = first.wire["new_dataset_id"]
    assert first.wire["original_unchanged"] is True
    meta = ctx.store.get(child_id)
    assert meta.parent_id == ctx.dataset_id and meta.derived_kind == "filter"
    subset = ctx.store.load_pandas(child_id)
    # Source frame unchanged (60 rows), subset satisfies both conditions.
    assert len(ctx.store.load_pandas(ctx.dataset_id)) == 60
    assert 0 < len(subset) < 60
    assert (subset["评价数量"] > 1000).all() and (subset["评分"] > 4.5).all()
    assert first.ui["clean_report"]["rows_before"] == 60
    assert first.ui["clean_report"]["rows_after"] == len(subset)
    # Subset is visible in the dataset list and survives a new store instance (persisted).
    assert any(item.id == child_id for item in ctx.store.list())
    assert any(item.id == child_id for item in DatasetStore(ctx.store.root).list())

    # Identical request reuses the existing subset instead of creating duplicates.
    before_count = len(ctx.store.list())
    again = _run(ctx, "filter_rows", **args)
    assert again.ok and again.wire["reused_existing"] is True
    assert again.wire["new_dataset_id"] == child_id
    assert len(ctx.store.list()) == before_count

    # Different rule with the same requested name gets a unique name (no overwrite).
    other = _run(
        ctx, "filter_rows",
        conditions=[{"column": "地区", "op": "eq", "value": "华东"}], name="高价值商家",
    )
    assert other.ok, other.error
    assert other.wire["new_dataset_id"] != child_id
    assert other.ui["new_dataset"]["name"] != "高价值商家"
    assert len(ctx.store.list()) == before_count + 1


def test_r13_filter_empty_and_rollback_and_string_ops(ctx: ToolContext):
    empty = _run(ctx, "filter_rows", conditions=[{"column": "评分", "op": "gt", "value": 99}])
    assert not empty.ok
    assert empty.error and "为空" in empty.error
    assert len(ctx.store.list()) == 1

    # A failure after derive rolls the derived dataset back.
    original_get_profile = ctx.store.get_profile
    calls = {"n": 0}

    def failing_profile(dataset_id, refresh=False):
        if dataset_id != ctx.dataset_id:
            calls["n"] += 1
            raise RuntimeError("simulated profile failure")
        return original_get_profile(dataset_id, refresh=refresh)

    ctx.store.get_profile = failing_profile  # type: ignore[method-assign]
    try:
        failed = _run(ctx, "filter_rows", conditions=[{"column": "评分", "op": "gte", "value": 4.0}])
    finally:
        ctx.store.get_profile = original_get_profile  # type: ignore[method-assign]
    assert not failed.ok and calls["n"] >= 1
    assert len(ctx.store.list()) == 1

    string_filter = _run(
        ctx, "filter_rows",
        conditions=[{"column": "商家", "op": "contains", "value": "华东-0"}],
    )
    assert string_filter.ok, string_filter.error
    kept = ctx.store.load_pandas(string_filter.wire["new_dataset_id"])
    assert len(kept) == 10 and kept["商家"].str.contains("华东-0").all()

    between = _run(
        ctx, "filter_rows",
        conditions=[{"column": "评分", "op": "between", "value": 4.0, "value2": 4.2}],
    )
    assert between.ok, between.error
    kept = ctx.store.load_pandas(between.wire["new_dataset_id"])
    assert kept["评分"].between(4.0, 4.2).all()

    nulls = _run(ctx, "filter_rows", conditions=[{"column": "评价数量", "op": "is_null"}])
    assert nulls.ok and len(ctx.store.load_pandas(nulls.wire["new_dataset_id"])) == 3


def test_r13_transforms_and_sql_remains_blocked(ctx: ToolContext):
    selected = _run(ctx, "select_columns", columns=["商家", "评分", "地区"])
    assert selected.ok, selected.error
    assert list(ctx.store.load_pandas(selected.wire["new_dataset_id"]).columns) == ["商家", "评分", "地区"]

    renamed = _run(ctx, "rename_columns", mapping={"客单价": "平均客单价"})
    assert renamed.ok and "平均客单价" in ctx.store.load_pandas(renamed.wire["new_dataset_id"]).columns

    sorted_result = _run(ctx, "sort_rows", by=[{"column": "评分", "ascending": False}])
    assert sorted_result.ok, sorted_result.error
    sorted_df = ctx.store.load_pandas(sorted_result.wire["new_dataset_id"])
    assert sorted_df["评分"].is_monotonic_decreasing

    computed = _run(
        ctx, "compute_column", new_column="利润", left="客单价", operator="subtract", right="成本",
    )
    assert computed.ok, computed.error
    calc = ctx.store.load_pandas(computed.wire["new_dataset_id"])
    assert (calc["利润"] == calc["客单价"] - calc["成本"]).all()

    cast = _run(ctx, "cast_types", casts=[{"column": "评价数量", "to": "string"}])
    assert cast.ok, cast.error
    cast_col = ctx.store.load_pandas(cast.wire["new_dataset_id"])["评价数量"].dropna()
    assert len(cast_col) > 0 and all(isinstance(v, str) for v in cast_col.head(5))

    binned = _run(ctx, "bin_column", column="评分", bins=3)
    assert binned.ok and "评分_bin" in ctx.store.load_pandas(binned.wire["new_dataset_id"]).columns

    exported = _run(ctx, "export_dataset", format="csv", filename="商家导出")
    assert exported.ok, exported.error
    export_path = exported.ui["export_path"]
    assert export_path.endswith(".csv") and "exports" in export_path
    assert len(pd.read_csv(export_path)) == 60

    blocked = _run(ctx, "sql_query", sql="SELECT * FROM t")
    assert not blocked.ok and blocked.error_code == "disclosure_level_denied"


def test_r13_join_checks_key_uniqueness_and_pivot(ctx: ToolContext):
    # Right table with unique keys succeeds.
    right = pd.DataFrame({"地区": ["华东", "华北", "华南"], "大区经理": ["A", "B", "C"]})
    right_meta = ctx.store.derive(ctx.dataset_id, right, "地区维度", "地区维度", derived_kind="join")
    joined = _run(
        ctx, "join_datasets",
        right_dataset_id=right_meta.id, left_on=["地区"], right_on=["地区"],
        how="left", right_columns=["大区经理"], name="商家_含大区",
    )
    assert joined.ok, joined.error
    joined_df = ctx.store.load_pandas(joined.wire["new_dataset_id"])
    assert len(joined_df) == 60 and "大区经理" in joined_df.columns

    # Duplicated right keys are rejected to prevent amount duplication.
    dup = pd.DataFrame({"地区": ["华东", "华东", "华北"], "金额": [10, 20, 30]})
    dup_meta = ctx.store.derive(ctx.dataset_id, dup, "重复键维度", "重复键维度", derived_kind="join")
    before = len(ctx.store.list())
    rejected = _run(
        ctx, "join_datasets", right_dataset_id=dup_meta.id, left_on=["地区"], right_on=["地区"],
    )
    assert not rejected.ok and "重复键" in rejected.error
    assert len(ctx.store.list()) == before

    pivot = _run(
        ctx, "pivot_table", index=["地区"], columns="商家", values="客单价", aggfunc="mean",
    )
    assert pivot.ok, pivot.error
    pivot_df = ctx.store.load_pandas(pivot.wire["new_dataset_id"])
    assert len(pivot_df) == 3
