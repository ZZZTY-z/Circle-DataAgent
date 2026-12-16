from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from dataagent.artifacts import ArtifactStore
from dataagent.demo import make_demo_csv
from dataagent.privacy import PrivacyBroker, build_alias_map
from dataagent.profiling import build_digest
from dataagent.store import DatasetStore
from dataagent.suggestions import build_insights, build_suggestions
from dataagent.tools.registry import ToolContext, execute

ROOT = Path(__file__).parent / ".tmp"


@pytest.fixture(scope="module")
def ctx(tmp_path_factory) -> ToolContext:
    root = tmp_path_factory.mktemp("data")
    store = DatasetStore(root / "datasets")
    artifacts = ArtifactStore(root / "artifacts")
    csv_path = make_demo_csv(root / "demo.csv", rows=700, seed=11)
    meta = store.ingest(csv_path, "示例销售数据")
    profile = store.get_profile(meta.id, refresh=True)
    broker = PrivacyBroker("aggregate", alias_map=build_alias_map(profile, "aggregate"))
    return ToolContext(
        dataset_id=meta.id,
        store=store,
        artifacts=artifacts,
        broker=broker,
        locale="zh",
    )


def run(ctx: ToolContext, name: str, **args):
    result = asyncio.run(execute(name, args, ctx))
    assert result.ok, f"{name} failed: {result.error}"
    return result


def test_profile_detects_structure(ctx: ToolContext):
    profile = ctx.profile()
    assert profile.rows == 700
    assert profile.cols == 11
    assert profile.time_column == "订单日期"
    assert "销售额" in profile.target_candidates
    assert "性别" not in profile.target_candidates
    assert profile.correlations, "expected at least one correlation"
    assert profile.interactions, "expected a region x gender interaction"
    top = profile.interactions[0]
    assert {top.a, top.b} == {"地区", "性别"}
    assert top.p_value < 0.05
    pii = [c.name for c in profile.columns if c.is_pii]
    assert "客户姓名" in pii and "手机号" in pii
    assert str(profile.quality_score) != ""


def test_digest_hides_pii(ctx: ToolContext):
    digest = build_digest(ctx.profile(), ctx.broker.alias_map)
    text = json.dumps(digest, ensure_ascii=False)
    assert "客户姓名" not in text
    assert "手机号" not in text
    assert any(c.get("redacted") for c in digest["columns"])


def test_digest_aliases_pii_names_in_quality_issues(tmp_path):
    import pandas as pd

    store = DatasetStore(tmp_path / "datasets")
    frame = pd.DataFrame(
        {
            "客户邮箱": ["person@example.test"] * 8 + [None] * 4,
            "金额": list(range(12)),
        }
    )
    meta = store.ingest_frame(frame, "privacy test")
    profile = store.get_profile(meta.id, True)
    broker = PrivacyBroker("aggregate", alias_map=build_alias_map(profile, "aggregate"))

    digest_text = json.dumps(build_digest(profile, broker.alias_map), ensure_ascii=False)
    assert "客户邮箱" not in digest_text
    assert "f1" in digest_text


def test_suggestions_are_concrete(ctx: ToolContext):
    proposals = build_suggestions(ctx.profile(), "zh")
    assert len(proposals) >= 5
    ids = {p.id for p in proposals}
    assert "health_check" in ids
    assert any(i.startswith("group_") for i in ids)
    assert any(p.category == "timeseries" for p in proposals)
    assert "pairplot" in ids
    assert "pca" in ids
    assert any(i.startswith("sankey_") for i in ids)
    insights = build_insights(ctx.profile())
    assert len(insights["zh"]) >= 4
    assert len(insights["en"]) == len(insights["zh"])


def test_describe_and_sql(ctx: ToolContext):
    result = run(ctx, "describe_dataset")
    assert result.wire["dataset"]["rows"] == 700

    sql = run(ctx, "sql_query", sql="SELECT 地区, AVG(销售额) AS avg_sales FROM data GROUP BY 地区 ORDER BY avg_sales DESC")
    assert len(sql.wire["query_result"]["rows"]) >= 3

    blocked = asyncio.run(execute("sql_query", {"sql": "DROP TABLE data"}, ctx))
    assert not blocked.ok


def test_group_comparison_and_relationship(ctx: ToolContext):
    result = run(ctx, "compare_groups", value_column="销售额", group_column="地区")
    assert result.wire["p_value"] is not None
    assert result.wire["effect"]["name"]
    assert "posthoc" in result.wire

    rel = run(ctx, "test_relationship", x="广告投入", y="销售额")
    assert rel.wire["type"] == "numeric-numeric"
    assert abs(rel.wire["statistic"]) > 0.2

    cramers = run(ctx, "test_relationship", x="地区", y="性别")
    assert cramers.wire["type"] == "categorical-categorical"

    dist = run(ctx, "distribution_fit", column="销售额")
    assert dist.wire["normality"]["p_value"] is not None


def test_cleaning_creates_new_dataset(ctx: ToolContext):
    before = len(ctx.store.list())
    result = run(ctx, "clean_data")
    assert result.wire["original_unchanged"] is True
    assert "清洗后" in result.wire["new_dataset_name"]
    assert result.ui["new_dataset"]["id"] == result.wire["new_dataset_id"]
    assert len(ctx.store.list()) == before + 1
    assert result.artifacts
    report = result.ui["clean_report"]
    assert report["quality_after"] >= report["quality_before"]
    assert report["rows_after"] == result.wire["rows_after"]
    assert isinstance(report["changes"], list)

    second = run(ctx, "clean_data")
    assert second.wire["new_dataset_id"] != result.wire["new_dataset_id"]
    # A new clean copy supersedes and removes the previous copy from the same original.
    names = [item.name for item in ctx.store.list()]
    assert names.count(result.wire["new_dataset_name"]) == 0
    assert len(ctx.store.list()) == before + 1
    assert second.wire["new_dataset_name"] in names


def test_repeated_processing_keeps_original_and_latest_copy_only(tmp_path):
    import pandas as pd

    source = tmp_path / "data.csv"
    frame = pd.DataFrame({"a": [1, 2, 2, 3, None], "b": ["x", "y", "y", "z", "w"], "c": [1, 1, 1, 1, 1]})
    frame.to_csv(source, index=False)
    store = DatasetStore(tmp_path / "datasets")
    original = store.ingest(source, "data")
    artifacts = ArtifactStore(tmp_path / "artifacts")
    original_bytes = source.read_bytes()

    def context_for(dataset_id: str) -> ToolContext:
        profile = store.get_profile(dataset_id, True)
        broker = PrivacyBroker("aggregate", alias_map=build_alias_map(profile, "aggregate"))
        return ToolContext(
            dataset_id=dataset_id,
            store=store,
            artifacts=artifacts,
            broker=broker,
            locale="zh",
        )

    first = asyncio.run(execute("clean_data", {}, context_for(original.id)))
    assert first.ok, first.error
    first_id = first.wire["new_dataset_id"]
    first_path = Path(first.ui["copy_file_path"])
    assert first_path.exists()

    second = asyncio.run(execute("clean_data", {}, context_for(first_id)))
    assert second.ok, second.error
    second_id = second.wire["new_dataset_id"]
    second_path = Path(second.ui["copy_file_path"])
    assert second_path.exists()
    assert second_id != first_id
    ids = {item.id for item in store.list()}
    assert ids == {original.id, second_id}
    assert not first_path.exists()
    assert source.read_bytes() == original_bytes
    assert store.get(second_id).parent_id == original.id
    assert store.load_pandas(original.id).shape[0] == 5

    third = asyncio.run(execute("drop_columns", {"columns": ["b"]}, context_for(second_id)))
    assert third.ok, third.error
    third_id = third.wire["new_dataset_id"]
    assert {item.id for item in store.list()} == {original.id, third_id}
    assert not second_path.exists()
    assert "b" not in store.load_pandas(third_id).columns
    assert "b" in store.load_pandas(original.id).columns


def test_drop_columns_creates_copy_and_preserves_original(tmp_path):
    import pandas as pd

    store = DatasetStore(tmp_path / "datasets")
    frame = pd.DataFrame(
        {
            "feature_a": [1, 2, 3, 4],
            "feature_b": [4, 3, 2, 1],
            "keep": ["a", "b", "c", "d"],
        }
    )
    meta = store.ingest_frame(frame, "feature data")
    profile = store.get_profile(meta.id, True)
    artifacts = ArtifactStore(tmp_path / "artifacts")
    broker = PrivacyBroker("aggregate", alias_map=build_alias_map(profile, "aggregate"))
    drop_ctx = ToolContext(
        dataset_id=meta.id,
        store=store,
        artifacts=artifacts,
        broker=broker,
        locale="zh",
    )

    result = asyncio.run(execute("drop_columns", {"columns": ["feature_a"]}, drop_ctx))
    assert result.ok, result.error
    assert result.wire["original_unchanged"] is True
    assert result.wire["removed_columns"] == ["feature_a"]
    assert store.load_pandas(meta.id).equals(frame)
    assert list(store.load_pandas(result.wire["new_dataset_id"]).columns) == ["feature_b", "keep"]
    assert result.ui["new_dataset"]["parent_id"] == meta.id
    assert result.ui["clean_report"]["changes"][0]["columns"] == ["feature_a"]
    assert len(result.artifacts) == 2

    invalid = asyncio.run(execute("drop_columns", {"columns": ["feature_a", "feature_b", "keep"]}, drop_ctx))
    assert not invalid.ok
    invalid_shape = asyncio.run(execute("drop_columns", ["feature_a"], drop_ctx))
    assert not invalid_shape.ok


def test_cleaning_raises_quality_on_dirty_data(tmp_path):
    import numpy as np
    import pandas as pd

    store = DatasetStore(tmp_path / "datasets")
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(
        {
            "缺失列": [None] * 40 + list(range(64)),
            "异常列": list(rng.normal(0, 1, 100)) + [80.0, -80.0, 90.0, 100.0],
            "常量列": [1] * 104,
        }
    )
    frame = pd.concat([frame, frame.head(6)], ignore_index=True)
    meta = store.ingest_frame(frame, "dirty")
    profile = store.get_profile(meta.id, True)
    artifacts = ArtifactStore(tmp_path / "artifacts")
    broker = PrivacyBroker("aggregate", alias_map=build_alias_map(profile, "aggregate"))
    clean_ctx = ToolContext(
        dataset_id=meta.id,
        store=store,
        artifacts=artifacts,
        broker=broker,
        locale="zh",
    )
    result = asyncio.run(execute("clean_data", {}, clean_ctx))
    assert result.ok, result.error
    report = result.ui["clean_report"]
    assert report["quality_after"] > report["quality_before"] + 10
    assert report["duplicates_after"] == 0
    assert report["missing_pct_after"] == 0

    kinds = {change["kind"] for change in report["changes"]}
    assert {"fill_missing", "drop_constant", "dedupe", "outliers"} <= kinds

    cleaned = store.get_profile(result.wire["new_dataset_id"], True)
    codes = {issue.code for issue in cleaned.issues}
    assert "high_missing" not in codes
    assert "outliers" not in codes
    assert cleaned.duplicate_rows == 0
    assert len(result.artifacts) >= 2

    cleaned_frame = store.load_pandas(result.wire["new_dataset_id"])
    median = float(cleaned_frame["缺失列"].median())
    assert median > 0
    assert int((cleaned_frame["缺失列"] == median).sum()) >= 40


def test_cleaning_column_scope_and_mixed_numeric_values(tmp_path):
    import pandas as pd

    store = DatasetStore(tmp_path / "datasets")
    frame = pd.DataFrame(
        {
            "selected_constant": [1, 1, 1, 1],
            "unselected_constant": ["keep"] * 4,
            "mixed": ["10", "bad-value", None, "20"],
        }
    )
    meta = store.ingest_frame(frame, "mixed columns")
    profile = store.get_profile(meta.id, True)
    artifacts = ArtifactStore(tmp_path / "artifacts")
    broker = PrivacyBroker("aggregate", alias_map=build_alias_map(profile, "aggregate"))
    clean_ctx = ToolContext(
        dataset_id=meta.id,
        store=store,
        artifacts=artifacts,
        broker=broker,
        locale="zh",
    )

    result = asyncio.run(
        execute(
            "clean_data",
            {
                "columns": ["selected_constant", "mixed"],
                "missing": "median",
                "duplicates": False,
                "drop_constant": True,
                "outlier": "none",
            },
            clean_ctx,
        )
    )

    assert result.ok, result.error
    copied = store.load_pandas(result.wire["new_dataset_id"])
    assert list(copied.columns) == ["unselected_constant", "mixed"]
    assert copied.loc[1, "mixed"] == "bad-value"
    assert pd.isna(copied.loc[2, "mixed"])
    assert "skipped_mixed_type:mixed" in result.wire["notes"]
    assert store.load_pandas(meta.id).equals(frame)


def test_charts_are_memory_only_until_user_saves(tmp_path):
    import plotly.graph_objects as go

    store = ArtifactStore(tmp_path / "artifacts")
    chart = store.save(
        dataset_id="d1",
        kind="chart",
        title={"zh": "图", "en": "Chart"},
        fig=go.Figure(go.Bar(x=[1, 2], y=[3, 4])),
    )
    chart_path = tmp_path / "artifacts" / f"{chart.id}.json"
    assert not chart_path.exists()
    assert store.get(chart.id) is not None
    assert [a.id for a in store.list("d1")] == [chart.id]

    table = store.save(
        dataset_id="d1",
        kind="table",
        title={"zh": "表", "en": "Table"},
        table={"columns": ["a"], "rows": [[1]]},
    )
    assert (tmp_path / "artifacts" / f"{table.id}.json").exists()

    saved = store.persist(chart.id)
    assert saved is not None
    assert chart_path.exists()
    assert sorted(a.id for a in store.list("d1")) == sorted([chart.id, table.id])

    reloaded = ArtifactStore(tmp_path / "artifacts")
    assert reloaded.get(chart.id) is not None
    assert reloaded.get(table.id) is not None


def test_optimize_selection(ctx: ToolContext):
    result = run(
        ctx,
        "optimize_selection",
        value_column="销售额",
        cost_column="广告投入",
        budget=2000,
        max_items=20,
    )
    assert result.wire["selected_count"] > 0
    assert result.wire["selected_count"] <= 20
    assert result.wire["total_cost"] <= 2000 + 1e-6
    assert result.wire["total_value"] > 0
    assert len(result.artifacts) >= 2


def test_optimize_selection_respects_cap_and_skips_negative_value(tmp_path):
    import pandas as pd

    store = DatasetStore(tmp_path / "datasets")
    frame = pd.DataFrame(
        {
            "candidate": ["good-a", "loss", "good-b", "best"],
            "value": [10.0, -100.0, 5.0, 20.0],
            "cost": [1.0, 1.0, 2.0, 5.0],
        }
    )
    meta = store.ingest_frame(frame, "selection")
    profile = store.get_profile(meta.id, True)
    artifacts = ArtifactStore(tmp_path / "artifacts")
    broker = PrivacyBroker("aggregate", alias_map=build_alias_map(profile, "aggregate"))
    selection_ctx = ToolContext(
        dataset_id=meta.id,
        store=store,
        artifacts=artifacts,
        broker=broker,
        locale="zh",
    )

    limited = asyncio.run(
        execute(
            "optimize_selection",
            {
                "value_column": "value",
                "cost_column": "cost",
                "budget": 20,
                "max_items": 1,
                "label_column": "candidate",
            },
            selection_ctx,
        )
    )
    assert limited.ok, limited.error
    assert limited.wire["selected_count"] == 1
    assert limited.wire["total_value"] == 20
    assert limited.wire["total_cost"] == 5
    assert limited.ui["table"]["rows"][0][1] == "best"

    unlimited = asyncio.run(
        execute(
            "optimize_selection",
            {
                "value_column": "value",
                "cost_column": "cost",
                "budget": 20,
                "label_column": "candidate",
            },
            selection_ctx,
        )
    )
    assert unlimited.ok, unlimited.error
    assert unlimited.wire["selected_count"] == 3
    assert unlimited.wire["total_value"] == 35
    assert unlimited.wire["total_cost"] == 8
    assert "loss" not in [row[1] for row in unlimited.ui["table"]["rows"]]


def test_clean_data_always_creates_a_copy(tmp_path):
    import pandas as pd

    store = DatasetStore(tmp_path / "datasets")
    meta = store.ingest_frame(pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]}), "already clean")
    profile = store.get_profile(meta.id, True)
    artifacts = ArtifactStore(tmp_path / "artifacts")
    broker = PrivacyBroker("aggregate", alias_map=build_alias_map(profile, "aggregate"))
    clean_ctx = ToolContext(
        dataset_id=meta.id,
        store=store,
        artifacts=artifacts,
        broker=broker,
        locale="zh",
    )
    result = asyncio.run(execute("clean_data", {}, clean_ctx))
    assert result.ok, result.error
    assert "copy_only" in result.wire["actions"]
    assert len(store.list()) == 2
    assert store.list()[0].name.endswith("清洗后")


def test_clean_removes_duplicates_introduced_by_imputation(tmp_path):
    import pandas as pd

    store = DatasetStore(tmp_path / "datasets")
    frame = pd.DataFrame(
        {
            "a": [1, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            "b": [None, 5, 5, 5, 5, 5, 6, 7, 8, 9],
        }
    )
    meta = store.ingest_frame(frame, "dirty")
    profile = store.get_profile(meta.id, True)
    artifacts = ArtifactStore(tmp_path / "artifacts")
    broker = PrivacyBroker("aggregate", alias_map=build_alias_map(profile, "aggregate"))
    clean_ctx = ToolContext(
        dataset_id=meta.id,
        store=store,
        artifacts=artifacts,
        broker=broker,
        locale="zh",
    )
    result = asyncio.run(execute("clean_data", {}, clean_ctx))
    assert result.ok, result.error
    assert any(action.startswith("dedupe_after_fill:") for action in result.wire["actions"])

    cleaned = store.get_profile(result.wire["new_dataset_id"])
    assert cleaned.duplicate_rows == 0
    assert cleaned.rows == 9


def test_clean_copy_written_beside_source(tmp_path):
    import pandas as pd

    source = tmp_path / "sales.csv"
    pd.DataFrame({"a": [1, 2, 3, None], "b": ["x", "y", "x", "z"]}).to_csv(source, index=False)
    store = DatasetStore(tmp_path / "datasets")
    meta = store.ingest(source, "sales")
    profile = store.get_profile(meta.id, True)
    artifacts = ArtifactStore(tmp_path / "artifacts")
    broker = PrivacyBroker("aggregate", alias_map=build_alias_map(profile, "aggregate"))
    clean_ctx = ToolContext(
        dataset_id=meta.id,
        store=store,
        artifacts=artifacts,
        broker=broker,
        locale="zh",
    )
    result = asyncio.run(execute("clean_data", {}, clean_ctx))
    assert result.ok, result.error

    from pathlib import Path

    copy_path = Path(result.ui["copy_file_path"])
    assert copy_path.exists()
    assert copy_path.parent == source.parent
    assert "（副本）" in copy_path.name
    assert store.get(result.wire["new_dataset_id"]).source_path == str(copy_path)


def test_forest_and_choice_tool(ctx: ToolContext):
    forest = run(ctx, "train_forest", target="是否复购", n_estimators=50, max_depth=4)
    assert forest.wire["task"] == "classification"
    assert forest.wire["metrics"]["accuracy"] is not None
    assert len(forest.artifacts) >= 3

    choices = run(
        ctx,
        "offer_choices",
        question="下一步想做什么？",
        options=[
            {"title": "按地区比较", "description": "看地区差异", "prompt": "按地区比较销售额"},
            {"title": "做回归", "description": "量化影响", "prompt": "对销售额做回归"},
            {"title": "看趋势", "description": "时间趋势", "prompt": "看销售额的时间趋势"},
        ],
    )
    assert len(choices.ui["choices"]["options"]) == 3
    assert choices.ui["choices"]["options"][0]["letter"] == "A"


def test_charts_and_artifacts(ctx: ToolContext):
    specs = [
        ("plot_histogram", {"column": "销售额"}),
        ("plot_qq", {"column": "销售额"}),
        ("plot_pp", {"column": "销售额"}),
        ("plot_mean_ci", {"value_column": "销售额", "group_column": "地区"}),
        ("plot_grouped_means", {"value_column": "销售额", "x_column": "地区", "group_column": "性别"}),
        ("plot_box", {"value_column": "销售额", "group_column": "地区"}),
        ("plot_scatter", {"x": "广告投入", "y": "销售额"}),
        ("plot_line", {"x": "订单日期", "y": "销售额"}),
        ("plot_missing", {}),
        ("plot_categorical", {"column": "品类"}),
        ("correlation_matrix", {}),
        ("plot_acf_pacf", {"column": "销售额"}),
    ]
    for name, args in specs:
        result = run(ctx, name, **args)
        assert result.artifacts, f"{name} produced no artifact"
        artifact = ctx.artifacts.get(result.artifacts[0])
        assert artifact is not None
        assert artifact.plotly is not None
        assert artifact.plotly["data"], f"{name} chart has no traces"


def test_regression_tree_mlp(ctx: ToolContext):
    reg = run(ctx, "fit_regression", target="销售额")
    assert reg.wire["r2"] is not None
    assert reg.artifacts
    assert "diagnostics" in reg.wire

    resid = run(ctx, "plot_residual", target="销售额")
    assert resid.artifacts

    tree = run(ctx, "train_tree", target="是否复购", features=["广告投入", "销售额", "满意度", "客单价"])
    assert tree.wire["task"] == "classification"
    assert tree.wire["metrics"]["accuracy"] is not None
    assert len(tree.artifacts) >= 3
    assert "rules_preview" in tree.wire

    mlp = run(ctx, "train_mlp", target="销售额", max_iter=120)
    assert mlp.wire["metrics"]["r2"] is not None


def test_timeseries_and_cluster(ctx: ToolContext):
    ts = run(
        ctx,
        "train_timeseries",
        time_column="订单日期",
        value_column="销售额",
        horizon=6,
        seasonal_period=7,
        aggregate="sum",
    )
    assert ts.wire["adf_p_value"] is not None
    assert ts.wire["order"] is not None
    assert ts.wire["seasonal_order"] is not None
    assert ts.wire["backtest_mape_pct"] is not None
    assert len(ts.artifacts) == 2

    dec = run(ctx, "plot_decomposition", time_column="订单日期", value_column="销售额")
    assert dec.artifacts

    cluster = run(ctx, "cluster", k=3)
    assert cluster.wire["silhouette"] is not None


def test_advanced_analysis(ctx: ToolContext):
    anova = run(ctx, "two_way_anova", value_column="销售额", factor_a="地区", factor_b="性别")
    assert anova.wire["interaction_significant"] is True
    assert any("×" in str(term["term"]) for term in anova.wire["terms"])

    pca = run(ctx, "pca_analysis", color_by="地区")
    assert len(pca.artifacts) == 3
    assert pca.wire["explained_pct"][0] > 0

    power = run(ctx, "power_analysis", effect_size=0.5)
    assert power.wire["required_n_per_group"] > 0

    vif = run(ctx, "vif_report")
    assert vif.wire["max_vif"] is not None

    ab = run(ctx, "ab_test", group_column="性别", success_column="是否复购")
    assert len(ab.wire["groups"]) == 2
    assert ab.wire["p_value"] is not None


def test_second_wave_charts(ctx: ToolContext):
    specs = [
        ("plot_violin", {"value_column": "销售额", "group_column": "地区"}),
        ("plot_ecdf", {"column": "销售额"}),
        ("plot_hexbin", {"x": "广告投入", "y": "销售额"}),
        ("plot_pairplot", {"columns": ["广告投入", "销售额"]}),
        ("plot_mosaic", {"a": "地区", "b": "性别"}),
        ("plot_calendar", {"time_column": "订单日期", "value_column": "销售额", "agg": "sum"}),
        ("plot_roc", {"target": "是否复购"}),
        ("plot_pr", {"target": "是否复购"}),
        ("plot_calibration", {"target": "是否复购"}),
        ("plot_learning_curve", {"target": "是否复购"}),
        ("plot_cluster_diagnostics", {"k_max": 5}),
        ("plot_influence", {"target": "销售额"}),
        ("plot_ridgeline", {"value_column": "销售额", "group_column": "地区"}),
        ("plot_raincloud", {"value_column": "销售额", "group_column": "性别"}),
        ("plot_sankey", {"source": "地区", "target": "品类", "value_column": "销售额"}),
        ("plot_seasonal_subseries", {"time_column": "订单日期", "value_column": "销售额"}),
        ("plot_lag", {"column": "销售额", "lag": 1}),
        ("plot_pdp", {"target": "销售额", "feature": "广告投入"}),
        ("plot_permutation_importance", {"target": "销售额", "n_repeats": 3}),
        ("plot_gain_lift", {"target": "是否复购"}),
    ]
    for name, args in specs:
        result = run(ctx, name, **args)
        assert result.artifacts, f"{name} produced no artifact"
        artifact = ctx.artifacts.get(result.artifacts[0])
        assert artifact is not None and artifact.plotly and artifact.plotly["data"], name


def test_pii_values_never_reach_the_wire(ctx: ToolContext):
    blocked = asyncio.run(
        execute("compare_groups", {"value_column": "销售额", "group_column": "客户姓名"}, ctx)
    )
    assert not blocked.ok

    agg = asyncio.run(
        execute("aggregate", {"group_by": ["客户姓名"], "value_columns": ["销售额"]}, ctx)
    )
    assert not agg.ok

    detail = run(ctx, "describe_column", column="客户姓名")
    assert detail.wire["redacted"] is True
    assert detail.wire["column"] != "客户姓名"

    # row-level SQL (and OFFSET paging) is rejected before execution
    row_sql = asyncio.run(
        execute("sql_query", {"sql": "SELECT 客户姓名, 手机号, 销售额 FROM data LIMIT 3"}, ctx)
    )
    assert not row_sql.ok
    assert "仅允许聚合" in (row_sql.error or "")

    # PII columns are never allowed outside aggregate calls (WHERE / GROUP BY / projection)
    pii_where = asyncio.run(
        execute("sql_query", {"sql": "SELECT COUNT(*) FROM data WHERE 手机号 IS NOT NULL"}, ctx)
    )
    assert not pii_where.ok
    assert "PII" in (pii_where.error or "")

    # aggregate SQL executes, and PII column names never appear in the wire payload
    agg_sql = run(
        ctx,
        "sql_query",
        sql="SELECT COUNT(客户姓名) AS n_people, AVG(销售额) AS avg_sales FROM data",
    )
    payload = json.dumps(agg_sql.wire, ensure_ascii=False)
    assert "客户姓名" not in payload
    assert "手机号" not in payload
    assert agg_sql.wire["query_result"]["rows"]


def test_database_import_and_notebook(tmp_path):
    import sqlite3

    from dataagent.notebook import build_notebook
    from dataagent.sidecar import _read_sql
    from dataagent.store import DatasetStore
    from dataagent.trace import TraceStore

    db_path = tmp_path / "sales.db"
    connection = sqlite3.connect(db_path)
    connection.execute("CREATE TABLE sales (region TEXT, amount REAL)")
    connection.executemany(
        "INSERT INTO sales VALUES (?, ?)", [("east", 10.0), ("west", 20.0), ("east", 30.0)]
    )
    connection.commit()
    connection.close()

    frame, safe_url = _read_sql(f"sqlite:///{db_path.as_posix()}", "SELECT * FROM sales")
    assert len(frame) == 3
    assert safe_url.startswith("sqlite:///")

    store = DatasetStore(tmp_path / "datasets")
    meta = store.ingest_frame(frame, "db import", safe_url)
    assert meta.rows == 3 and meta.cols == 2

    trace = TraceStore(tmp_path / "traces")
    trace.append(meta.id, tool="describe_dataset", args={}, ok=True, summary="ok")
    assert len(trace.read(meta.id)) == 1

    notebook = build_notebook(
        dataset_id=meta.id,
        dataset_name="db import",
        storage_dir=tmp_path,
        backend_dir=tmp_path / "backend",
        traces=trace.read(meta.id),
    )
    assert notebook["nbformat"] == 4
    assert any("describe_dataset" in "".join(cell["source"]) for cell in notebook["cells"])


def test_privacy_sanitizer(ctx: ToolContext):
    broker = ctx.broker
    small = broker.sanitize({"n": 3, "mean": 1.2})
    assert small["suppressed"] is True

    rounded = broker.sanitize({"n": 100, "mean": 12345.6789})
    assert rounded["mean"] == 12350.0

    scrubbed = broker.sanitize({"n": 100, "phone": "13812345678", "note": "客户姓名 张伟"})
    text = json.dumps(scrubbed, ensure_ascii=False)
    assert "13812345678" not in text
    assert "客户姓名" not in text  # PII column names are replaced by local aliases
    assert "f5" in text
