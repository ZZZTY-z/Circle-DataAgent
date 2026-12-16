from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from dataagent.agent.graph import _executed_block
from dataagent.agent.prompts import build_system_prompt
from dataagent.artifacts import ArtifactStore
from dataagent.config import settings
from dataagent.privacy import PrivacyBroker, build_alias_map
from dataagent.store import DatasetStore
from dataagent.tools.registry import ToolContext, execute


def _ctx(tmp_path, frame: pd.DataFrame, name: str = "demo") -> ToolContext:
    store = DatasetStore(tmp_path / "datasets")
    meta = store.ingest_frame(frame, name)
    profile = store.get_profile(meta.id, True)
    broker = PrivacyBroker("aggregate", alias_map=build_alias_map(profile, "aggregate"))
    return ToolContext(
        dataset_id=meta.id,
        store=store,
        artifacts=ArtifactStore(tmp_path / "artifacts"),
        broker=broker,
        locale="zh",
    )


def run(ctx: ToolContext, name: str, **args):
    result = asyncio.run(execute(name, args, ctx))
    assert result.ok, f"{name} failed: {result.error}"
    return result


def _drift_frame() -> pd.DataFrame:
    """Deterministic frame: 2023 rate 6/200, 2024 rate 18/200, plus a tiny 2022 period."""
    y = [0] * 200 + [0] * 200
    for i in range(6):
        y[i] = 1
    for i in range(18):
        y[200 + i] = 1
    dates = ["2023-06-15"] * 200 + ["2024-06-15"] * 200 + ["2022-01-05"] * 2
    y = y + [1, 0]
    return pd.DataFrame({"申请日期": dates, "是否逾期": y, "分数": np.linspace(0, 1, len(dates))})


def test_time_drift_binary_detects_drift_and_suppresses_small_period(tmp_path):
    ctx = _ctx(tmp_path, _drift_frame(), "信贷申请")
    res = run(ctx, "time_drift", time_column="申请日期", target="是否逾期")
    wire = res.wire
    assert wire["target_type"] == "binary"
    assert wire["period"] == "year"
    periods = {p["period"]: p for p in wire["periods"]}
    assert periods["2022"]["suppressed"] is True and "rate" not in periods["2022"]
    assert periods["2023"]["n"] == 200 and abs(periods["2023"]["rate"] - 0.03) < 1e-9
    assert periods["2024"]["n"] == 200 and abs(periods["2024"]["rate"] - 0.09) < 1e-9
    assert wire["drift"]["detected"] is True
    assert wire["drift"]["direction"] == "up"
    assert wire["test"]["method"] == "chi-square"
    assert wire["test"]["p_value"] < 0.05
    assert wire["first_last"]["first_period"] == "2023"
    assert wire["first_last"]["last_period"] == "2024"
    assert abs(wire["first_last"]["diff"] - 0.06) < 1e-9
    assert res.ui["table"]["columns"]


def test_time_drift_numeric_mean(tmp_path):
    rng = np.random.default_rng(11)
    frame = pd.DataFrame(
        {
            "月份": ["2023-03-01"] * 120 + ["2024-03-01"] * 120,
            "客单价": np.concatenate([rng.normal(50, 6, 120), rng.normal(62, 6, 120)]),
        }
    )
    ctx = _ctx(tmp_path, frame, "客单价")
    res = run(ctx, "time_drift", time_column="月份", target="客单价")
    wire = res.wire
    assert wire["target_type"] == "numeric"
    assert wire["drift"]["detected"] is True
    assert wire["drift"]["direction"] == "up"
    assert wire["first_last"]["relative_change"] > 0.1
    assert wire["test"]["method"] == "kruskal-wallis"


def test_time_drift_counts_only_without_target(tmp_path):
    ctx = _ctx(tmp_path, _drift_frame(), "信贷申请")
    res = run(ctx, "time_drift", time_column="申请日期")
    wire = res.wire
    assert wire["target"] is None and wire["target_type"] is None
    assert wire["drift"]["detected"] is False
    assert sum(p["n"] for p in wire["periods"]) == 402


def _model_frame() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    n = 480
    dates = pd.date_range("2023-01-01", periods=n, freq="D").astype(str)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    late = (pd.to_datetime(dates) >= "2023-12-01").astype(float)
    logit = -4.2 + 1.7 * x1 + 0.5 * x2 + 1.8 * late
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame({"申请时间": dates, "特征A": x1, "特征B": x2, "是否逾期": y})


def test_train_tree_time_split_auc_ap_and_positive_metrics(tmp_path):
    ctx = _ctx(tmp_path, _model_frame(), "逾期模型")
    res = run(
        ctx,
        "train_tree",
        target="是否逾期",
        features=["特征A", "特征B"],
        split="time",
        time_column="申请时间",
        class_weight="balanced",
        cv=3,
        max_depth=3,
        test_size=0.3,
    )
    wire = res.wire
    assert wire["split"] == "time" and wire["time_column"] == "申请时间"
    assert wire["cv"] is None
    assert any("跳过随机交叉验证" in w for w in wire["warnings"])
    m = wire["metrics"]
    assert m["positive_label"] == "1"
    assert 0 < m["positive_rate"] < 0.5  # out-of-time test fold is the drift period (enriched)
    assert "roc_auc" in m and "average_precision" in m
    assert "baseline_accuracy" in m and "baseline_ap" in m
    assert "precision_positive" in m and "recall_positive" in m
    assert "confusion_matrix" in m
    assert wire["n_train"] + wire["n_test"] == len(_model_frame())
    # out-of-time split: the test fold is the latest 30% of rows
    assert wire["n_test"] == int(round(len(_model_frame()) * 0.3))


def test_train_forest_random_cv_and_imbalance_metrics(tmp_path):
    ctx = _ctx(tmp_path, _model_frame(), "逾期模型")
    res = run(
        ctx,
        "train_forest",
        target="是否逾期",
        features=["特征A", "特征B"],
        task="classification",
        n_estimators=40,
        max_depth=4,
        cv=3,
        class_weight="balanced",
        test_size=0.25,
    )
    wire = res.wire
    assert wire["split"] == "random" and wire["class_weight"] == "balanced"
    cv = wire["cv"]
    assert cv is not None and cv["cv"] >= 2
    assert 0 <= cv["auc_mean"] <= 1 and "ap_mean" in cv and "auc_std" in cv
    m = wire["metrics"]
    assert "roc_auc" in m and "average_precision" in m
    assert m["baseline_accuracy"] > 0.7  # imbalanced target: accuracy baseline is high
    assert "accuracy" not in res.summary.split(":")[1][:9] or "auc=" in res.summary


def test_prompt_round6_contains_professional_rules():
    zh = build_system_prompt({"rows": 10}, "zh")
    for needle in [
        "领域不确定",
        "time_drift",
        "class_weight",
        "AP（PR-AUC）",
        "有效样本",
        "结构性缺失",
        "时间维度检查",
        "可执行",
    ]:
        assert needle in zh, f"missing {needle} in ZH prompt"
    en = build_system_prompt({"rows": 10}, "en")
    for needle in ["domain uncertain", "time_drift", "class_weight", "out-of-time", "valid sample"]:
        assert needle in en, f"missing {needle} in EN prompt"


def test_budget_defaults_and_executed_block_warns_when_low(monkeypatch):
    monkeypatch.setattr(settings, "max_tool_calls", 18)
    assert settings.max_steps == 16
    ns = SimpleNamespace(executed=[], tool_calls=16, locale="zh")
    block = _executed_block(ns)
    assert "工具调用上限 18 次" in block and "剩余 2 次" in block
    assert "offer_choices" in block
    ns2 = SimpleNamespace(executed=[], tool_calls=3, locale="zh")
    assert "预算仅剩" not in _executed_block(ns2)
    ns_en = SimpleNamespace(executed=[], tool_calls=17, locale="en")
    assert "left 1" in _executed_block(ns_en)
