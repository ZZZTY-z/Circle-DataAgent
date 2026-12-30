"""R13 close-out regressions for R5 residuals (H03, H04, M01).

Synthetic, offline and deterministic: no provider, network or real data.
"""
from __future__ import annotations

import json

from dataagent.agent.quality import evaluate_answer
from dataagent.agent.r12_contract import (
    _has_model_evaluation,
    _validate_group,
    validate_contract,
)


def _ev(name: str, payload: dict, eid: str = "E1") -> dict:
    return {
        "id": eid,
        "name": name,
        "ok": True,
        "content": json.dumps(payload, ensure_ascii=False),
    }


def _group_payload(
    *, metric: str, overall_sig: bool, posthoc: list[dict] | None = None,
    groups: list[dict] | None = None, overall_p: float | None = None,
    statistic: float = 10.0,
) -> dict:
    return {
        "value_column": metric,
        "group_column": "地区",
        "n_effective": 30,
        "n_excluded": 0,
        "n_missing": 0,
        "groups": groups or [
            {"group": "a", "mean": 1.0},
            {"group": "b", "mean": 2.0},
            {"group": "c", "mean": 3.0},
        ],
        "statistic": statistic,
        "p_value": overall_p if overall_p is not None else (0.01 if overall_sig else 0.2),
        "significant": overall_sig,
        "effect": {"name": "eta2", "value": 0.5},
        "posthoc": posthoc if posthoc is not None else [],
    }


def test_r13_h03_quality_binds_metric_and_overall_verdicts():
    sales = _ev("compare_groups", _group_payload(
        metric="销售额", overall_sig=True, posthoc=[
            {"a": "a", "b": "b", "p_adj": 0.8, "significant": False},
            {"a": "a", "b": "c", "p_adj": 0.01, "significant": True},
            {"a": "b", "b": "c", "p_adj": 0.2, "significant": False},
        ],
    ), "E1")
    profit = _ev("compare_groups", _group_payload(
        metric="利润", overall_sig=False, groups=[{"group": "x", "mean": 5.0}, {"group": "y", "mean": 4.0}],
        statistic=0.3, overall_p=0.6,
    ), "E2")
    evidence = [sales, profit]

    # Correct metric/verdict pairs pass; swapped conclusions are rejected.
    assert evaluate_answer("销售额整体差异显著。", evidence)["status"] == "passed"
    assert "unsupported_statistical_claim" in evaluate_answer("利润整体差异显著。", evidence)["issue_codes"]
    assert evaluate_answer("利润整体差异不显著。", evidence)["status"] == "passed"
    assert "statistical_claim_contradicts_evidence" in evaluate_answer(
        "销售额整体差异不显著。", evidence
    )["issue_codes"]
    # A two-group result is also its direct pairwise comparison.
    assert evaluate_answer("利润中，x 与 y 差异不显著。", evidence)["status"] == "passed"
    assert "unsupported_statistical_claim" in evaluate_answer(
        "利润中，x 与 y 差异具有统计学意义。", evidence
    )["issue_codes"]


def test_r13_h03_quality_binds_pair_and_adjusted_scope_inside_one_sentence():
    sales = _ev("compare_groups", _group_payload(
        metric="销售额", overall_sig=True, posthoc=[
            {"a": "a", "b": "b", "p_adj": 0.8, "significant": False},
            {"a": "a", "b": "c", "p_adj": 0.01, "significant": True},
            {"a": "b", "b": "c", "p_adj": 0.2, "significant": False},
        ],
    ))
    evidence = [sales]
    # Pair-level significance must not borrow the significant omnibus result.
    assert "unsupported_statistical_claim" in evaluate_answer(
        "销售额中，a 与 b 差异具有统计学意义（p=0.8）。", evidence
    )["issue_codes"]
    assert evaluate_answer("销售额中，a 与 b 差异不显著（p=0.8）。", evidence)["status"] == "passed"
    assert evaluate_answer("销售额中，a 与 c 差异具有统计学意义（p=0.01）。", evidence)["status"] == "passed"
    assert "unsupported_statistical_claim" in evaluate_answer(
        "销售额中，a 与 b 校正后差异显著（p=0.8）。", evidence
    )["issue_codes"]
    assert evaluate_answer("销售额中，a 与 c 校正后差异显著（p=0.01）。", evidence)["status"] == "passed"
    # A pair without an adjusted result cannot be claimed from the overall test.
    assert "unsupported_statistical_claim" in evaluate_answer(
        "销售额中，a 与 b 差异具有统计学意义，未校正 p=0.01。", evidence
    )["issue_codes"]
    # Clauses in one sentence are bound independently.
    mixed = (
        "销售额中，a 与 b 差异不显著（p=0.8），a 与 c 差异具有统计学意义（p=0.01），"
        "b 与 c 差异不显著（p=0.2），但整体差异不显著（p=0.01，统计量 10）。"
    )
    assert evaluate_answer(mixed, evidence)["issue_codes"] == ["statistical_claim_contradicts_evidence"]
    honest = mixed.replace("但整体差异不显著（p=0.01", "整体差异显著（p=0.01")
    assert evaluate_answer(honest, evidence)["status"] == "passed"


def test_r13_h04_group_contract_uses_shared_ranking_grammar():
    payload = _group_payload(
        metric="m", overall_sig=True, posthoc=[
            {"a": "a", "b": "b", "p_adj": 0.01, "significant": True},
            {"a": "a", "b": "c", "p_adj": 0.01, "significant": True},
            {"a": "b", "b": "c", "p_adj": 0.8, "significant": False},
        ],
    )
    contract = {"kind": "group_comparison", "metric": "m", "required": True, "exclusions": []}
    evidence = [_ev("compare_groups", payload)]
    head = (
        "有效样本 30 条。各组均值 a=1，b=2，c=3。效应量 0.5。"
        "a 与 b 差异具有统计学意义（p=0.01），a 与 c 差异具有统计学意义（p=0.01），"
        "b 与 c 差异不显著（p=0.8），整体差异显著（p=0.01，统计量 10）。"
    )
    tail = "这是探索性关联，不构成因果结论，未做插补。"
    base = head + tail
    assert _validate_group(base, evidence, contract) == []
    # Shared ranking grammar: guarded negation is not a winner claim.
    assert _validate_group(base + "不能认为 b 最高。", evidence, contract) == []
    # Postposed winner after a prior sentence binds to the named winner.
    assert _validate_group(base + "a 的汇总如下：1、2、3。最高的是 c。", evidence, contract) == []
    assert "winner_mismatch" in {
        x["code"] for x in _validate_group(base + "a 的汇总如下：1、2、3。最高的是 a。", evidence, contract)
    }
    assert "winner_mismatch" in {
        x["code"] for x in _validate_group(base + "b 最低。", evidence, contract)
    }


def test_r13_h04_group_contract_rejects_hedged_unique_winner_on_tie():
    groups = [{"group": "a", "mean": 2.0}, {"group": "b", "mean": 2.0}, {"group": "c", "mean": 1.0}]
    payload = _group_payload(metric="m", overall_sig=True, groups=groups, statistic=4.2)
    contract = {"kind": "group_comparison", "metric": "m", "required": True, "exclusions": []}
    evidence = [_ev("compare_groups", payload)]
    base = (
        "有效样本 30 条。各组均值 a=2，b=2，c=1。效应量 0.5。"
        "整体差异显著（p=0.01，统计量 4.2）。这是探索性关联，不构成因果结论，未做插补。"
    )
    assert _validate_group(base, evidence, contract) == []
    # An explicit tie is allowed.
    assert _validate_group(base + "a 与 b 并列最高。", evidence, contract) == []
    # A hedge cannot turn a tied maximum into a unique winner.
    for suffix in ("a 约为最高。", "其中 a 最高，仅作近似参考。", "b 最高。"):
        codes = {x["code"] for x in _validate_group(base + suffix, evidence, contract)}
        assert "unsupported_precise_ranking" in codes
    # Correct low extreme remains checkable while the high extreme is tied.
    assert _validate_group(base + "c 最低。", evidence, contract) == []
    assert "winner_mismatch" in {
        x["code"] for x in _validate_group(base + "a 最低。", evidence, contract)
    }


def test_r13_m01_empty_cv_and_ols_diagnostics_contract_boundaries():
    trained = {
        "metrics": {"roc_auc": 0.9, "accuracy": 0.9, "accuracy_minus_baseline": 0.2},
        "cv": [],
        "cv_scores": [],
    }
    assert _has_model_evaluation(trained) is False
    contract = {
        "kind": "predictive_model", "required": True,
        "go_live_policy": {"min_roc_auc": 0.7, "min_accuracy_gain": 0.1, "min_test_n": 20},
    }
    answer = "模型 AUC 0.9，准确率 0.9，较基线提升 0.2，可以上线；存在局限，需持续监控。"
    codes = {i["code"] for i in validate_contract(answer, [_ev("train_tree", trained)], contract)}
    assert "go_live_missing_validation" in codes
    # A holdout or non-empty CV satisfies the evaluation requirement.
    assert _has_model_evaluation({**trained, "n_test": 30}) is True
    assert _has_model_evaluation({**trained, "cv": {"r2_mean": 0.6}, "cv_scores": [0.5, 0.7]}) is True
    # OLS fit with residual diagnostics is a complete diagnostic result even without CV.
    ols = {
        "model": "OLS", "r2": 0.8, "metrics": {"r2": 0.8},
        "diagnostics": {"breusch_pagan_p": 0.4}, "n_train": 24, "cv": [],
    }
    assert _has_model_evaluation(ols) is True
