"""R12-R5 synthetic regressions (offline; no provider, network or real data)."""
from __future__ import annotations

import json

from dataagent.agent.quality import _model_claim_support, evaluate_answer
from dataagent.agent.r12_claims import ranking_claims, ranking_subject, statistical_polarity
from dataagent.agent.r12_contract import (
    _exclusions_decision,
    _metric_for,
    _validate_group,
    build_task_contract,
    validate_contract,
)


def _evidence(name: str, payload: dict, **extra) -> dict:
    return {
        "id": "E1", "name": name, "ok": True,
        "content": json.dumps(payload, ensure_ascii=False), **extra,
    }


FIELDS = [
    {"name": "satisfaction", "dtype": "numeric", "status": "confirmed", "meaning": "满意度，-1表示未评价"},
    {"name": "margin_change", "dtype": "numeric", "status": "confirmed", "meaning": "利润变化"},
    {"name": "rating", "dtype": "numeric", "status": "confirmed", "meaning": "满意度，表示评分"},
]


def test_r5_h02_negative_code_is_field_scoped_not_sentence_global():
    # A new field-bearing clause changes the continuation target.
    codes, ambiguity = _exclusions_decision(
        "satisfaction", "比较满意度和利润变化。satisfaction 的 -1 表示未评价，margin_change 的 -1 表示有效值。", FIELDS, []
    )
    assert codes == [-1] and ambiguity is None
    # A later field keeps the rule attached to that field only.
    args = ("satisfaction", "比较满意度。satisfaction 的 -1 表示未评价，margin_change 同样以 -1 表示有效值。", FIELDS, [])
    codes, ambiguity = _exclusions_decision(*args)
    assert codes == [-1] and ambiguity is None
    codes, ambiguity = _exclusions_decision(
        "satisfaction", "satisfaction：-1 是有效评分；-1 表示未评价。", FIELDS, []
    )
    assert codes == [] and ambiguity and ambiguity["reason"] == "uncertain_or_conflicting_code_rule"
    # Negated missing wording is not an invalid-code rule.
    codes, ambiguity = _exclusions_decision(
        "satisfaction", "satisfaction 的 -1 不是未评价。", FIELDS, []
    )
    assert codes == [] and ambiguity is None


def test_r5_h02_ambiguous_or_conflicting_rule_refuses_to_guess():
    for message in (
        "satisfaction 的 -1 表示未评价，但也表示有效。",
        "satisfaction 和 margin_change 的 -1 都表示未评价。",
        "satisfaction 的 -1 到底是未评价还是有效值？",
        "满意度字段的 -1 可能表示未评价。",
    ):
        codes, ambiguity = _exclusions_decision("satisfaction", message, FIELDS, [])
        assert codes == [] and ambiguity and ambiguity["fields"]
    # Inferred/unknown semantics never become a hard code rule by themselves.
    fields = [{**FIELDS[1], "meaning": "利润变化，-1表示未评价", "status": "inferred"}]
    assert _exclusions_decision("margin_change", "比较 margin_change。", fields, [])[0] == []


def test_r5_h02_contract_exposes_ambiguity_and_b01_binds_the_right_metric():
    # Complete field identifiers are more specific than a shared business alias.
    fields = [
        {"name": "rating", "dtype": "numeric", "status": "confirmed", "meaning": "满意度"},
        {"name": "score", "dtype": "numeric", "status": "confirmed", "meaning": "满意度"},
        {"name": "satisfaction", "dtype": "numeric", "status": "confirmed", "meaning": "满意度，-1表示未评价"},
    ]
    assert _metric_for("请比较 satisfaction 和利润变化", fields, []) == "satisfaction"
    assert _metric_for("请比较各门店满意度", fields, []) is None
    contract = build_task_contract(
        "请比较 satisfaction 的差异。satisfaction 的 -1 可能表示未评价。", {"version": 1, "fields": fields}, [], "analysis", False
    )
    assert contract["kind"] == "group_comparison"
    assert contract.get("ambiguity", {}).get("fields") == ["satisfaction"]
    clean = build_task_contract(
        "请比较各地区的 margin_change，-1 是有效值。只有满意度，-1表示未评价。",
        {"version": 1, "fields": FIELDS}, [], "analysis", False,
    )
    assert clean["metric"] == "margin_change" and clean["value_column"] == "margin_change"
    assert clean["exclusions"] == []
    clean_rating = build_task_contract(
        "请比较各地区的 satisfaction，-1 表示未评价。",
        {"version": 1, "fields": FIELDS}, [], "analysis", False,
    )
    assert clean_rating["metric"] == "satisfaction" and clean_rating["value_column"] == "satisfaction"
    assert clean_rating["exclusions"] == [-1] and "ambiguity" not in clean_rating
    assert "ambiguity" not in clean


def test_r5_h03_polarity_is_not_borrowed_across_evidence_or_prose():
    positive = _evidence("compare_groups", {
        "statistic": 2.64, "p_value": 0.01, "significant": True,
        "groups": [{"g": "a", "mean": 1.0}, {"g": "b", "mean": 2.0}],
    })
    negative = _evidence("compare_groups", {
        "statistic": 0.2, "p_value": 0.78, "significant": False,
        "groups": [{"g": "a", "mean": 1.0}, {"g": "b", "mean": 1.1}],
    })
    assert statistical_polarity("整体差异显著。") == (True, False)
    assert statistical_polarity("整体差异不显著。") == (False, True)
    assert evaluate_answer("整体差异不显著。", [positive])["issue_codes"] == ["statistical_claim_contradicts_evidence"]
    # Mixed conflicting verdicts without a metric/pair to bind them are not
    # attributable: neither polarity may borrow the result that happens to
    # match.  Evidence-level binding is covered in the dedicated R13 test.
    assert evaluate_answer("整体差异显著。", [positive, negative])["issue_codes"] == ["unsupported_statistical_claim"]
    assert evaluate_answer("整体差异不显著。", [positive, negative])["issue_codes"] == ["unsupported_statistical_claim"]
    # Within one sentence, negated and positive clauses remain separately visible.
    assert statistical_polarity("调整后不显著，但另一模型显著。") == (True, True)
    assert evaluate_answer("调整后不显著，但另一模型显著。", [negative])["issue_codes"] == ["unsupported_statistical_claim"]


def test_r5_h03_contract_binds_overall_and_pair_verdicts_separately():
    def payload(*, overall_sig: bool, pair_sig: bool):
        return _evidence("compare_groups", {
            "value_column": "m", "n_effective": 30, "n_excluded": 0, "n_missing": 0,
            "groups": [{"group": "a", "mean": 1.0}, {"group": "b", "mean": 2.0}, {"group": "c", "mean": 3.0}],
            "statistic": 10.0, "p_value": 0.01 if overall_sig else 0.2,
            "significant": overall_sig, "effect": {"name": "eta2", "value": 0.5},
            "posthoc": [
                {"a": "a", "b": "b", "p_adj": 0.01 if pair_sig else 0.8, "significant": pair_sig},
                {"a": "a", "b": "c", "p_adj": 0.01 if overall_sig else 0.8, "significant": overall_sig},
                {"a": "b", "b": "c", "p_adj": 0.8, "significant": False},
            ],
        }, value_column="m")
    contract = {"kind": "group_comparison", "metric": "m", "required": True, "exclusions": []}
    head = "有效样本 30 条。各组均值 a=1，b=2，c=3。效应量 0.5。"
    tail = "这是探索性关联，不构成因果结论，未做插补。"
    # Honest global negative plus true adjusted pair, and reverse.
    honest_pair = f"{head}a与b差异具有统计学意义（p=0.01），a与c差异不显著（p=0.8），b与c差异不显著（p=0.8），但整体差异不显著（p=0.2，统计量 10）。{tail}"
    assert _validate_group(honest_pair, [payload(overall_sig=False, pair_sig=True)], contract) == []
    honest_overall = f"{head}a与b差异不显著（p=0.8），a与c差异具有统计学意义（p=0.01），b与c差异不显著（p=0.8），整体差异显著（p=0.01，统计量 10）。{tail}"
    assert _validate_group(honest_overall, [payload(overall_sig=True, pair_sig=False)], contract) == []
    # False global positive and false pair positive are both rejected.
    false_overall = honest_pair.replace("整体差异不显著（p=0.2", "整体差异具有统计学意义（p=0.2")
    assert "statistical_conclusion_mismatch" in {x["code"] for x in _validate_group(false_overall, [payload(overall_sig=False, pair_sig=True)], contract)}
    false_pair = honest_overall.replace("a与b差异不显著（p=0.8）", "a与b差异具有统计学意义（p=0.8）")
    assert "significance_mismatch" in {x["code"] for x in _validate_group(false_pair, [payload(overall_sig=True, pair_sig=False)], contract)}
    # A true claim about another pair cannot excuse a contradictory verdict on this pair.
    false_pair_neg = honest_overall.replace("b与c差异不显著（p=0.8）", "b与c差异具有统计学意义（p=0.8）")
    assert "significance_mismatch" in {x["code"] for x in _validate_group(false_pair_neg, [payload(overall_sig=True, pair_sig=False)], contract)}


def test_r5_h04_rank_direction_subject_and_hedge():
    state = {"top": [["a", 10], ["b", 9]], "approximation": {"unit": 1}, "top_distinguishable": False, "bottom_distinguishable": True}
    tied = [_evidence("aggregate", state)]
    # Approximation wording alone does not excuse a unique winner in a coarsened tie.
    assert evaluate_answer("三组约为 10、9，其中 a 最高，仅作近似参考。", tied)["issue_codes"] == ["unsupported_precise_ranking"]
    assert evaluate_answer("各组在显示精度下相同，无法区分最高组。", tied)["status"] == "passed"
    # True bottom flag cannot be used to approve a wrong-direction/wrong-subject claim.
    assert "unsupported_descriptive_ranking" in evaluate_answer("a 销售额最低。", tied)["issue_codes"]
    assert "unsupported_precise_ranking" in evaluate_answer("a 销售额最高。", tied)["issue_codes"]
    clear = [_evidence("aggregate", {**state, "top_distinguishable": True})]
    assert evaluate_answer("a 的销售额最高。", clear)["status"] == "passed"
    assert "unsupported_descriptive_ranking" in evaluate_answer("b 的销售额最高。", clear)["issue_codes"]
    assert len(ranking_claims("a 最高，b 最低。")) == 2


def test_r5_h04_postposed_winner_does_not_bind_prior_sentence_group():
    groups = ["a", "b"]
    for answer in ("a 的汇总如下：10、9。最高的是 b。", "a 的汇总如下：10、9。最低的是 a。", "a 的汇总如下，最高的是 b。"):
        claim = ranking_claims(answer)[0]
        assert ranking_subject(answer, claim, groups) == ("a" if claim["direction"] == "low" else "b")
    payload = {"top": [["b", 10], ["a", 9]], "approximation": None, "top_distinguishable": True, "bottom_distinguishable": True}
    contract = {"kind": "aggregate_ranking", "required": True, "required_slots": ["aggregate_values"]}
    evidence = [_evidence("aggregate", payload)]
    assert validate_contract("a 的汇总如下：10、9。最高的是 b。", evidence, contract) == []
    assert validate_contract("a 的汇总如下：10、9。最低的是 a。", evidence, contract) == []
    assert "winner_mismatch" in {x["code"] for x in validate_contract("a 的汇总如下：10、9。最高的是 a。", evidence, contract)}


def test_r5_m01_m02_model_metrics_split_fit_from_evaluated_performance():
    ols = [_evidence("fit_regression", {"metrics": {"r2": 0.92}, "n_train": 24})]
    factual, evaluated = _model_claim_support(ols)
    assert factual and not evaluated
    assert evaluate_answer("拟合 R²为0.92。", ols)["status"] == "passed"
    assert "unsupported_model_claim" in evaluate_answer("拟合 R²为0.92，模型表现优秀，可以上线。", ols)["issue_codes"]
    trained = [_evidence("train_tree", {"metrics": {"accuracy": 0.7}, "n_test": 12})]
    assert _model_claim_support(trained) == (True, True)
    assert evaluate_answer("模型表现良好，可以上线。", trained)["status"] == "passed"
    # Empty CV containers are not an evaluation (R13 M01 follow-up).
    empty_cv = [_evidence("train_tree", {"metrics": {"accuracy": 0.7}, "cv": [], "cv_scores": []})]
    assert _model_claim_support(empty_cv) == (True, False)
    assert "unsupported_model_claim" in evaluate_answer("模型表现良好，可以上线。", empty_cv)["issue_codes"]
    real_cv = [_evidence("train_tree", {"metrics": {"accuracy": 0.7}, "cv": {"r2_mean": 0.6}, "cv_scores": [0.5, 0.7]})]
    assert _model_claim_support(real_cv) == (True, True)
    # In-sample metric quoting still needs a real training result, not plot-only or bare prose.
    assert "unsupported_model_claim" in evaluate_answer("AUC为0.9。", [_evidence("plot_roc", {"auc": 0.9})])["issue_codes"]
    # Descriptive ranking from aggregate is not rejected merely because no test ran.
    agg = [_evidence("aggregate", {"top": [["a", 10], ["b", 9]], "approximation": {"unit": 1}, "top_distinguishable": True})]
    assert evaluate_answer("a 的销售额最高。", agg)["status"] == "passed"
    assert evaluate_answer("a 显著高于 b。", agg)["issue_codes"] == ["unsupported_statistical_claim"]
