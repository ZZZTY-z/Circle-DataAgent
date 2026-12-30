"""R12-R4 synthetic regressions (offline only, no real credentials/data)."""
from __future__ import annotations

import json

from dataagent.agent import graph
from dataagent.agent.quality import evaluate_answer
from dataagent.agent.r12_contract import (
    _metric_for,
    build_task_contract,
    contract_evidence_satisfied,
)
from dataagent.config import Settings


def _evidence(name: str, payload: dict, **extra) -> dict:
    return {
        "id": "E1", "name": name, "ok": True,
        "content": json.dumps(payload, ensure_ascii=False), **extra,
    }


def test_r4_statistical_claims_need_real_inference_and_respect_negation():
    bare = [_evidence("compare_groups", {
        "overall_p": 0.01, "significant": True,
        "groups": [{"g": "a", "rate": 0.24}, {"g": "b", "rate": 0.10}],
    })]
    # A model-authored p/significance without any test statistic is not an
    # inferential tool result.
    assert "unsupported_statistical_claim" in evaluate_answer("两组差异显著。", bare)["issue_codes"]
    positive = [_evidence("compare_groups", {
        "statistic": 2.64, "p_value": 0.01, "significant": True,
        "groups": [{"g": "a", "rate": 0.24}, {"g": "b", "rate": 0.10}],
    })]
    assert evaluate_answer("两组差异显著。", positive)["status"] == "passed"
    contradicted = evaluate_answer("两组差异不显著。", positive)
    assert "statistical_claim_contradicts_evidence" in contradicted["issue_codes"]
    # Explicit corrected verdict dominates the unadjusted p in the same record.
    corrected = [_evidence("compare_groups", {
        "statistic": 2.64, "p_value": 0.01, "adj_p": 0.08, "significant": False,
        "groups": [{"g": "a", "rate": 0.24}, {"g": "b", "rate": 0.10}],
    })]
    assert "unsupported_statistical_claim" in evaluate_answer("两组差异显著。", corrected)["issue_codes"]
    assert evaluate_answer("两组差异不显著。", corrected)["status"] == "passed"
    assert "unsupported_no_difference_claim" in evaluate_answer("两组没有差异。", corrected)["issue_codes"]


def test_r4_metric_binding_is_tiered_unique_and_versioned():
    fields = [
        {"name": "delivery_days", "dtype": "numeric", "status": "confirmed", "meaning": "签收天数"},
        {"name": "freight_cost", "dtype": "numeric", "status": "confirmed", "meaning": "运费"},
        {"name": "rating", "dtype": "numeric", "status": "confirmed", "meaning": "满意度"},
        {"name": "score", "dtype": "numeric", "status": "confirmed", "meaning": "满意度"},
        {"name": "rate", "dtype": "numeric", "status": "confirmed", "meaning": "转化率"},
        {"name": "delivery_rate", "dtype": "numeric", "status": "confirmed", "meaning": "送达率"},
    ]
    # Exact field identifiers use token boundaries and do not collide with a
    # longer identifier; the answer does not depend on declaration order.
    assert _metric_for("请比较 rate 的差异", fields, []) == "rate"
    assert _metric_for("请比较 delivery_rate 的差异", list(reversed(fields)), []) == "delivery_rate"
    # A complete confirmed meaning outranks a same-token business alias.
    assert _metric_for("请比较各承运商的签收天数", fields, []) == "delivery_days"
    assert _metric_for("更看重签收天数，请比较各承运商", fields, []) == "delivery_days"
    # Unknown business wording or duplicate confirmed meanings stay unbound.
    assert _metric_for("请比较各承运商的履约表现", fields, []) is None
    assert _metric_for("请比较各承运商的满意度", fields, []) is None
    contract = build_task_contract(
        "请比较各门店的满意度差异",
        {"version": 1, "fields": fields},
        [],
        "analysis",
        False,
        data_version="dv-7",
        semantic_version=4,
    )
    assert contract["kind"] == "group_comparison"
    assert contract["data_version"] == "dv-7"
    assert contract["semantic_version"] == 4


def test_r4_contract_requires_numeric_test_and_model_evaluation():
    group = {
        "version": 2, "kind": "group_comparison", "required": True,
        "metric": "satisfaction", "group_field": "store",
    }
    assert not contract_evidence_satisfied(
        [_evidence("compare_groups", {"overall_p": 0.01, "significant": True, "n_effective": 12})],
        group,
    )
    assert contract_evidence_satisfied(
        [_evidence("compare_groups", {
            "statistic": 16.4, "p_value": 0.000274, "significant": True, "n_effective": 12,
            "value_column": "satisfaction",
            "groups": [
                {"store": "a", "mean": 4.1667}, {"store": "b", "mean": 4.5833}, {"store": "c", "mean": 3.1667},
            ],
        })],
        group,
    )
    predictive = {"version": 2, "kind": "predictive_model", "required": True}
    # A metric-like self-report with no evaluation size is not sufficient.
    assert not contract_evidence_satisfied(
        [_evidence("train_tree", {"metrics": {"accuracy": 0.99}})], predictive
    )
    assert contract_evidence_satisfied(
        [_evidence("train_tree", {"metrics": {"accuracy": 0.7}, "n_test": 12})], predictive
    )


def test_r4_model_and_chart_claims_need_real_evidence_and_artifacts():
    bare = [_evidence("describe_dataset", {"rows": 24})]
    assert "unsupported_model_claim" in evaluate_answer("模型很准确，可以上线。", bare)["issue_codes"]
    assert "unsupported_chart_claim" in evaluate_answer("如图所示，模型表现更好。", bare)["issue_codes"]
    trained = [_evidence("train_tree", {"metrics": {"accuracy": 0.7}, "n_test": 12})]
    assert evaluate_answer("模型很准确。", trained)["status"] == "passed"
    assert "unsupported_chart_claim" in evaluate_answer("如图所示，模型表现良好。", trained)["issue_codes"]
    # A chart tool result without an accessible artifact is not enough.
    chart_no_artifact = [_evidence("plot_roc", {"auc": 0.7})]
    assert "unsupported_chart_claim" in evaluate_answer("如图所示，模型表现良好。", chart_no_artifact)["issue_codes"]
    chart = [trained[0], _evidence("plot_roc", {"auc": 0.7}, artifact_ids=["0123456789"])]
    assert evaluate_answer("如图所示，模型很准确。", chart)["status"] == "passed"


def test_r4_synthetic_dpapi_roundtrip_and_memory_only_failure(tmp_path, monkeypatch):
    import dataagent.config as config

    def fake_dpapi(raw: bytes, *, protect: bool) -> bytes:
        if protect:
            return b"protected::" + raw[::-1]
        if not raw.startswith(b"protected::"):
            raise OSError("bad vault")
        return raw[len(b"protected::"):][::-1]

    secret = "synthetic-r4-only-key-123"
    s = Settings.model_construct(
        storage_dir=tmp_path, llm_api_key=secret, llm_base_url="http://offline.invalid",
        llm_model="synthetic", llm_temperature=0.2, privacy_level="L0", locale="zh",
        max_steps=8, max_tool_calls=12, min_cell=5,
    )
    monkeypatch.setattr(config, "_dpapi", fake_dpapi)
    s.persist()
    assert s._credential_path().exists()
    assert secret.encode() not in s._credential_path().read_bytes()
    prefs = (tmp_path / "settings.json").read_text(encoding="utf-8")
    assert secret not in prefs and "llm_api_key" not in prefs
    loaded = Settings.model_construct(
        storage_dir=tmp_path, llm_api_key="", llm_base_url="", llm_model="",
        llm_temperature=0.2, privacy_level="L0", locale="zh", max_steps=8,
        max_tool_calls=12, min_cell=5,
    )
    loaded.load_persisted()
    assert loaded.llm_api_key == secret
    # An update replaces the vault and removing the key removes the vault.
    s.llm_api_key = secret + "-new"
    s.persist()
    loaded2 = Settings.model_construct(
        storage_dir=tmp_path, llm_api_key="", llm_base_url="", llm_model="",
        llm_temperature=0.2, privacy_level="L0", locale="zh", max_steps=8,
        max_tool_calls=12, min_cell=5,
    )
    loaded2.load_persisted()
    assert loaded2.llm_api_key == secret + "-new"
    assert secret not in loaded2._credential_path().read_bytes().decode("latin1")
    s.llm_api_key = ""
    s.persist()
    assert not s._credential_path().exists()

    # DPAPI failure for a NEW key must not downgrade it into settings.json.
    fresh = tmp_path / "new"
    fresh.mkdir()
    f = Settings.model_construct(
        storage_dir=fresh, llm_api_key="synthetic-new-secret", llm_base_url="http://offline.invalid",
        llm_model="synthetic", llm_temperature=0.2, privacy_level="L0", locale="zh",
        max_steps=8, max_tool_calls=12, min_cell=5,
    )
    monkeypatch.setattr(config, "_dpapi", lambda raw, *, protect: (_ for _ in ()).throw(OSError("no dpapi")))
    f.persist()
    assert "synthetic-new-secret" not in (fresh / "settings.json").read_text(encoding="utf-8")
    assert not f._credential_path().exists()
    assert f.llm_api_key == "synthetic-new-secret"


def test_r4_legacy_migration_failure_preserves_old_plaintext(tmp_path, monkeypatch):
    import dataagent.config as config

    old = "synthetic-legacy-only"
    (tmp_path / "settings.json").write_text(
        json.dumps({"llm_api_key": old, "llm_model": "synthetic-model"}), encoding="utf-8"
    )
    monkeypatch.setattr(config, "_dpapi", lambda raw, *, protect: (_ for _ in ()).throw(OSError("no dpapi")))
    s = Settings.model_construct(
        storage_dir=tmp_path, llm_api_key="", llm_base_url="http://offline.invalid",
        llm_model="", llm_temperature=0.2, privacy_level="L0", locale="zh",
        max_steps=8, max_tool_calls=12, min_cell=5,
    )
    s.load_persisted()
    assert s.llm_api_key == old
    s.persist()
    # The pre-existing legacy key survives an unavailable vault; no new key
    # is ever introduced there.
    assert json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))["llm_api_key"] == old
    assert not s._credential_path().exists()

    def ok_dpapi(raw: bytes, *, protect: bool) -> bytes:
        return raw[::-1] if protect else raw[::-1]

    monkeypatch.setattr(config, "_dpapi", ok_dpapi)
    s.llm_api_key = "synthetic-rotated-key"
    s.persist()
    assert s._credential_path().exists()
    assert "llm_api_key" not in (tmp_path / "settings.json").read_text(encoding="utf-8")
    reboot = Settings.model_construct(
        storage_dir=tmp_path, llm_api_key="", llm_base_url="", llm_model="",
        llm_temperature=0.2, privacy_level="L0", locale="zh", max_steps=8,
        max_tool_calls=12, min_cell=5,
    )
    reboot.load_persisted()
    assert reboot.llm_api_key == "synthetic-rotated-key"
