"""Round-10 focused synthetic regressions (no real data, no paid API)."""
from __future__ import annotations

import asyncio
import ast
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dataagent.artifacts import ArtifactStore
from dataagent.consent import ConsentDenied, ConsentError, ConsentManager, _sha, build_preview_text
from dataagent.models import ToolResult
from dataagent.privacy import AliasMap, AuditLog, PrivacyBroker, build_alias_map
from dataagent.store import DatasetStore
from dataagent.tools import registry
from dataagent.tools.registry import ToolContext, execute, openai_tools


@pytest.fixture(scope="module")
def w(tmp_path_factory):
    root = tmp_path_factory.mktemp("r10")
    rng = np.random.default_rng(7)
    n = 400
    f1 = rng.normal(size=n)
    f2 = rng.normal(size=n)
    target = np.where(rng.random(n) < 0.20, "流失", "留存").astype(object)
    mask = n - 53
    target[mask:] = np.nan
    groups = np.array(["甲部", "乙部", "丙部", "丁部"])[np.arange(n) % 4]
    code = np.where(np.arange(n) % 2 == 0, 1809, 1810)
    df = pd.DataFrame(
        {
            "年龄": (35 + 8 * f1).round(1),
            "收入": (8000 + 1500 * f2).round(2),
            "地区": groups,
            "组码": code,
            "是否流失": target,
        }
    )
    store = DatasetStore(root / "datasets")
    meta = store.ingest_frame(df, "合成流失测试")
    profile = store.get_profile(meta.id, True)
    return {"root": root, "store": store, "meta": meta, "profile": profile, "df": df}


def _ctx(w, level="L2"):
    broker = PrivacyBroker(level, alias_map=build_alias_map(w["profile"], level))
    return ToolContext(
        dataset_id=w["meta"].id,
        store=w["store"],
        artifacts=ArtifactStore(w["root"] / "artifacts"),
        broker=broker,
        locale="zh",
    )


def _run(ctx, name, **args):
    result = asyncio.run(execute(name, args, ctx))
    assert result.ok, f"{name}: {result.error}"
    return result


# ---------------------------------------------------------------- R10-03
def test_clean_data_never_auto_imputes_or_clips_target(w):
    ctx = _ctx(w)
    before = w["df"]["是否流失"]
    assert int(before.isna().sum()) == 53
    result = _run(ctx, "clean_data", missing="auto", outlier="clip")
    new_df = w["store"].load_pandas(result.wire["new_dataset_id"])
    after = new_df["是否流失"]
    assert int(after.isna().sum()) == 53
    assert set(after.dropna().astype(str)) == {"流失", "留存"}
    assert "是否流失" in result.wire["skipped_target_columns"]
    assert any(n.startswith("skipped_target:") for n in result.wire["notes"])
    assert any(c.get("kind") == "skipped_target" for c in result.wire["changes"])
    # non-target numeric columns are still cleaned
    assert int(new_df["年龄"].isna().sum()) == 0
    # explicit request is allowed for non-auto handling but flagged
    ctx2 = _ctx(w)
    r2 = _run(ctx2, "clean_data", missing="auto", outlier="none", allow_target_processing=True)
    d2 = w["store"].load_pandas(r2.wire["new_dataset_id"])
    assert int(d2["是否流失"].isna().sum()) == 0
    assert any("target" in str(k) for k in r2.wire["notes"]) or r2.wire.get("rules")


# ---------------------------------------------------------------- R10-02 / 02b
def test_value_aliases_never_corrupt_identifiers_numbers_or_raw_labels(w):
    ctx = _ctx(w, "L2")
    _run(ctx, "aggregate", group_by=["地区"], value_columns=["收入"], agg="mean")
    broker = ctx.broker
    am = broker.alias_map
    assert am.has_value_aliases
    raw = {
        "summary": "positive_class=流失; groups by 地区; skew=1809.966; p=0.59; AP=1.0; target=是否流失",
        "target": "是否流失",
        "positive_class": "流失",
        "top": [{"value": "甲部", "count": 100}, {"value": "流失", "count": 80}],
        "groups": [{"group": "甲部", "n": 100}],
        "skipped_target_columns": ["是否流失"],
    }
    safe = broker.sanitize(raw)
    text = json.dumps(safe, ensure_ascii=False)
    # structural identifiers survive intact
    assert safe["target"] == "是否流失"
    assert safe["skipped_target_columns"] == ["是否流失"]
    for raw_label in ("甲部", "乙部", "流失"):
        # raw labels do not survive as values (the characters inside the column name 是否流失 are fine)
        assert safe["positive_class"] != raw_label
        assert all(item["value"] != raw_label for item in safe["top"])
        assert safe["groups"][0]["group"] != "甲部"
    # numeric statistics are not partially aliased
    assert "1809.966" in safe["summary"]
    assert "0.59" in safe["summary"]
    assert "1.0" in safe["summary"]
    assert "cat_1809." not in text and "cat_1.0" not in text
    assert "是否cat_" not in text


def test_alias_map_boundaries_and_column_name_containing_label():
    am = AliasMap()
    am.add("是否流失", "是否流失")
    am.add("销售额", "销售额")
    am.add_value("流失", "cat_1")
    am.add_value("1809", "cat_2")
    am.add_value("0.59", "cat_3")
    assert am.scrub_value_text("是否流失") == "是否流失"
    assert am.scrub_value_text("地区=甲部") == "地区=甲部"
    assert "cat_1" in am.scrub_value_text("class=流失")
    assert am.scrub_value_text("skew=1809.966") == "skew=1809.966"
    # T7-F1: the low-level label scrubber still aliases numeric labels, while
    # broker prose/statistics use scrub_free_text and keep numeric values.
    assert am.scrub_value_text("p=0.59") == "p=cat_3"
    assert am.scrub_free_text("p=0.59") == "p=0.59"
    assert am.scrub_free_text("r=1, p=0") == "r=1, p=0"
    # ... but explicit label positions (value containers / value-derived keys)
    # still anonymise numeric codes.
    assert am.scrub_label_text("0.59") == "cat_3"
    assert am.scrub_label_text("1809") == "cat_2"

    am.add_value("0", "cat_4")
    am.add_value("1", "cat_5")
    broker = PrivacyBroker("L2", alias_map=am)
    safe = broker.sanitize(
        {
            "summary": "Pearson r=1, p=0, n=120",
            "positive_label": "0",
            "groups": [{"group": "1", "count": 60}, {"group": "0", "count": 60}],
            "1": {"mean": 3.5},
        }
    )
    assert safe["summary"] == "Pearson r=1, p=0, n=120"
    assert safe["positive_label"] == "cat_4"
    assert {item["group"] for item in safe["groups"]} == {"cat_4", "cat_5"}
    assert "cat_5" in safe and "1" not in safe
    assert am.to_real_name(am.to_wire_name("是否流失")) == "是否流失"


def test_executed_summary_is_sanitised_at_l1_and_l2(w, monkeypatch):
    from langchain_core.messages import AIMessage
    from dataagent.agent import graph
    from dataagent.trace import TraceStore

    for level in ("L1", "L2"):
        tool_ctx = _ctx(w, level)
        run_id = f"r10-executed-{level}"
        ctx = graph.RunContext(
            dataset_id=w["meta"].id,
            store=w["store"],
            artifacts=tool_ctx.artifacts,
            broker=tool_ctx.broker,
            audit=AuditLog(w["root"] / f"audit-executed-{level}"),
            locale="zh",
            run_id=run_id,
        )
        events: list[dict] = []
        ctx.emit = events.append
        monkeypatch.setitem(graph.RUNS, run_id, ctx)
        try:
            monkeypatch.setattr(graph, "TRACE", TraceStore(w["root"] / f"trace-executed-{level}"))
            update = asyncio.run(
                graph.tools_node(
                    {
                        "run_id": run_id,
                        "messages": [
                            AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "name": "plot_categorical",
                                        "args": {"column": "地区"},
                                        "id": "cat-1",
                                        "type": "tool_call",
                                    }
                                ],
                            )
                        ],
                    }
                )
            )
        finally:
            graph.RUNS.pop(run_id, None)
        message_text = update["messages"][0].content
        executed_block = graph._executed_block(ctx)
        tool_end = [e for e in events if e.get("type") == "tool_end"]
        assert tool_end and ctx.executed
        serialized = json.dumps(
            {
                "message": message_text,
                "executed": ctx.executed,
                "block": executed_block,
                "findings": update["findings"],
                "tool_end": tool_end,
            },
            ensure_ascii=False,
        )
        for label in ("甲部", "乙部", "丙部", "丁部"):
            assert label not in serialized
        assert ctx.executed[0]["summary"]
        assert ctx.executed[0]["summary"] in executed_block
    # L1 rounds decimals in sanitised text
    ctx1 = _ctx(w, "L1")
    ctx1.broker.install_label_aliases(w["df"])
    s = ctx1.broker.sanitize({"summary": "mean=123.456, p=0.59, top=甲部"})
    assert "123.456" not in s["summary"] and "0.59" not in s["summary"]
    assert "甲部" not in s["summary"]


# ---------------------------------------------------------------- R10-04
def test_positive_class_is_consistent_across_train_and_charts(w):
    ctx = _ctx(w, "L2")
    tree = _run(ctx, "train_tree", target="是否流失")
    assert tree.wire["positive_definition"] == "minority"
    assert tree.wire["positive_label"] in ("流失", "留存")
    assert abs(float(tree.wire["positive_rate"]) - 0.20) < 0.06
    for tool in ("plot_roc", "plot_pr", "plot_gain_lift"):
        r = _run(ctx, tool, target="是否流失")
        assert r.wire["positive_class"] == tree.wire["positive_label"]
        assert r.wire["positive_definition"] == tree.wire["positive_definition"]
    rp = _run(ctx, "plot_pr", target="是否流失")
    assert abs(float(rp.wire["positive_rate"]) - float(tree.wire["positive_rate"])) < 0.06
    # explicit class (inverse of minority) is respected and echoed
    other = "留存" if tree.wire["positive_label"] == "流失" else "流失"
    ctx2 = _ctx(w, "L2")
    r2 = _run(ctx2, "train_tree", target="是否流失", positive_label=other)
    assert r2.wire["positive_label"] == other and r2.wire["positive_definition"] == "explicit"
    # wire alias received from a sanitised tool result resolves back to the same real class
    ctx3 = _ctx(w, "L2")
    tr = _run(ctx3, "train_tree", target="是否流失")
    safe = ctx3.broker.wire_payload(tr)
    assert safe["positive_label"].startswith("cat_")
    ctx4 = _ctx(w, "L2")
    _run(ctx4, "aggregate", group_by=["地区"], agg="count")  # install same alias order
    r4 = _run(ctx4, "plot_pr", target="是否流失", model="logit", positive_label=safe["positive_label"])
    assert r4.wire["positive_class"] == tree.wire["positive_label"]
    assert r4.wire["positive_definition"] == "explicit"


def test_l1_wire_has_no_raw_positive_label(w):
    ctx = _ctx(w, "L1")
    r = _run(ctx, "plot_pr", target="是否流失")
    wire = ctx.broker.wire_payload(r)
    assert wire["positive_class"].startswith("cat_")
    assert wire["positive_class"] != "流失"


# ---------------------------------------------------------------- R10-05 / 06
def test_core_tools_then_discover_enables_groups_run_local(w):
    ctx = _ctx(w, "L1")
    core = {t["function"]["name"] for t in openai_tools("L1", ctx.enabled_groups)}
    assert "discover_tools" in core and len(core) <= 10
    assert "plot_histogram" not in core and "train_tree" not in core
    assert {"request_data_access", "offer_choices", "aggregate", "clean_data"} <= core
    r = _run(ctx, "discover_tools", categories=["chart"])
    assert "plot_histogram" in r.wire["newly_enabled"] or "chart" in r.wire["newly_enabled"]
    names = {t["function"]["name"] for t in openai_tools("L1", ctx.enabled_groups)}
    assert "plot_histogram" in names and "train_tree" not in names
    assert len(names) == 9 + 33
    assert _run(ctx, "plot_histogram", column="年龄").ok
    # another run does not inherit the enabled set
    other = _ctx(w, "L1")
    other_names = {t["function"]["name"] for t in openai_tools("L1", other.enabled_groups)}
    assert "plot_histogram" not in other_names
    # query search also enables matched categories
    rq = _run(other, "discover_tools", query="train_tree")
    assert "model" in other.enabled_groups and "train_tree" in {t["function"]["name"] for t in openai_tools("L1", other.enabled_groups)}
    # all original allowed tools are reachable by groups; sql never
    all_names = set(registry.CORE_TOOLS)
    for g in registry.TOOL_GROUP_CATEGORIES:
        all_names.update(registry.group_tool_names(g))
    # R13 added 10 controlled data-processing tools (filter/select/rename/
    # sort/compute/cast/bin/join/pivot/export); 62 + 10 = 72.
    assert len(all_names - {"discover_tools"}) == 72
    assert "sql_query" not in all_names
    assert "sql_query" not in {t["function"]["name"] for t in openai_tools("L1")}
    # legacy call stays full
    assert len(openai_tools("aggregate")) >= 50


def test_l0_never_gets_discover_and_cannot_execute_it(w):
    ctx = _ctx(w, "L0")
    l0_names = {t["function"]["name"] for t in openai_tools("L0", {"chart", "model"})}
    assert l0_names == (set(registry.SCHEMA_LEVEL_TOOLS) | set(registry.L0_LOCAL_TOOLS))
    assert "discover_tools" not in l0_names
    r = asyncio.run(execute("discover_tools", {"categories": ["chart"]}, ctx))
    assert not r.ok
    # R14: common chart tools are available locally at L0 (structural receipt
    # only); model/hypothesis tools stay blocked.
    assert "plot_histogram" in {t["function"]["name"] for t in openai_tools("L0", ctx.enabled_groups)}
    assert "train_tree" not in {t["function"]["name"] for t in openai_tools("L0", ctx.enabled_groups)}
    ctx2 = _ctx(w, "L0")
    r2 = asyncio.run(execute("train_tree", {"target": "是否流失"}, ctx2))
    assert not r2.ok


def _prompt_constants():
    path = Path(__file__).resolve().parents[1] / "dataagent" / "agent" / "prompts.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        n.targets[0].id: ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
    }


def test_prompt_dedup_thresholds_and_sql_removal():
    import tiktoken

    vals = _prompt_constants()
    for locale, key in (("zh", "SYSTEM_ZH"), ("en", "SYSTEM_EN")):
        template = vals[key]
        assert "{digest}" in template
        zh = locale == "zh"
        if zh:
            for needle in ("领域不确定", "time_drift", "class_weight", "AP（PR-AUC）", "有效样本", "结构性缺失", "时间维度检查", "positive_label"):
                assert needle in template, needle
            for sql in ("先用 SQL", "SQL 过滤", "用 SQL 过滤", "GROUP BY 分箱"):
                assert sql not in template, sql
            assert "sql_query" in template and "不可用" in template
        else:
            for needle in ("domain uncertain", "time_drift", "class_weight", "AP (PR-AUC)", "valid sample", "Structural missingness", "Time dimension"):
                assert needle.lower() in template.lower(), needle
            assert "SQL is unavailable" in template
        text = template.replace("{digest}", "{}")
        cl = len(tiktoken.get_encoding("cl100k_base").encode(text))
        o2 = len(tiktoken.get_encoding("o200k_base").encode(text))
        assert cl <= 6600 and o2 <= 5400, (locale, cl, o2)
    assert vals["SYSTEM_ZH"] != vals["SYSTEM_EN"]


# ---------------------------------------------------------------- R10-01
def test_issued_token_no_plaintext_and_revoke_still_blocks():
    root = Path(__import__("tempfile").mkdtemp())
    m = ConsentManager(root)
    grant = {
        "grant_id": "grant-syn", "request_id": "req-syn", "preview_sha256": "",
        "dataset_id": "ds", "version": "v1",
        "level": "L4", "fields": ["a"], "row_start": 0, "row_count": 1, "purpose": "x",
        "recipient": "r", "expires_at": "2099-01-01T00:00:00+00:00", "created_at": "2026-01-01T00:00:00+00:00",
        "revoked_at": None, "uses": 0,
    }
    text = build_preview_text({"disclosure_level": "L4", "rows": [{"a": "SYN-RAW-200275.5"}]})
    grant["preview_sha256"] = _sha(text)
    token = m._issue("run-1", grant, text)
    entry = m._issued[token]
    assert "preview_text" not in entry
    blob = json.dumps(m._issued, ensure_ascii=False)
    assert "SYN-RAW-200275.5" not in blob
    # verify works with the stored hash only
    m._grants.append(grant)
    ok = m.verify_export(token=token, serialized=text, recipient="r", dataset_id="ds", version="v1", run_id="run-1")
    assert ok["grant_id"] == "grant-syn"
    m.revoke("grant-syn")
    with pytest.raises(ConsentError) as ei:
        m.verify_export(token=token, serialized=text, recipient="r", dataset_id="ds", version="v1", run_id="run-1")
    assert ei.value.code == "grant_revoked"
    # expired / changed serialized also rejected without plaintext stored
    token2 = m._issue("run-1", grant, text)
    with pytest.raises(ConsentError) as ei2:
        m.verify_export(token=token2, serialized=text + "x", recipient="r", dataset_id="ds", version="v1", run_id="run-1")
    assert ei2.value.code in ("grant_revoked", "grant_expired", "payload_changed")


def test_previously_denied_checked_before_loading_data(w):
    root = Path(__import__("tempfile").mkdtemp())
    audit = AuditLog(root / "audit")
    m = ConsentManager(root / "consent", audit=audit, decision_timeout=1)
    m._denials.append({"dataset_id": w["meta"].id, "version": w["store"].version(w["meta"].id), "level": "L4", "fields": ["收入"], "recipient": "r", "purpose": "x", "request_id": "req-old", "denied_at": "2026-01-01T00:00:00+00:00", "reason_code": "user_denied"})

    class BombStore:
        def __getattr__(self, name):
            if name in ("load_pandas", "get_profile", "load_polars"):
                raise AssertionError(f"{name} must not be called for a previously denied request")
            return getattr(w["store"], name)

    events = []
    async def go():
        with pytest.raises(ConsentDenied) as ei:
            await m.request_access(store=BombStore(), dataset_id=w["meta"].id, fields=["收入"], level="L4", purpose="x", row_start=0, row_count=2, recipient="r", external_api=False, run_id="r1", emit=events.append)
        return ei.value
    err = asyncio.run(go())
    assert err.code == "previously_denied"
    assert events == [] and m.pending_requests() == []


# ---------------------------------------------------------------- t10 rework
def test_numeric_codes_do_not_corrupt_statistics_in_real_tools_node(tmp_path, monkeypatch):
    """T7-F1: 0/1 cell codes must not rewrite r=1 / p=0 in the real node path."""
    from langchain_core.messages import AIMessage
    from dataagent.agent import graph
    from dataagent.trace import TraceStore

    n = 120
    values = np.arange(n, dtype=float)
    frame = pd.DataFrame(
        {
            "自变量": values,
            "因变量": 2.0 * values + 1.0,
            "标记": np.arange(n) % 2,
        }
    )
    store = DatasetStore(tmp_path / "datasets")
    meta = store.ingest_frame(frame, "合成完全相关")
    profile = store.get_profile(meta.id, True)
    for level in ("L1", "L2"):
        broker = PrivacyBroker(level, alias_map=build_alias_map(profile, level))
        run_id = f"r10-numeric-stats-{level}"
        ctx = graph.RunContext(
            dataset_id=meta.id,
            store=store,
            artifacts=ArtifactStore(tmp_path / f"artifacts-{level}"),
            broker=broker,
            audit=AuditLog(tmp_path / f"audit-{level}"),
            locale="zh",
            run_id=run_id,
        )
        events: list[dict] = []
        ctx.emit = events.append
        monkeypatch.setitem(graph.RUNS, run_id, ctx)
        monkeypatch.setattr(graph, "TRACE", TraceStore(tmp_path / f"traces-{level}"))

        async def drive():
            first = await graph.tools_node(
                {
                    "run_id": run_id,
                    "messages": [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "test_relationship",
                                    "args": {"x": "自变量", "y": "因变量", "method": "pearson"},
                                    "id": "rel-1",
                                    "type": "tool_call",
                                }
                            ],
                        )
                    ],
                }
            )
            second = await graph.tools_node(
                {
                    "run_id": run_id,
                    "messages": [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "aggregate",
                                    "args": {"group_by": ["标记"], "value_columns": ["因变量"], "agg": "mean"},
                                    "id": "agg-1",
                                    "type": "tool_call",
                                }
                            ],
                        )
                    ],
                }
            )
            return first, second

        first, second = asyncio.run(drive())
        payload = json.loads(first["messages"][0].content)
        assert "r=1" in payload["summary"] and "p=0" in payload["summary"]
        assert "cat_" not in payload["summary"]
        assert ctx.executed[0]["summary"] == payload["summary"]
        assert "cat_" not in ctx.executed[0]["summary"]
        block = graph._executed_block(ctx)
        assert "r=1" in block and "p=0" in block and "cat_" not in block
        assert first["findings"] and "cat_" not in first["findings"][0]
        ends = [e for e in events if e.get("type") == "tool_end"]
        assert ends[0]["summary"] == payload["summary"]
        assert "cat_" not in ends[0]["summary"]
        # Numeric coded group labels are still anonymised when emitted as labels.
        assert broker.alias_map.has_value_aliases
        group_payload = json.loads(second["messages"][0].content)
        group_text = json.dumps(group_payload, ensure_ascii=False)
        # Group rows expose anonymous group_N labels, never the raw 0/1 codes.
        assert '"group_' in group_text
        assert '["0",' not in group_text and '["1",' not in group_text


def test_compare_models_default_balanced_and_positive_fields(w):
    """T7-F2 / F3: default balanced logit pipeline works and top-level fields align."""
    ctx = _ctx(w, "L2")
    r = _run(ctx, "compare_models", target="是否流失", features=["年龄", "收入"])
    assert r.wire["positive_label"] in ("流失", "留存")
    assert r.wire["positive_definition"] == "minority"
    assert 0.0 < float(r.wire["positive_rate"]) < 1.0
    names = {item["model"] for item in r.wire["models"]}
    assert {"logit", "tree", "forest"} <= names
    for item in r.wire["models"]:
        assert item["metrics"]["positive_definition"] == r.wire["positive_definition"]
        assert "positive_rate" in item["metrics"]


def test_mlp_and_binary_charts_expose_positive_fields_at_top_level(w):
    """T7-F3: MLP and plot_roc/plot_calibration/plot_learning_curve share the contract."""
    ctx = _ctx(w, "L2")
    mlp = _run(ctx, "train_mlp", target="是否流失", features=["年龄", "收入"], hidden=[8], max_iter=60)
    assert mlp.wire["task"] == "classification"
    assert mlp.wire["positive_label"] in ("流失", "留存")
    assert mlp.wire["positive_definition"] == "minority"
    assert 0.0 < float(mlp.wire["positive_rate"]) < 1.0
    assert mlp.wire["metrics"]["positive_label"] == mlp.wire["positive_label"]
    for tool_name in ("plot_roc", "plot_calibration", "plot_learning_curve"):
        chart_ctx = _ctx(w, "L2")
        chart = _run(chart_ctx, tool_name, target="是否流失", features=["年龄", "收入"])
        assert chart.wire["positive_class"] in ("流失", "留存")
        assert chart.wire["positive_definition"] == "minority"
        assert 0.0 < float(chart.wire["positive_rate"]) < 1.0


class _ScriptedLLM:
    """No-network scripted model for graph/run_agent synthetic tests."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[list] = []
        self.tools: list[dict] = []

    def bind_tools(self, tools):
        self.tools = list(tools)
        return self

    async def astream(self, messages):
        self.calls.append(list(messages))
        index = min(len(self.calls) - 1, len(self.responses) - 1)
        yield self.responses[index]


def test_final_answer_gate_redacts_every_numeric_and_text_form(monkeypatch):
    """T8-F1: direct gate matrix incl CJK adjacency, equivalents and L3/L4 labels."""
    from types import SimpleNamespace
    from dataagent.agent import graph

    monkeypatch.setattr(graph, "llm_recipient", lambda: "syn-recipient")
    root = Path(__import__("tempfile").mkdtemp())
    m = ConsentManager(root)
    payload = {
        "disclosure_level": "L4",
        "rows": [
            {
                "合成高值": 200275.5,
                "合成整数": 42001,
                "合成小数": 0.25,
                "合成编号": "00123",
                "小整数": 7,
                "合成标签": "合成甲",
            }
        ],
    }
    text = build_preview_text(payload)
    grant = {
        "grant_id": "grant-syn-forms",
        "request_id": "req-syn-forms",
        "preview_sha256": _sha(text),
        "dataset_id": "ds-syn",
        "version": "v1",
        "level": "L4",
        "fields": ["合成高值"],
        "row_start": 0,
        "row_count": 1,
        "purpose": "x",
        "recipient": "syn-recipient",
        "expires_at": "2099-01-01T00:00:00+00:00",
        "created_at": "2026-01-01T00:00:00+00:00",
        "revoked_at": None,
        "uses": 0,
    }
    m._grants.append(grant)
    token = m._issue("run-gate", grant, text)
    events: list[dict] = []
    ctx = SimpleNamespace(
        disclosures={"call-syn": {"token": token, "request_id": "req-syn-forms", "grant_id": "grant-syn-forms"}},
        issued_previews=[{"call_id": "call-syn", "serialized": text}],
        consent=m,
        recipient="syn-recipient",
        dataset_id="ds-syn",
        store=SimpleNamespace(version=lambda _did: "v1"),
        run_id="run-gate",
        emit=events.append,
        tombstoned=set(),
    )
    answer = (
        "原值为200275.5元。编号为00123且裸00123。整数为42001。小整数为7。比例为0.25。"
        "组别为合成甲。等价写法200275.50、200,275.5、2.002755e5、42001.0也须隐藏。"
        "字母x200275.5y、下划线_42001_、百分号0.25%也须隐藏。"
        "合法聚合：有效样本数 323，p=0.075，均值 103.41，阈值 0.5。"
    )
    out = graph._gate_final_answer(ctx, answer)
    for raw in ("200275.5", "200275.50", "200,275.5", "2.002755e5", "x200275.5y", "_42001_", "0.25%", "00123", "42001", "小整数为7", "比例为0.25", "合成甲"):
        assert raw not in out, raw
    assert graph._RAW_VALUE_MASK in out
    legit = "合法聚合：有效样本数 323，p=0.075，均值 103.41，阈值 0.5。"
    assert legit in out
    # revoked grant: whole answer is replaced by tombstone, no form survives
    m.revoke("grant-syn-forms")
    tomb = graph._gate_final_answer(ctx, answer)
    assert "200275.5" not in tomb and "42001" not in tomb and "00123" not in tomb
    assert "disclosure_withdrawn" in tomb and any(
        e.get("type") == "consent_withdrawn" and e.get("reason_code") == "grant_revoked" for e in events
    )


def test_run_agent_approved_l4_redacts_final_answer_and_history(tmp_path, monkeypatch):
    """T8-F1 end-to-end: real tools_node approval -> real run_agent -> final gate."""
    from langchain_core.messages import AIMessage, AIMessageChunk
    from dataagent.agent import graph
    from dataagent.trace import TraceStore

    frame = pd.DataFrame(
        {
            "合成高值": [200275.5, 110.125, 120.25, 130.5, 140.75, 150.1, 160.2, 170.3],
            "合成编号": ["00123", "00456", "00789", "01000", "02345", "03456", "04567", "05678"],
            "合成整数": [42001, 42002, 42003, 42004, 42005, 42006, 42007, 42008],
            "合成小数": [0.25, 0.5, 0.75, 0.3, 0.4, 0.6, 0.7, 0.8],
            "小整数": [7, 8, 9, 10, 11, 12, 13, 14],
            "合成标签": ["合成甲", "合成乙", "合成丙", "合成丁", "合成甲", "合成乙", "合成丙", "合成丁"],
        }
    )
    store = DatasetStore(tmp_path / "datasets")
    meta = store.ingest_frame(frame, "合成授权回显")
    profile = store.get_profile(meta.id, True)
    artifacts = ArtifactStore(tmp_path / "artifacts")
    audit = AuditLog(tmp_path / "audit")
    consent = ConsentManager(
        tmp_path / "consent",
        audit=audit,
        decision_timeout=5,
        lineage=lambda did: store.get(did).parent_id,
    )
    monkeypatch.setattr(graph, "llm_recipient", lambda: "syn-fake|local")
    monkeypatch.setattr(graph, "TRACE", TraceStore(tmp_path / "traces"))
    answer = (
        "合成复核结论：原值为200275.5元；也写作200275.50、200,275.5、2.002755e5。"
        "编号为00123（裸00123）。整数为42001。小整数为7。小数比例为0.25。标签为合成甲。"
        "对照保留：n=123, p=0.075, mean=103.41。"
    )
    llm = _ScriptedLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "request_data_access",
                        "args": {
                            "level": "L4",
                            "fields": ["合成高值", "合成编号", "合成整数", "合成小数", "小整数", "合成标签"],
                            "purpose": "合成复核，核对已授权样本原值",
                            "row_start": 0,
                            "row_count": 1,
                        },
                        "id": "call-l4-syn",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessageChunk(content=answer),
        ]
    )
    monkeypatch.setattr(graph, "get_llm", lambda: llm)
    events: list[dict] = []
    run_id = "r10-e2e-approved"

    async def approve_when_pending():
        for _ in range(500):
            pending = consent.pending_requests()
            if pending:
                req = pending[0]
                consent.decide(
                    req["id"], decision="approve", preview_sha256=req["preview_sha256"], ttl_seconds=300
                )
                return
            await asyncio.sleep(0.01)
        raise AssertionError("disclosure request never became pending")

    async def drive():
        approver = asyncio.create_task(approve_when_pending())
        try:
            await graph.run_agent(
                run_id=run_id,
                dataset_id=meta.id,
                message="请复核这条合成样本原值",
                history=[],
                store=store,
                artifacts=artifacts,
                broker=PrivacyBroker("L2", alias_map=build_alias_map(profile, "L2")),
                audit=audit,
                locale="zh",
                emit=events.append,
                consent=consent,
                recipient="syn-fake|local",
                external_api=False,
            )
        finally:
            if not approver.done():
                approver.cancel()
            await asyncio.gather(approver, return_exceptions=True)

    asyncio.run(drive())
    done = [e for e in events if e.get("type") == "done"]
    assert len(done) == 1, [e.get("type") for e in events]
    final_message = done[0]["message"]
    assert "[已披露原值已隐藏]" in final_message
    for raw in ("200275.5", "200275.50", "200,275.5", "2.002755e5", "00123", "42001", "小整数为7", "比例为0.25", "合成甲"):
        assert raw not in final_message, raw
    assert "n=123, p=0.075, mean=103.41" in final_message
    token_events = [e for e in events if e.get("type") == "token"]
    assert token_events and all(e["text"] == final_message for e in token_events)
    assert done[0]["consent_approved"] == 1
    assert len(llm.calls) == 2
    # The approved raw ToolMessage bytes still enter the second model call untouched.
    second_call = llm.calls[1]
    tool_messages = [m for m in second_call if getattr(m, "type", "") == "tool"]
    assert tool_messages and "200275.5" in tool_messages[0].content
    # After the run the issued plaintext capability map and preview buffer are empty.
    assert consent._issued == {}
    for path in (tmp_path / "consent").rglob("*"):
        if path.is_file():
            state_text = path.read_text(encoding="utf-8")
            assert "200275.5" not in state_text and "00123" not in state_text


def test_derived_dataset_inherits_parent_disclosure_history_in_consent_and_run_agent(tmp_path, monkeypatch):
    """T8-F2: child dataset history is conservative through ConsentManager and graph."""
    from langchain_core.messages import AIMessage, AIMessageChunk
    from dataagent.agent import graph
    from dataagent.trace import TraceStore

    frame = pd.DataFrame({"合成数值": [10.0 + i for i in range(12)], "合成组": ["甲", "乙"] * 6})
    store = DatasetStore(tmp_path / "datasets")
    parent = store.ingest_frame(frame, "合成父集")
    unrelated = store.ingest_frame(frame, "合成无关集")
    consent = ConsentManager(
        tmp_path / "consent",
        lineage=lambda did: store.get(did).parent_id,
    )
    # Parent has a revoked disclosure grant: history must remain conservative.
    consent._grants.append(
        {
            "grant_id": "grant-parent",
            "dataset_id": parent.id,
            "version": store.version(parent.id),
            "revoked_at": "2026-01-01T00:00:00+00:00",
        }
    )
    child = store.derive(parent.id, store.load_pandas(parent.id), "派生")
    grandchild = store.derive(child.id, store.load_pandas(child.id), "再派生")
    assert store.get(child.id).parent_id == parent.id
    assert consent.has_disclosure_history(parent.id) is True
    assert consent.has_disclosure_history(child.id) is True
    assert consent.has_disclosure_history(grandchild.id) is True
    assert consent.has_disclosure_history(unrelated.id) is False

    # Direct _build_run_messages path with store lineage (even when the manager
    # has no lineage provider).
    plain = ConsentManager(tmp_path / "other-consent")
    plain._grants.append({"dataset_id": parent.id, "grant_id": "g", "revoked_at": "x"})
    from dataagent.models import ChatTurn

    history = [
        ChatTurn(role="user", content="之前的问题"),
        ChatTurn(role="assistant", content="未标记但含敏感原值 SYN-RAW-200275.5"),
        ChatTurn(role="user", content="继续"),
    ]
    built = graph._build_run_messages(
        broker=PrivacyBroker("L2"),
        history=history,
        message="继续分析子集",
        dataset_id=grandchild.id,
        consent=plain,
        store=store,
    )
    rendered = "\n".join(str(m.content) for m in built)
    assert "SYN-RAW-200275.5" not in rendered
    assert all(getattr(m, "type", "") != "ai" for m in built)
    # Unrelated new dataset still replays normal assistant history.
    built_unrelated = graph._build_run_messages(
        broker=PrivacyBroker("L2"),
        history=[ChatTurn(role="assistant", content="普通历史回答")],
        message="新问题",
        dataset_id=unrelated.id,
        consent=plain,
        store=store,
    )
    assert any(getattr(m, "type", "") == "ai" for m in built_unrelated)

    # Real run_agent on the derived dataset: unflagged assistant raw must not
    # reach the model request.
    llm = _ScriptedLLM([AIMessageChunk(content="好的，继续分析。")])
    monkeypatch.setattr(graph, "llm_recipient", lambda: "syn-fake|local")
    monkeypatch.setattr(graph, "get_llm", lambda: llm)
    monkeypatch.setattr(graph, "TRACE", TraceStore(tmp_path / "traces"))
    events: list[dict] = []
    asyncio.run(
        graph.run_agent(
            run_id="r10-f2-derived",
            dataset_id=grandchild.id,
            message="继续分析",
            history=history,
            store=store,
            artifacts=ArtifactStore(tmp_path / "artifacts"),
            broker=PrivacyBroker("L2"),
            audit=AuditLog(tmp_path / "audit"),
            locale="zh",
            emit=events.append,
            consent=consent,
            recipient="syn-fake|local",
            external_api=False,
        )
    )
    assert len(llm.calls) == 1
    request_text = "\n".join(str(m.content) for m in llm.calls[0])
    assert "SYN-RAW-200275.5" not in request_text
    assert any(e.get("type") == "done" for e in events)


# ---------------------------------------------------------------- t13 rework2
def test_g1_numeric_and_text_labels_never_leak_in_real_tools_node(tmp_path, monkeypatch):
    """G1 / R2: every label echoed by a summary, findings, executed or tool_end
    is label-position sanitised at aggregate/L1/L2; statistics stay numeric."""
    from langchain_core.messages import AIMessage
    from dataagent.agent import graph
    from dataagent.trace import TraceStore

    rng = np.random.default_rng(42)
    n = 120
    frame = pd.DataFrame(
        {
            "数值分组": np.arange(n) % 2,
            "数值分组B": np.where(np.arange(n) % 2 == 0, "北区", "南区"),
            "中文组": np.array(["甲部", "乙部"])[np.arange(n) % 2],
            "数值结局": rng.normal(50, 8, n) * (1 + 0.2 * (np.arange(n) % 2)),
            "是否购买": (np.arange(n) % 3 != 0).astype(int),
            "目标数值": (rng.random(n) < 0.25).astype(int),
        }
    )
    store = DatasetStore(tmp_path / "datasets")
    meta = store.ingest_frame(frame, "合成G1标签")
    profile = store.get_profile(meta.id, True)
    raw_text_labels = ("甲部", "乙部", "北区", "南区")
    raw_patterns = (
        re.compile(r"top=[01]\b"),
        re.compile(r"widest CI [01]\b"),
        re.compile(r"widest spread [01]\b"),
        re.compile(r"highest [01]-"),
        re.compile(r"A/B: [01]\b"),
        re.compile(r"positive=[01]\b"),
    )
    calls = [
        {"name": "plot_categorical", "args": {"column": "数值分组"}, "id": "g1-1", "type": "tool_call"},
        {"name": "plot_categorical", "args": {"column": "中文组"}, "id": "g1-2", "type": "tool_call"},
        {"name": "plot_mean_ci", "args": {"value_column": "数值结局", "group_column": "数值分组"}, "id": "g1-3", "type": "tool_call"},
        {"name": "plot_violin", "args": {"value_column": "数值结局", "group_column": "数值分组"}, "id": "g1-4", "type": "tool_call"},
        {"name": "plot_grouped_means", "args": {"value_column": "数值结局", "x_column": "数值分组", "group_column": "数值分组B"}, "id": "g1-5", "type": "tool_call"},
        {"name": "ab_test", "args": {"group_column": "数值分组", "success_column": "是否购买"}, "id": "g1-6", "type": "tool_call"},
        {"name": "plot_pr", "args": {"target": "目标数值"}, "id": "g1-7", "type": "tool_call"},
        {"name": "plot_calibration", "args": {"target": "目标数值"}, "id": "g1-8", "type": "tool_call"},
    ]
    for level in ("aggregate", "L1", "L2"):
        broker = PrivacyBroker(level, alias_map=build_alias_map(profile, level))
        run_id = f"r10-rework2-g1-{level}"
        ctx = graph.RunContext(
            dataset_id=meta.id,
            store=store,
            artifacts=ArtifactStore(tmp_path / f"artifacts-{level}"),
            broker=broker,
            audit=AuditLog(tmp_path / f"audit-{level}"),
            locale="zh",
            run_id=run_id,
        )
        events: list[dict] = []
        ctx.emit = events.append
        monkeypatch.setitem(graph.RUNS, run_id, ctx)
        monkeypatch.setattr(graph, "TRACE", TraceStore(tmp_path / f"traces-{level}"))
        out = asyncio.run(
            graph.tools_node(
                {"run_id": run_id, "messages": [AIMessage(content="", tool_calls=calls)]}
            )
        )
        payloads = []
        for message in out["messages"]:
            payload = json.loads(message.content)
            assert "error" not in payload, (level, message.name, payload)
            payloads.append(payload)
            summary = payload["summary"]
            for raw in raw_text_labels:
                assert raw not in summary, (level, message.name, summary)
            for pattern in raw_patterns:
                assert not pattern.search(summary), (level, message.name, summary)
        # Structured wire uses the very same anonymous labels.
        cat_num, cat_text = payloads[0], payloads[1]
        assert all(v["value"].startswith("cat_") for v in cat_num["categories"])
        assert all(v["value"].startswith("cat_") for v in cat_text["categories"])
        assert payloads[2]["widest_ci_group"].startswith("cat_")
        assert all(g["group"].startswith("cat_") for g in payloads[3]["groups"])
        present_cells = [c for c in payloads[4]["cells"] if not c.get("suppressed")]
        assert present_cells
        assert all(c["x"].startswith("cat_") and c["group"].startswith("cat_") for c in present_cells)
        assert payloads[4]["highest_cell"]["x"].startswith("cat_")
        assert payloads[4]["highest_cell"]["group"].startswith("cat_")
        assert payloads[5]["baseline"].startswith("cat_") and payloads[5]["variant"].startswith("cat_")
        assert all(g["group"].startswith("cat_") for g in payloads[5]["groups"])
        assert payloads[6]["positive_class"].startswith("cat_")
        assert payloads[7]["positive_class"].startswith("cat_")
        # Summary, executed, system block, findings and tool_end share the safe text.
        summaries = [p["summary"] for p in payloads]
        assert [e["summary"] for e in ctx.executed] == summaries
        block = graph._executed_block(ctx)
        ends = [e for e in events if e.get("type") == "tool_end"]
        assert [e["summary"] for e in ends] == summaries
        for safe in summaries:
            assert safe in block
            for raw in raw_text_labels:
                assert raw not in block
            for pattern in raw_patterns:
                assert not pattern.search(block), (level, block)
                assert not pattern.search(safe), (level, safe)
        for finding in out["findings"]:
            for raw in raw_text_labels:
                assert raw not in finding
            for pattern in raw_patterns:
                assert not pattern.search(finding), (level, finding)
        # L1 remains coarse; L2/aggregate keep controlled precision and statistics.
        if level == "L1":
            assert payloads[0]["summary"].endswith("(#%)")
            assert "#%" in payloads[5]["summary"]
        else:
            assert "50.0%" in payloads[0]["summary"]
            assert "A/B:" in payloads[5]["summary"] and "p=" in payloads[5]["summary"]
        graph.RUNS.pop(run_id, None)


def test_g2_compare_models_balanced_and_none_both_succeed(tmp_path):
    """G2: the plain class_weight='none' logit branch must not pass tuples to make_pipeline."""
    rng = np.random.default_rng(3)
    n = 120
    frame = pd.DataFrame(
        {
            "特征一": rng.normal(size=n),
            "特征二": rng.normal(size=n),
            "目标": np.where(rng.random(n) < 0.25, 1, 0),
        }
    )
    store = DatasetStore(tmp_path / "datasets")
    meta = store.ingest_frame(frame, "合成G2")
    profile = store.get_profile(meta.id, True)
    for weight in ("balanced", "none"):
        for models in (None, ["logit"]):
            broker = PrivacyBroker("L2", alias_map=build_alias_map(profile, "L2"))
            ctx = ToolContext(
                dataset_id=meta.id,
                store=store,
                artifacts=ArtifactStore(tmp_path / f"artifacts-{weight}-{models}"),
                broker=broker,
                locale="zh",
            )
            args = {"target": "目标", "features": ["特征一", "特征二"], "class_weight": weight}
            if models:
                args["models"] = models
            result = _run(ctx, "compare_models", **args)
            names = {item["model"] for item in result.wire["models"]}
            assert names == (set(models) if models else {"logit", "tree", "forest"})
            for item in result.wire["models"]:
                metrics = item["metrics"]
                assert isinstance(metrics["roc_auc"], float) and 0.0 <= metrics["roc_auc"] <= 1.0
                assert isinstance(metrics["average_precision"], float)
                assert 0.0 < float(metrics["positive_rate"]) <= 1.0
            assert result.wire["class_weight"] == weight
            assert result.wire["positive_definition"] in ("minority", "default_binary_flag")
            assert 0.0 < float(result.wire["positive_rate"]) <= 1.0


def test_t12_leading_dot_decimals_redacted_in_real_run_agent(tmp_path, monkeypatch):
    """T12-F1: approved 0.25 is masked in every omitted-integer form on the real run path."""
    from langchain_core.messages import AIMessage, AIMessageChunk
    from dataagent.agent import graph
    from dataagent.trace import TraceStore

    frame = pd.DataFrame(
        {
            "合成高值": [200275.5, 110.125, 120.25, 130.5, 140.75, 150.1, 160.2, 170.3],
            "合成小数": [0.25, 0.5, 0.75, 0.3, 0.4, 0.6, 0.7, 0.8],
        }
    )
    store = DatasetStore(tmp_path / "datasets")
    meta = store.ingest_frame(frame, "合成小数回显")
    profile = store.get_profile(meta.id, True)
    artifacts = ArtifactStore(tmp_path / "artifacts")
    audit = AuditLog(tmp_path / "audit")
    consent = ConsentManager(
        tmp_path / "consent",
        audit=audit,
        decision_timeout=5,
        lineage=lambda did: store.get(did).parent_id,
    )
    monkeypatch.setattr(graph, "llm_recipient", lambda: "syn-fake-dot|local")
    monkeypatch.setattr(graph, "TRACE", TraceStore(tmp_path / "traces"))
    answer = (
        "小数比例为.25；带符号+.25；尾零.250；科学.2500E0；常规0.25与0.2500。"
        "合法聚合：n=123, p=0.075, mean=103.41。"
    )
    llm = _ScriptedLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "request_data_access",
                        "args": {
                            "level": "L4",
                            "fields": ["合成小数"],
                            "purpose": "合成复核小数省略整数位写法",
                            "row_start": 0,
                            "row_count": 1,
                        },
                        "id": "call-l4-dot",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessageChunk(content=answer),
        ]
    )
    monkeypatch.setattr(graph, "get_llm", lambda: llm)
    events: list[dict] = []
    run_id = "r10-rework2-dot"

    async def approve_when_pending():
        for _ in range(500):
            pending = consent.pending_requests()
            if pending:
                req = pending[0]
                consent.decide(
                    req["id"], decision="approve", preview_sha256=req["preview_sha256"], ttl_seconds=300
                )
                return
            await asyncio.sleep(0.01)
        raise AssertionError("disclosure request never became pending")

    async def drive():
        approver = asyncio.create_task(approve_when_pending())
        try:
            await graph.run_agent(
                run_id=run_id,
                dataset_id=meta.id,
                message="请复核合成小数",
                history=[],
                store=store,
                artifacts=artifacts,
                broker=PrivacyBroker("L2", alias_map=build_alias_map(profile, "L2")),
                audit=audit,
                locale="zh",
                emit=events.append,
                consent=consent,
                recipient="syn-fake-dot|local",
                external_api=False,
            )
        finally:
            if not approver.done():
                approver.cancel()
            await asyncio.gather(approver, return_exceptions=True)

    asyncio.run(drive())
    done = [e for e in events if e.get("type") == "done"]
    assert len(done) == 1, [e.get("type") for e in events]
    final_message = done[0]["message"]
    assert final_message.count("[已披露原值已隐藏]") >= 6
    for raw in (".25", "+.25", ".250", ".2500E0", "0.25", "0.2500"):
        assert raw not in final_message, raw
    assert "n=123, p=0.075, mean=103.41" in final_message
    token_events = [e for e in events if e.get("type") == "token"]
    assert token_events and all(e["text"] == final_message for e in token_events)
    assert done[0]["consent_approved"] == 1
    assert len(llm.calls) == 2
    # Approved raw ToolMessage bytes still reach the second model call untouched.
    second_call = llm.calls[1]
    tool_messages = [m for m in second_call if getattr(m, "type", "") == "tool"]
    assert tool_messages and "0.25" in tool_messages[0].content


def test_r10_rework3_unicode_numeric_signs_direct_redaction_and_gate(tmp_path, monkeypatch):
    """R-T9-01: direct redact/gate normalize Unicode minus/plus signs before float."""
    from types import SimpleNamespace
    from dataagent.agent import graph

    monkeypatch.setattr(graph, "llm_recipient", lambda: "syn-unicode|local")
    payload = {
        "disclosure_level": "L4",
        "rows": [{"合成负值": -0.5, "合成负小": -0.25, "合成正小": 0.25}],
    }
    text = build_preview_text(payload)
    previews = [{"call_id": "call-unicode", "serialized": text}]
    leaks = (
        "-0.5",
        "-.5",
        "−0.5",  # U+2212
        "−.5",  # U+2212, omitted integer part
        "－0.5",  # U+FF0D fullwidth minus
        "－.5",  # U+FF0D, omitted integer part
        "﹣0.5",  # U+FE63 small hyphen-minus
        "−0.50",  # U+2212 with trailing zero
        "−5e−1",  # U+2212 in significand and exponent
        "－2.5e－1",  # U+FF0D in significand and exponent
        "+0.25",
        "＋0.25",  # U+FF0B fullwidth plus
        "2.5e－1",  # U+FF0D exponent sign for issued positive value
        "−0.25",
        "－.25",
    )
    legit = "合法聚合：n=123, p=0.075, mean=103.41, 正统计0.5, 负统计−0.75, 阈值+0.75。"
    answer = (
        "ASCII负值-0.5与-.5；Unicode负值−0.5与−.5；全角负值－0.5与－.5；"
        "兼容负号﹣0.5；尾零−0.50；科学计数−5e−1；全角科学－2.5e－1；"
        "正号原值+0.25、＋0.25、2.5e－1；负小值−0.25、－.25。"
    ) + legit

    out = graph._redact_disclosed_values(answer, previews)
    assert out.count(graph._RAW_VALUE_MASK) == len(leaks), out
    for raw in leaks:
        assert raw not in out, raw
    assert legit in out

    consent = ConsentManager(tmp_path / "consent")
    grant = {
        "grant_id": "grant-syn-unicode",
        "request_id": "req-syn-unicode",
        "preview_sha256": _sha(text),
        "dataset_id": "ds-syn-unicode",
        "version": "v1",
        "level": "L4",
        "fields": ["合成负值"],
        "row_start": 0,
        "row_count": 1,
        "purpose": "x",
        "recipient": "syn-unicode|local",
        "expires_at": "2099-01-01T00:00:00+00:00",
        "created_at": "2026-01-01T00:00:00+00:00",
        "revoked_at": None,
        "uses": 0,
    }
    consent._grants.append(grant)
    token = consent._issue("run-unicode", grant, text)
    events: list[dict] = []
    ctx = SimpleNamespace(
        disclosures={
            "call-unicode": {
                "token": token,
                "request_id": "req-syn-unicode",
                "grant_id": "grant-syn-unicode",
            }
        },
        issued_previews=previews,
        consent=consent,
        recipient="syn-unicode|local",
        dataset_id="ds-syn-unicode",
        store=SimpleNamespace(version=lambda _did: "v1"),
        run_id="run-unicode",
        emit=events.append,
        tombstoned=set(),
    )
    gated = graph._gate_final_answer(ctx, answer)
    assert gated == out
    assert legit in gated
    assert not events


def test_r10_rework3_unicode_minus_redacted_in_real_run_agent(tmp_path, monkeypatch):
    """R-T9-01 end-to-end: valid approved negative L4 values are masked in final answer."""
    from langchain_core.messages import AIMessage, AIMessageChunk
    from dataagent.agent import graph
    from dataagent.trace import TraceStore

    frame = pd.DataFrame(
        {"合成负值": [-0.5, -0.25, 0.75, 1.25, 2.5, -1.5, 3.25, 4.75]}
    )
    store = DatasetStore(tmp_path / "datasets")
    meta = store.ingest_frame(frame, "合成Unicode负号回显")
    profile = store.get_profile(meta.id, True)
    artifacts = ArtifactStore(tmp_path / "artifacts")
    audit = AuditLog(tmp_path / "audit")
    consent = ConsentManager(
        tmp_path / "consent",
        audit=audit,
        decision_timeout=5,
        lineage=lambda did: store.get(did).parent_id,
    )
    monkeypatch.setattr(graph, "llm_recipient", lambda: "syn-fake-unicode|local")
    monkeypatch.setattr(graph, "TRACE", TraceStore(tmp_path / "traces"))
    leaks = (
        "-0.5",
        "-0.25",
        "−0.5",
        "−.5",
        "－0.5",
        "－.5",
        "﹣0.5",
        "−0.50",
        "−5e−1",
        "−0.25",
        "－.25",
        "－2.5e－1",
    )
    ranges = (
        "区间0.25–0.5、0.25—0.5、0.25‐0.5、0.25‑0.5、0.25‒0.5、"
        "0.25―0.5与0.25 – 0.5。"
    )
    legit = "合法聚合：n=123, p=0.075, mean=103.41, 正统计0.5, 负统计−0.75。"
    answer = (
        "ASCII负值-0.5与-0.25；Unicode负值−0.5、−.5；全角负值－0.5、－.5；"
        "兼容负号﹣0.5；尾零−0.50；科学计数−5e−1、－2.5e－1；负小值−0.25、－.25。"
    ) + ranges + legit
    llm = _ScriptedLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "request_data_access",
                        "args": {
                            "level": "L4",
                            "fields": ["合成负值"],
                            "purpose": "合成复核Unicode负号回显",
                            "row_start": 0,
                            "row_count": 2,
                        },
                        "id": "call-l4-unicode",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessageChunk(content=answer),
        ]
    )
    monkeypatch.setattr(graph, "get_llm", lambda: llm)
    events: list[dict] = []
    run_id = "r10-rework3-unicode"

    async def approve_when_pending():
        for _ in range(500):
            pending = consent.pending_requests()
            if pending:
                req = pending[0]
                consent.decide(
                    req["id"],
                    decision="approve",
                    preview_sha256=req["preview_sha256"],
                    ttl_seconds=300,
                )
                return
            await asyncio.sleep(0.01)
        raise AssertionError("disclosure request never became pending")

    async def drive():
        approver = asyncio.create_task(approve_when_pending())
        try:
            await graph.run_agent(
                run_id=run_id,
                dataset_id=meta.id,
                message="请复核合成Unicode负值",
                history=[],
                store=store,
                artifacts=artifacts,
                broker=PrivacyBroker("L2", alias_map=build_alias_map(profile, "L2")),
                audit=audit,
                locale="zh",
                emit=events.append,
                consent=consent,
                recipient="syn-fake-unicode|local",
                external_api=False,
            )
        finally:
            if not approver.done():
                approver.cancel()
            await asyncio.gather(approver, return_exceptions=True)

    asyncio.run(drive())
    done = [e for e in events if e.get("type") == "done"]
    assert len(done) == 1, [e.get("type") for e in events]
    final_message = done[0]["message"]
    assert final_message.count("[已披露原值已隐藏]") == len(leaks), final_message
    for raw in leaks:
        assert raw not in final_message, raw
    assert ranges in final_message
    assert legit in final_message
    token_events = [e for e in events if e.get("type") == "token"]
    assert token_events and all(e["text"] == final_message for e in token_events)
    assert done[0]["consent_approved"] == 1
    assert len(llm.calls) == 2
    # Approved raw ToolMessage bytes still reach the second model call untouched.
    second_call = llm.calls[1]
    tool_messages = [m for m in second_call if getattr(m, "type", "") == "tool"]
    assert tool_messages
    assert "-0.5" in tool_messages[0].content and "-0.25" in tool_messages[0].content


def test_r10_rework4_dash_ranges_preserved_with_retained_math_minus_signs():
    """R-T9-03: generic U+2010-U+2015 dashes connect a range, not a negative sign."""
    from dataagent.agent import graph

    payload = {
        "disclosure_level": "L4",
        "rows": [{"合成负值": -0.5, "合成负小": -0.25}],
    }
    previews = [{"call_id": "call-range", "serialized": build_preview_text(payload)}]
    mask = graph._RAW_VALUE_MASK
    preserved_ranges = (
        ("range_en", "0.25–0.5"),  # U+2013 en dash
        ("range_em", "0.25—0.5"),  # U+2014 em dash
        ("range_hyphen", "0.25‐0.5"),  # U+2010 hyphen
        ("range_nbhyphen", "0.25‑0.5"),  # U+2011 non-breaking hyphen
        ("range_figure", "0.25‒0.5"),  # U+2012 figure dash
        ("range_bar", "0.25―0.5"),  # U+2015 horizontal bar
        ("range_spaced", "0.25 – 0.5"),
    )
    math_minus_tokens = (
        ("math_minus", "−0.5", "−0.5"),  # U+2212
        ("math_minus_omit", "−.5", "−.5"),  # U+2212, omitted integer part
        ("fullwidth_minus", "－0.5", "－0.5"),  # U+FF0D
        ("fullwidth_minus_omit", "－.5", "－.5"),  # U+FF0D, omitted integer part
        ("small_minus", "﹣0.5", "﹣0.5"),  # U+FE63
        ("exp_minus", "－2.5e－1", "－2.5e－1"),  # U+FF0D in exponent
        ("ascii_minus", "-0.5", "-0.5"),
    )
    # U+2212/U+FF0D/U+FE63 are deliberately retained as negative signs.
    # When they join two numbers, negative-sign priority wins by design and
    # the whole signed token (including the sign) is checked against issued
    # raw values and replaced by the mask when it matches -0.5.
    retained_minus_ranges = (
        ("range_u2212", "0.25−0.5", "0.25" + mask),
        ("range_ff0d", "0.25－0.5", "0.25" + mask),
        ("range_fe63", "0.25﹣0.5", "0.25" + mask),
    )
    legit = "legit:n=123,p=0.075,mean=103.41,正统计0.5,负统计−0.75,阈值+0.75"
    parts = [f"{key}:{value}" for key, value in preserved_ranges]
    parts += [f"{key}:{value}" for key, value, _expected in math_minus_tokens]
    parts += [f"{key}:{value}" for key, value, _expected in retained_minus_ranges]
    parts.append(legit)
    answer = "|".join(parts)

    out = graph._redact_disclosed_values(answer, previews)
    for key, value in preserved_ranges:
        assert f"{key}:{value}" in out, (key, out)
    for key, value, _expected in math_minus_tokens:
        assert f"{key}:{mask}" in out, (key, out)
        assert f"{key}:{value}" not in out, (key, out)
    for key, value, expected in retained_minus_ranges:
        assert f"{key}:{value}" not in out, (key, out)
        assert f"{key}:{expected}" in out, (key, out)
    assert legit in out
    assert out.count(mask) == len(math_minus_tokens) + len(retained_minus_ranges)
