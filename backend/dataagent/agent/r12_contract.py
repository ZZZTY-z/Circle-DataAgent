"""Structured task contracts and deterministic result reconciliation (R12).

Contracts are derived from server-side clarification decisions, confirmed
semantic profile entries, the user's question and successful broker-sanitized
tool payloads.  They are not authority objects.  Final answers are checked
against the structured result rather than model self-report.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any

from .r12_claims import ranking_claims, ranking_subject, statistical_polarity, tie_mentioned

_GROUP_INTENT = re.compile(r"比较|对比|差异|哪家|哪个|更高|更低|最高|最低|更好|compare|difference|higher|lower|best", re.I)
_MODEL_INTENT = re.compile(r"建模|模型|预测|驱动因素|特征重要性|上线|AUC|F1|机器学习|train_tree|train_forest|train_mlp|fit_regression|compare_models", re.I)
_AGG_RANK = re.compile(r"汇总|排名|排行|合计|总和|总额|排序", re.I)
_GROUP_TEST = re.compile(r"差异|检验|显著|p\s*值|均值|中位数|标准差|方差|组间|hypothesis|significance", re.I)
_FEASIBILITY = re.compile(r"先不要训练|不要训练|暂不训练|不训练|可行性|是否适合|是否可用于|只评估|只说明.{0,24}(?:样本|缺失|风险)", re.I)
_TRAIN_INTENT = re.compile(r"请.{0,24}(?:建立|训练|拟合|建模|训练并评估)|帮我.{0,24}(?:建立|训练|拟合|建模)|(?:train|fit)\s+(?:a\s+)?(?:model|classifier|regressor)", re.I)
_NUM = re.compile(r"(?<![A-Za-z_])([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)(?![A-Za-z_])")
_P = re.compile(r"(?<![A-Za-z_])p(?:\s*值|_adj|_adjusted|-adjusted)?\s*(?:=|＝|为|of)?\s*([0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE]\s*([-+]?\d+))?", re.I)
_REFUSAL = re.compile(r"无法判断|数据不足|不能判断|无法确定|无法得出|不足以判断|cannot determine|unable to determine|insufficient data", re.I)
_GO_LIVE = re.compile(r"可以上线|可上线|建议上线|投入生产|可以部署|go\s*live|deploy(?:ment)?\s+(?:is\s+)?ready", re.I)
_GO_LIVE_NEG = re.compile(r"(?:不|未|暂不|不能|不应|无法|禁止|不建议|不推荐|不适合|不可|不宜)[^。；，,\n]{0,12}(?:上线|投入生产|部署|go\s*live)", re.I)
_NEG_SIG = re.compile(
    r"不具有?(?:统计(?:学)?)?显著(?:性)?|不具(?:统计(?:学)?)?显著(?:性)?|"
    r"不显著|无显著|并无显著|未(?:发现|观察到|检测到|见)(?:统计(?:学)?)?显著|"
    r"未达(?:到)?显著|没有显著|显著性(?:不成立|未成立)|"
    r"(?:差异)?无统计(?:学)?意义|差异无统计(?:学)?意义|"
    r"not\s+statistically\s+significant|not\s+significant|no\s+significant|non[- ]?significant",
    re.I,
)
_OVERALL = re.compile(r"总体|整体|omnibus|三组|各组|总体差异|Kruskal|ANOVA|检验|H\s*=", re.I)
_HIGHER = re.compile(r"高于|更高|较高|超过|优于|领先|高\s*\d|higher\s+than|more\s+than|above|outperform", re.I)
_LOWER = re.compile(r"低于|更低|较低|少于|不如|落后于|低\s*\d|lower\s+than|less\s+than|below|lags?", re.I)
_HIGHER_THAN = re.compile(r"高于|超过|优于|领先于|高过|higher\s+than|outperform\w*\s+|more\s+than", re.I)
_LOWER_THAN = re.compile(r"低于|少于|不如|落后于|低过|lower\s+than|less\s+than|below|lags?\s+", re.I)
_RAW_P = re.compile(r"未校正|未调整|原始\s*p|raw\s*p|unadjusted|名义\s*p", re.I)
_ALL_PAIRS = re.compile(r"两两|任意两组|所有成对|各对(?:比较)?|每对|pairwise|all\s+pairs?", re.I)
_WIN_HIGH = re.compile(r"最高|最大|最好|最强|第一|领先|highest|best|largest|top", re.I)
_WIN_LOW = re.compile(r"最低|最小|最差|最弱|最快|lowest|worst|smallest|fastest", re.I)
_LIMITATION = re.compile(r"不构成因果|不能.{0,8}因果|非因果|不代表.{0,8}因果|相关.{0,8}不.{0,8}因果|探索性|不确定性|局限|限制|谨慎|未做插补|not\s+caus|observational|limitation|uncertain", re.I)
_ATTRIBUTION = re.compile(r"主要.{0,16}(?:与|和).{0,24}(?:有关|相关)|主要(?:由于|因为|原因|来自|源于)|关键在于|归因于|导致.{0,20}(?:流失|下降|增长|变化)", re.I)
_TRAIN_TOOLS = frozenset({"train_tree", "train_forest", "train_mlp", "train_timeseries", "fit_regression", "compare_models"})
_DATA_TOOLS = frozenset({
    "describe_dataset", "describe_column", "quality_report", "aggregate",
    "preview_rows", "compare_groups", "correlation_matrix", "test_relationship",
    "outlier_scan", "time_drift", "distribution_fit", "ab_test", "two_way_anova",
    "fit_regression", "bootstrap_ci", "vif_report", "train_tree", "train_forest",
    "train_mlp", "train_timeseries", "compare_models",
})
_INFER_TOOLS = frozenset({
    "compare_groups", "correlation_matrix", "test_relationship", "fit_regression",
    "ab_test", "two_way_anova", "train_tree", "train_forest", "train_mlp", "train_timeseries", "compare_models",
})
_META_TOOLS = frozenset({"discover_tools", "load_skill", "unload_skill", "propose_profile_semantics"})


def _payload(evidence: dict[str, Any]) -> dict[str, Any] | None:
    try:
        value = json.loads(str(evidence.get("content") or ""))
    except Exception:  # noqa: BLE001 - non-JSON evidence is not a structured result
        return None
    return value if isinstance(value, dict) else None


def _fields(wire_profile: dict[str, Any]) -> list[dict[str, Any]]:
    return [f for f in (wire_profile.get("fields") or []) if isinstance(f, dict)]


# Explicit business aliases are conveniences only; they are never used to
# pick among two different fields.  Profile names are accepted in any field
# order.  The previous implementation accepted any shared 2-4 CJK substring,
# which made same-prefix fields (sales_amount/sales_count) order-dependent.
_METRIC_ALIASES = {
    "satisfaction": ("满意度", "顾客满意度", "客户满意度", "满意程度"),
    "wait_min": ("等待时长", "等待时间", "等候时长", "等候时间", "等待分钟"),
    "sales_amount": ("销售金额", "销售额", "销售收入"),
    "sales_count": ("销售数量", "销售量", "销量"),
    "margin_change": ("毛利率变化", "毛利变化", "利润率变化", "边际变化"),
    "delivery_days": ("配送时效", "签收天数", "送达天数", "交付天数"),
    "freight_cost": ("运费", "物流费用", "配送费用"),
}


def _meaning_core(meaning: str) -> str:
    # The human meaning may carry an encoding explanation after its first
    # clause ("满意度，-1表示未评价").  That explanation belongs to code-rule
    # parsing, not to the business-name phrase used for metric binding;
    # keeping it here made only the annotated field look like a complete
    # meaning and silently broke ties between same-meaning fields.
    raw = re.sub(r"[（(][^）)]*[）)]", " ", meaning or "")
    text = re.split(r"[，,。；;：:\n]", raw, maxsplit=1)[0]
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"^(?:该列|此列|字段|表示|指的是|用于|主要)+", "", text)
    for prefix in ("顾客", "客户", "用户", "样本", "员工", "消费者", "门店"):
        if text.startswith(prefix) and len(text) >= len(prefix) + 2:
            text = text[len(prefix):]
            break
    for stop in ("所需", "平均", "的", "值"):
        text = text.replace(stop, "")
    return text.strip("，。；;:：、")


def _is_numeric_field(f: dict[str, Any]) -> bool:
    return f.get("dtype") in {"numeric", "float", "int", "integer"}


def _metric_for(message: str, fields: list[dict[str, Any]], confirmed: list[dict[str, Any]]) -> str | None:
    """Bind a metric by tiers, never by field order or a shared substring.

    Tier order: explicit primary-language, exact field name, a unique complete
    confirmed semantic phrase, then an explicit business alias.  Every tier is
    ambiguity-refusing: two candidate fields at the winning tier means the
    metric stays unbound and the caller must clarify/stop.  Unknown words do
    not fall through to "the only numeric field": that silently answered a
    different business question.
    """
    numeric = [f for f in fields if isinstance(f, dict) and _is_numeric_field(f) and f.get("name")]

    def boundary(name: str, text: str) -> bool:
        return bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text))

    def unique(candidates: set[str]) -> str | None:
        return next(iter(candidates)) if len(candidates) == 1 else None

    def exact_candidates(text: str) -> set[str]:
        return {str(f["name"]) for f in numeric if boundary(str(f["name"]), text)}

    def meaning_candidates(text: str) -> set[str]:
        out: set[str] = set()
        for f in numeric:
            if f.get("status") != "confirmed":
                continue
            core = _meaning_core(str(f.get("meaning") or ""))
            if len(core) >= 2 and core in text:
                out.add(str(f["name"]))
        return out

    def alias_candidates(text: str) -> set[str]:
        out: set[str] = set()
        for f in numeric:
            if f.get("status") != "confirmed":
                continue
            name = str(f["name"])
            if any(len(alias) >= 2 and alias in text for alias in _METRIC_ALIASES.get(name, ())):
                out.add(name)
        return out

    def resolve(text: str) -> str | None:
        # A confirmed full meaning outranks the small static convenience
        # dictionary.  Field id equality is still the most exact signal.
        # An ambiguity at the winning tier is terminal: returning None here
        # must not let a lower tier silently bind a different metric.
        for candidates in (exact_candidates(text), meaning_candidates(text), alias_candidates(text)):
            if candidates:
                return unique(candidates)
        return None

    def mention_spans(text: str) -> list[tuple[int, int]]:
        """Metric mention spans used only to delimit reference/aside syntax."""
        spans: set[tuple[int, int]] = set()
        for f in numeric:
            name = str(f["name"])
            for m in re.finditer(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text):
                spans.add((m.start(), m.end()))
            terms: list[str] = []
            if f.get("status") == "confirmed":
                core = _meaning_core(str(f.get("meaning") or ""))
                if len(core) >= 2:
                    terms.append(core)
                terms.extend(a for a in _METRIC_ALIASES.get(name, ()) if len(a) >= 2)
            for term in terms:
                start = 0
                while True:
                    pos = text.find(term, start)
                    if pos < 0:
                        break
                    spans.add((pos, pos + len(term)))
                    start = pos + 1
        return sorted(spans)

    def primary_text(message_text: str) -> str:
        """Remove reference/aside and explicitly excluded metric phrases.

        "以销售金额为参考" is a scope instruction, not a request to make
        sales_amount the primary metric.  The aside is removed before any
        primary-language or exact/alias binding, regardless of where it sits.
        """
        kept: list[str] = []
        for clause in re.split(r"[，,。；;！？!?\n]+", message_text or ""):
            if not clause.strip():
                continue
            text = re.sub(r"[（(][^）)]*(?:参考|参照)[^）)]*[）)]", " ", clause)
            # "以 X 为参考"/"把 X 作为参考": the whole phrase is an aside.
            text = re.sub(
                r"(?:以|把)[^，,。；;！？!?\n]{1,30}?(?:为|作|作为)\s*(?:参考|参照)",
                " ",
                text,
            )
            # "X 只作参考"/"参考 X"/"X 作为参照": remove the metric mention on
            # the reference side without discarding another primary mention in
            # the same clause (e.g. "比较销售数量并参考销售金额").
            for _ in range(8):
                marker = re.search(r"参考|参照", text)
                if not marker:
                    break
                spans = mention_spans(text)
                after = [s for s in spans if s[0] >= marker.end() and not text[marker.end():s[0]].strip(" 的指标")]
                before = [s for s in spans if s[1] <= marker.start()]
                if after:
                    end = min(after, key=lambda s: s[0])[1]
                    text = text[:marker.start()] + " " + text[end:]
                elif before:
                    start = max(before, key=lambda s: s[1])[0]
                    text = text[:start] + " " + text[marker.end():]
                else:
                    text = text[:marker.start()] + " " + text[marker.end():]
            # Explicitly negative metric mentions ("不要用 X"/"而非 X"/"排除 X").
            for _ in range(4):
                cue = re.search(
                    r"(?:不要|别|不用|不使用|不按|不看|不考虑|不采用|排除|而非|而不是|不是)"
                    r"(?:看|用|使用|采用|选择|选|比较|按|以)?\s*",
                    text,
                )
                if not cue:
                    break
                after = [s for s in mention_spans(text) if s[0] >= cue.end() and s[0] - cue.end() <= 3]
                if not after:
                    text = text[:cue.start()] + " " + text[cue.end():]
                    continue
                end = min(after, key=lambda s: s[0])[1]
                text = text[:cue.start()] + " " + text[end:]
            if text.strip():
                kept.append(text)
        return "；".join(kept)

    text = primary_text(message)
    primary_patterns = (
        r"(?:主指标|主要指标|核心指标|首要指标|主要口径|主口径)(?:是|为|选|选择|采用|用|看|用来看)?\s*([^，。；;,.!?！？\n]{2,24})",
        r"(?:主要|优先|重点)(?:看|关注|考虑|比较|分析|衡量|观察|考察)\s*([^，。；;,.!?！？\n]{2,24})",
        r"(?:更|最)(?:看重|重视|关注|关心|在意)\s*([^，。；;,.!?！？\n]{2,24})",
        r"(?:以|把)\s*([^，。；;,.!?！？\n]{2,24}?)\s*(?:为主|为主要|作为主指标|作为主要指标|作为核心指标|为主指标|为核心|为准)",
    )
    preferred_hits: set[str] = set()
    stated_primary = False
    for pattern in primary_patterns:
        for match in re.finditer(pattern, text):
            stated_primary = True
            phrase = re.split(r"只参考|仅参考|只作参考|仅供参考|而不是|而非|但|而|并|，|,", match.group(1))[0]
            hit = resolve(phrase.strip())
            if hit:
                preferred_hits.add(hit)
    if stated_primary:
        # Conflicting or unresolved primary language must clarify, never fall
        # through to a reference metric or an arbitrary numeric field.
        return unique(preferred_hits)
    exact_names = exact_candidates(text)
    if exact_names:
        return unique(exact_names)
    meanings = meaning_candidates(text)
    if meanings:
        return unique(meanings)
    return unique(alias_candidates(text))


_BAD_CODE = re.compile(
    r"(?:未评价|未填写|未评估|未测|未标注|缺失(?:值|码|标记)?|不适用|拒答|"
    r"not\s+(?:rated|evaluated|assessed|applicable)|missing\s+(?:code|value))",
    re.I,
)
_VALID_CODE = re.compile(
    r"有效(?:值|观测|评分|分数|数据|记录|范围)?|正常值|属于有效|"
    r"不是未评价|并非未评价|不是缺失|并非缺失|valid\s+(?:value|observation|score)",
    re.I,
)
_NEG_BAD_CODE = re.compile(
    r"(?:并)?(?:不是|并非|不属于)\s*(?:未评价|未填写|未评估|缺失(?:值|码)?|不适用)|"
    r"(?i:\bnot\s+(?:a\s+)?(?:missing\s+(?:code|value)|invalid)\b)",
)
_NEG_VALID_CODE = re.compile(
    r"(?:并)?(?:不是|并非|不属于)\s*(?:有效(?:值|观测|评分|分数)?|正常值)|"
    r"(?i:\bnot\s+(?:a\s+)?valid\b)",
)
_UNCERTAIN_CODE = re.compile(
    r"不确定|不清楚|无法确定|不太确定|待确认|有待确认|可能是|可能表示|可能属于|"
    r"也许是|也许表示|或者是|或者表示|还是|是否(?:表示|属于|是)|"
    r"(?i:\b(?:unclear|unsure|uncertain|maybe|possibly|not\s+sure)\b)",
)
_RULE_CUE = re.compile(
    r"表示|代表|意味着|当作|视为|作为|是|为|属于|标记|编码|规则|"
    r"(?i:\b(?:means?|denotes?|represents?|stands?\s+for|is\s+(?:a\s+)?(?:valid|missing))\b)",
)
_CODE_NEAR = re.compile(r"(?<![\d.])[-−]\s*\d+(?:\.\d+)?")
_RULE_CONTINUATION = re.compile(
    r"^\s*(?:但(?:是)?|然而|不过|同时|并且|而且|也|亦|又|或(?:者)?|还是|同样|仍然|仍|却)"
)


def _code_numbers(text: str) -> list[float]:
    out: set[float] = set()
    for match in _CODE_NEAR.finditer(text or ""):
        raw = match.group(0).replace("−", "-").replace(" ", "")
        try:
            value = float(raw)
        except ValueError:
            continue
        if value < 0 and math.isfinite(value):
            out.add(value)
    return sorted(out)


def _code_rule(
    clause: str, fallback_codes: list[float] | None = None,
) -> dict[str, Any] | None:
    """Classify one *comma clause* about negative codes, without inferring.

    The result is a rule polarity for codes in this clause, or an explicit
    uncertainty/conflict marker.  A bare negative number in an ordinary
    question ("rating 中的 -1 有多少？") is not a semantic rule.
    """
    codes = _code_numbers(clause)
    if not codes and fallback_codes:
        codes = sorted(set(fallback_codes))
    if not codes:
        return None
    neg_valid = bool(_NEG_VALID_CODE.search(clause))
    bad = bool(_BAD_CODE.search(_NEG_BAD_CODE.sub(" ", clause)))
    valid = bool(_VALID_CODE.search(_NEG_VALID_CODE.sub(" ", clause)))
    valid = valid or bool(_NEG_BAD_CODE.search(clause))
    semantic = bad or valid or bool(_RULE_CUE.search(clause))
    if not semantic:
        return None
    uncertain = bool(_UNCERTAIN_CODE.search(clause)) or bool(re.search(r"吗|[?？]\s*$", clause))
    if uncertain or (bad and valid):
        return {"polarity": "uncertain", "codes": codes}
    if bad or neg_valid:
        return {"polarity": "invalid", "codes": codes}
    if valid:
        return {"polarity": "valid", "codes": codes}
    # The user attached an explicit semantic statement to negative code(s),
    # but it is not a rule this deterministic gate can interpret safely.
    return {"polarity": "uncertain", "codes": codes}


def _field_terms(f: dict[str, Any]) -> list[str]:
    name = str(f.get("name") or "")
    if not name:
        return []
    terms = [name, *_METRIC_ALIASES.get(name, ())]
    if f.get("status") == "confirmed":
        core = _meaning_core(str(f.get("meaning") or ""))
        if len(core) >= 2:
            terms.append(core)
    return list(dict.fromkeys(t for t in terms if t))


def _mentioned_fields(text: str, fields: list[dict[str, Any]]) -> set[str]:
    found: set[str] = set()
    for f in fields:
        name = str(f.get("name") or "")
        if not name:
            continue
        for term in _field_terms(f):
            if re.match(r"^[A-Za-z0-9_]+$", term):
                p = rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])"
                if re.search(p, text, re.I):
                    found.add(name)
                    break
            elif term in text:
                found.add(name)
                break
    return found


def _exclusions_decision(
    metric: str | None,
    message: str,
    fields: list[dict[str, Any]],
    confirmed: list[dict[str, Any]],
) -> tuple[list[float], dict[str, Any] | None]:
    """Return (field-scoped exclusions, ambiguity metadata without user text).

    Missing-code statements are attached to the field mentioned in the same
    comma clause, or, for a continuation clause such as "-1 表示未评价", to
    the unique field carried from the preceding clause/sentence.  A new
    field-bearing clause changes that scope.  A rule with multiple equally
    possible anchors, an uncertain statement, or opposite polarities for the
    same code is never guessed: it returns ambiguity for a clarification gate.
    """
    # Confirmed semantics may come from the wire profile while the raw profile
    # carries status.  Never promote inferred/unknown text to a hard code rule.
    by_name = {str(f.get("name") or ""): f for f in fields if f.get("name")}
    all_fields = [f for f in fields if f.get("name")]
    invalid: dict[str, set[float]] = {}
    valid: dict[str, set[float]] = {}
    touched: set[str] = set()
    ambiguities: dict[tuple[str, ...], str] = {}
    current: set[str] = set()
    last_rule_codes: list[float] = []
    for segment in re.split(r"[。；;！？!?\n]+", message or ""):
        for clause in re.split(r"[，,]+", segment):
            clause = clause.strip()
            if not clause:
                continue
            names = _mentioned_fields(clause, all_fields)
            numeric_named = {n for n in names if _is_numeric_field(by_name.get(n) or {})}
            if names:
                current = set(numeric_named)
            rule = _code_rule(clause)
            if (
                rule is None and last_rule_codes and not names
                and _RULE_CONTINUATION.search(clause)
            ):
                # A coordinated continuation without repeating the code
                # ("-1 表示未评价，但也表示有效") is about the immediately
                # preceding code rule.  Never carry it across an unrelated
                # clause, a new field mention, or into another sentence.
                rule = _code_rule(clause, last_rule_codes)
            if rule is None:
                last_rule_codes = []
                continue
            # A group/dimension mention is not a competing owner of a numeric
            # sentinel rule.  If a numeric field is named in this clause it is
            # the anchor; two named numeric fields remain ambiguous.
            targets = numeric_named or (set(current) if not names else set())
            if not targets:
                last_rule_codes = []
                continue
            key = tuple(sorted(targets))
            polarity = str(rule["polarity"])
            if len(targets) != 1:
                ambiguities.setdefault(key, "ambiguous_code_field_scope")
                continue
            target = next(iter(targets))
            if metric and target != metric:
                continue
            touched.add(target)
            if polarity == "uncertain":
                ambiguities.setdefault(key, "uncertain_or_conflicting_code_rule")
                last_rule_codes = list(rule["codes"])
                continue
            dest = invalid if polarity == "invalid" else valid
            dest.setdefault(target, set()).update(rule["codes"])
            last_rule_codes = list(rule["codes"])

    def default_codes(name: str) -> set[float]:
        f = by_name.get(name) or {}
        if f.get("status") != "confirmed":
            return set()
        parsed = _code_rule(str(f.get("meaning") or ""))
        if not parsed or parsed.get("polarity") != "invalid":
            return set()
        return set(parsed.get("codes") or [])

    # An ambiguous unbound rule ("比较 A 和 B，-1 有效") matters even when the
    # metric could not be bound.  Field-specific rules for another metric do
    # not leak into the target's exclusions or its ambiguity.
    relevant_ambiguity = {
        k: v for k, v in ambiguities.items() if not metric or metric in k
    }
    if not metric:
        ambiguity = None
        if relevant_ambiguity:
            keys = sorted(relevant_ambiguity)
            ambiguity = {"reason": relevant_ambiguity[keys[0]], "fields": list(keys[0])}
        return [], ambiguity
    if metric not in by_name:
        return [], None
    conflict = bool(invalid.get(metric, set()) & valid.get(metric, set()))
    codes = (invalid.get(metric, set()) | default_codes(metric)) - valid.get(metric, set())
    ambiguity = None
    if conflict:
        ambiguity = {"reason": "uncertain_or_conflicting_code_rule", "fields": [metric]}
    elif relevant_ambiguity:
        keys = sorted(relevant_ambiguity)
        ambiguity = {"reason": relevant_ambiguity[keys[0]], "fields": list(keys[0])}
    if ambiguity:
        return [], ambiguity
    return sorted(v for v in codes if math.isfinite(v) and v < 0), ambiguity


def _exclusions_for(
    metric: str | None,
    message: str,
    fields: list[dict[str, Any]],
    confirmed: list[dict[str, Any]],
) -> list[float]:
    """Compatibility wrapper; contract construction also consumes ambiguity."""
    return _exclusions_decision(metric, message, fields, confirmed)[0]


def build_task_contract(
    message: str,
    wire_profile: dict[str, Any],
    confirmed_semantics: list[dict[str, Any]],
    task_type: str,
    simple: bool,
    raw_profile: dict[str, Any] | None = None,
    clarification_option: str | None = None,
    clarification_action: str | None = None,
    group_display: dict[str, str] | None = None,
    data_version: str = "",
    semantic_version: int = 0,
) -> dict[str, Any]:
    """Build a small versioned contract; no raw user text or cell values."""
    if simple:
        return {
            "version": 2,
            "kind": "dataset_overview",
            "required_tools": ["describe_dataset"],
            "required_slots": ["rows", "columns", "column_missing"],
            "required": bool(re.search(r"多少行|行数|多少列|列数|哪列|哪个列|哪一列|缺失|missing|rows|columns", message, re.I)),
        }
    metric_option = clarification_option if clarification_option in {
        "metric_satisfaction_primary", "metric_wait_min_primary", "metric_both_describe",
    } else None
    accepted_nonmetric = bool(
        clarification_action in {"skip", "reject", "custom"}
        or (clarification_action == "option" and clarification_option and not metric_option)
    )
    if accepted_nonmetric and not _GROUP_INTENT.search(message) and not _MODEL_INTENT.search(message) and not metric_option:
        return {"version": 2, "kind": "accepted_clarification", "required": False}
    if task_type != "analysis" and not metric_option:
        return {"version": 2, "kind": "lightweight" if task_type == "general" else "clarification", "required": False}
    fields = _fields(wire_profile)
    if re.search(r"字段(?:的)?(?:含义|语义|核对)|字段含义|语义核对|字段解释", message) and not re.search(r"比较|对比|建模|训练|预测|统计检验", message):
        return {"version": 2, "kind": "semantic_meta", "required": False}
    # Feasibility/no-training questions ask for quality and sample sufficiency;
    # they must not be forced to produce model-training evidence.
    if _FEASIBILITY.search(message) and re.search(r"模型|预测|训练|建模|上线", message):
        return {
            "version": 2,
            "kind": "data_feasibility",
            "primary_goal": "assess_data_feasibility_without_training",
            "required_tools": ["describe_dataset", "quality_report"],
            "required_slots": ["data_quality_evidence", "limitations_or_risks"],
            "required": True,
        }
    # Descriptive summary/ranking uses aggregate, not a hypothesis test.
    if _AGG_RANK.search(message) and not _GROUP_TEST.search(message) and not re.search(r"建模|训练|拟合|predict", message, re.I):
        asks_ranking = bool(re.search(r"排名|排行|排序|最高|最低|哪个|哪一|哪种|哪家|top|rank", message, re.I))
        return {
            "version": 2,
            "kind": "aggregate_ranking",
            "primary_goal": "summarise_and_rank_groups",
            "required_tools": ["aggregate"],
            "required_slots": ["aggregate_values"] + (["ranking_winner"] if asks_ranking else []),
            "required": True,
        }
    if _MODEL_INTENT.search(message) or _TRAIN_INTENT.search(message):
        return {
            "version": 2,
            "kind": "predictive_model",
            "primary_goal": "train_and_evaluate_predictive_model",
            "required_tools": sorted(_TRAIN_TOOLS),
            "required_slots": ["successful_model_result", "holdout_or_cv_metric", "limitations"],
            "go_live_policy": {"version": 1, "min_roc_auc": 0.70, "min_accuracy_gain": 0.10, "min_test_n": 20},
            "required": True,
        }
    if metric_option == "metric_both_describe":
        return {
            "version": 2,
            "kind": "group_comparison_dual",
            "primary_goal": "describe_two_metrics_separately_no_composite_ranking",
            "metrics": ["satisfaction", "wait_min"],
            "metric": None,
            "clarification_option": metric_option,
            "required_tools": ["compare_groups"],
            "required_slots": ["verified_tool_result"],
            "required": True,
        }
    if metric_option:
        metric = "satisfaction" if metric_option == "metric_satisfaction_primary" else "wait_min"
    else:
        metric = _metric_for(message, fields, confirmed_semantics)
    if _GROUP_INTENT.search(message) or metric_option:
        rule_fields = _fields(raw_profile) if isinstance(raw_profile, dict) and raw_profile.get("fields") else fields
        exclusions, ambiguity = _exclusions_decision(metric, message, rule_fields, confirmed_semantics)
        contract = {
            "version": 2,
            "kind": "group_comparison",
            "primary_goal": "compare_metric_across_groups",
            "metric": metric,
            "value_column": metric,
            "metric_required": True,
            "exclusions": exclusions,
            "group_display": dict(group_display or {}),
            "clarification_option": metric_option,
            "data_version": str(data_version),
            "semantic_version": int(semantic_version),
            "required_tools": ["compare_groups"],
            "required_slots": ["effective_n", "excluded_n", "missing_n", "group_means", "omnibus", "effect_size", "adjusted_posthoc", "direction_and_uncertainty"],
            "requires_adjusted_posthoc": True,
            "required": True,
        }
        if ambiguity:
            contract["ambiguity"] = ambiguity
        return contract
    return {
        "version": 2,
        "kind": "general_analysis",
        "primary_goal": "supported_analysis_answer",
        "required_tools": ["describe_dataset"],
        "required_slots": ["verified_tool_result"],
        "required": True,
    }


def _number_in(text: str, value: Any) -> bool:
    try:
        target = float(value)
    except Exception:  # noqa: BLE001
        return False
    if not math.isfinite(target):
        return False
    for m in _NUM.finditer(text):
        try:
            n = float(m.group(1))
        except Exception:  # noqa: BLE001
            continue
        if abs(n - target) <= 0.005 + 1e-6 * abs(target) or abs(n - round(target, 4)) <= 0.001:
            return True
        if abs(n - round(target, 2)) <= 0.011:
            return True
    return False


def _p_values(text: str) -> list[float]:
    out = []
    for m in _P.finditer(text):
        try:
            out.append(float(m.group(1) + ("e" + m.group(2) if m.group(2) else "")))
        except Exception:  # noqa: BLE001
            pass
    return out


def _p_match(observed: float, expected: Any) -> bool:
    try:
        target = float(expected)
    except Exception:  # noqa: BLE001
        return False
    return abs(observed - target) <= 0.0005 + 1e-5 * abs(target) or abs(observed - round(target, 4)) <= 0.0005


def _positive_go_live(answer: str) -> bool:
    return bool(_GO_LIVE.search(_GO_LIVE_NEG.sub(" ", answer or "")))


def _contract_issue(index: int, code: str, detail: str) -> dict[str, Any]:
    return {"sentence_index": index, "code": code, "detail": detail[:180]}


def _usable(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in evidence if isinstance(e, dict) and e.get("ok") and not e.get("disclosure")]


def _compare_candidates(usable: list[dict[str, Any]], metric: str | None) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    if not metric:
        return []
    out = []
    for e in usable:
        if e.get("name") != "compare_groups":
            continue
        p = _payload(e)
        if not isinstance(p, dict) or p.get("value_column") != metric:
            continue
        if not isinstance(p.get("groups"), list) or len(p["groups"]) < 2:
            continue
        out.append((e, p))
    return out


def _model_metrics(payload: dict[str, Any]) -> dict[str, float]:
    src = payload.get("metrics") if isinstance(payload.get("metrics"), dict) else {}
    out: dict[str, float] = {}
    for key in ("roc_auc", "auc", "accuracy", "f1_weighted", "f1", "r2", "rmse", "mae", "baseline_accuracy", "accuracy_minus_baseline"):
        v = src.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            out[key] = float(v)
    # Some model tools expose top-level score fields instead of ``metrics``.
    for key in ("roc_auc", "auc", "accuracy", "f1", "r2", "rmse", "mae"):
        v = payload.get(key)
        if key not in out and isinstance(v, (int, float)) and not isinstance(v, bool):
            out[key] = float(v)
    return out


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _has_nonempty_cv(payload: dict[str, Any]) -> bool:
    """An empty ``cv: []`` / ``cv_scores: []`` is not a cross-validation result."""
    for key in ("cv", "cv_scores"):
        value = payload.get(key)
        if value is None:
            continue
        if isinstance(value, (str, list, tuple, dict, set)):
            if len(value) > 0:
                return True
        elif isinstance(value, bool):
            if value:
                return True
        elif isinstance(value, (int, float)):
            if math.isfinite(float(value)) and float(value) > 0:
                return True
    return False


def _has_test_result(payload: Any) -> bool:
    """A real inferential result carries both a test statistic and a p-value."""
    if not isinstance(payload, dict):
        return False
    stat_keys = {
        "statistic", "stat", "test_statistic", "chi2", "chi_square",
        "t_stat", "z_stat", "f_stat", "h_stat", "rho", "tau",
    }
    p_keys = {"p_value", "pvalue", "p", "pval", "p_val", "adj_p", "p_adj", "p_adjusted"}
    has_stat = False
    has_p = False
    stack: list[Any] = [payload]
    while stack:
        obj = stack.pop()
        if isinstance(obj, dict):
            for key, value in obj.items():
                low = str(key).lower()
                if low in stat_keys and _finite_number(value):
                    has_stat = True
                if low in p_keys and _finite_number(value) and 0.0 <= float(value) <= 1.0:
                    has_p = True
                if isinstance(value, (dict, list)):
                    stack.append(value)
        elif isinstance(obj, list):
            stack.extend(obj)
    return has_stat and has_p


def _has_model_evaluation(payload: dict[str, Any]) -> bool:
    """A score needs evaluation context.

    Held-out/CV output is required for predictive performance.  An OLS fit
    with its fit statistic and residual diagnostics is a complete *diagnostic*
    result (R4-M01), not evidence of out-of-sample performance.  Strong
    predictive/go-live wording is independently checked by quality/contract.
    """
    if not _model_metrics(payload):
        return False
    n_test = payload.get("n_test")
    has_holdout = _finite_number(n_test) and float(n_test) > 0
    has_cv = _has_nonempty_cv(payload)
    diagnostic_ols = (
        str(payload.get("model") or "").upper() == "OLS"
        and _finite_number(payload.get("r2"))
        and isinstance(payload.get("diagnostics"), dict)
    )
    return has_holdout or has_cv or diagnostic_ols


def contract_evidence_satisfied(evidence: list[dict[str, Any]], contract: dict[str, Any] | None) -> bool:
    """Whether the required successful evidence predicates are actually met."""
    if not contract or not contract.get("required"):
        return True
    usable = _usable(evidence)
    kind = contract.get("kind")
    if kind == "dataset_overview":
        return True
    if kind == "predictive_model":
        return any(
            str(e.get("name")) in _TRAIN_TOOLS
            and isinstance(_payload(e), dict)
            and _has_model_evaluation(_payload(e) or {})
            for e in usable
        )
    if kind in {"data_feasibility"}:
        return any(str(e.get("name")) in {"describe_dataset", "quality_report", "describe_column", "preview_rows"} and _payload(e) is not None for e in usable)
    if kind == "aggregate_ranking":
        return any(
            e.get("name") == "aggregate" and isinstance(_payload(e), dict)
            and isinstance((_payload(e) or {}).get("top"), list) and bool((_payload(e) or {}).get("top"))
            for e in usable
        )
    if kind == "group_comparison_dual":
        return all(_compare_candidates(usable, m) for m in (contract.get("metrics") or []))
    if kind == "group_comparison":
        metric = contract.get("metric")
        if not metric:
            return False
        for _e, p in _compare_candidates(usable, metric):
            if not _finite_number(p.get("n_effective")):
                continue
            if not _finite_number(p.get("p_value")) or not _finite_number(p.get("statistic")):
                continue
            if contract.get("exclusions") and not (_finite_number(p.get("n_excluded")) and p.get("n_excluded", 0) >= 1):
                continue
            return True
        return False
    return any(str(e.get("name")) in _DATA_TOOLS - _META_TOOLS for e in usable)


def _split_top_level(sentence: str) -> list[str]:
    parts: list[str] = []
    # Contrastive conjunctions often separate a positive overall result from
    # a non-significant pairwise result in the same comma-delimited clause.
    # Split them as top-level clause boundaries too (but not 不但 …).
    contrast = re.compile(
        r"(?<!不)(?=但(?:是)?|然而|不过|可是)|(?<!从)(?<!不)(?=而(?!且|况))"
        r"|(?=(?i:\b(?:but|however|whereas)\b))",
    )
    for section in contrast.split(sentence):
        buf: list[str] = []
        depth = 0
        for ch in section:
            if ch in "(（":
                depth += 1
            elif ch in ")）":
                depth = max(0, depth - 1)
            if ch in ",，" and depth == 0:
                if "".join(buf).strip():
                    parts.append("".join(buf).strip())
                buf = []
            else:
                buf.append(ch)
        if "".join(buf).strip():
            parts.append("".join(buf).strip())
    return parts


def _group_tokens(groups: dict[str, float], display: dict[str, Any] | None) -> dict[str, str]:
    tokens: dict[str, str] = {gid: gid for gid in groups}
    if isinstance(display, dict):
        for tok, gid in display.items():
            if str(gid) in groups and str(tok):
                tokens[str(tok)] = str(gid)
    # Stable ordinal labels A/B/C are accepted only when not already bound by
    # the server-side alias map to a different group.
    for i, gid in enumerate(groups):
        letter = chr(65 + i)
        if letter not in tokens:
            tokens[letter] = gid
    return tokens


def _refs(text: str, token_re: re.Pattern[str], lookup: dict[str, str]) -> list[str]:
    out: list[str] = []
    for m in token_re.finditer(text):
        raw = m.group(0)
        gid = lookup.get(raw) or lookup.get(raw.upper())
        if gid and gid not in out:
            out.append(gid)
    return out


def _validate_group(answer: str, evidence: list[dict[str, Any]], contract: dict[str, Any]) -> list[dict[str, Any]]:
    usable = _usable(evidence)
    metric = contract.get("metric")
    candidates = _compare_candidates(usable, metric)
    if not candidates:
        return [_contract_issue(0, "missing_required_evidence", "no successful compare_groups result for the contracted metric")]
    _e, p = candidates[-1]
    groups: dict[str, float] = {}
    for g in p.get("groups") or []:
        if isinstance(g, dict) and g.get("group") is not None:
            try:
                groups[str(g["group"])] = float(g.get("mean"))
            except Exception:  # noqa: BLE001
                continue
    if len(groups) < 2:
        return [_contract_issue(0, "missing_group_means", "tool result has no usable group means")]
    overall_p = p.get("p_value")
    overall_stat = p.get("statistic")
    if not _finite_number(overall_p) or not _finite_number(overall_stat):
        return [_contract_issue(0, "missing_required_evidence", "group comparison requires a real statistic and p-value")]
    if not 0.0 <= float(overall_p) <= 1.0:
        return [_contract_issue(0, "missing_required_evidence", "group comparison p-value is outside [0, 1]")]
    posthoc: dict[frozenset[str], dict[str, Any]] = {}
    for row in p.get("posthoc") or []:
        if isinstance(row, dict) and row.get("a") is not None and row.get("b") is not None:
            posthoc[frozenset((str(row["a"]), str(row["b"])))] = row
    if contract.get("exclusions"):
        nc = p.get("n_effective")
        ne = p.get("n_excluded")
        if not isinstance(nc, (int, float)) or not isinstance(ne, (int, float)) or ne < 1:
            return [_contract_issue(0, "semantic_exclusion_not_applied", "confirmed exclusion rule was not applied to statistical input")]
    if not answer.strip():
        return [_contract_issue(0, "missing_primary_result", "empty answer")]
    overall_sig = float(overall_p) < 0.05
    top = max(groups, key=lambda k: groups[k])
    bottom = min(groups, key=lambda k: groups[k])
    issues: list[dict[str, Any]] = []
    answer_plain = answer.replace("**", "").replace("`", "")
    tokens = _group_tokens(groups, contract.get("group_display"))
    lookup = {str(k): str(v) for k, v in tokens.items()}
    alternatives = sorted(lookup, key=len, reverse=True)
    token_re = re.compile(r"(?<![A-Za-z0-9_])(?:" + "|".join(re.escape(t) for t in alternatives) + r")(?![A-Za-z0-9_])", re.I)
    covered_pairs: set[frozenset[str]] = set()
    overall_claims: list[tuple[bool, bool]] = []
    for sentence in re.split(r"[。！？!?\n]+", answer_plain):
        if not sentence.strip():
            continue
        clauses = _split_top_level(sentence)
        merged: list[tuple[str, list[str]]] = []
        for cl in clauses:
            refs = _refs(cl, token_re, lookup)
            # Attach a bare "p=..." continuation to the preceding pair, but never
            # absorb an independent significance/omnibus/winner assertion.  The
            # old unconditional merge let "A-B不显著，但整体显著" overwrite the
            # pair's negation with a positive claim.
            continuation = (
                not refs
                and bool(_p_values(cl))
                and not re.search(r"显著|总体|整体|omnibus|检验|最高|最低|最好|最差", cl, re.I)
            )
            if merged and continuation and merged[-1][1]:
                merged[-1] = (merged[-1][0] + "，" + cl, merged[-1][1])
            else:
                merged.append((cl, refs))
        for cl, refs in merged:
            has_pos_sig, has_neg_sig = statistical_polarity(cl)
            if not refs and not _p_values(cl) and not has_pos_sig and not has_neg_sig and not re.search(r"显著", cl):
                continue
            ps = _p_values(cl)
            # Build the actual ordered pair assertions in this clause.  A
            # directional connector binds its left/right group mentions
            # explicitly ("A、B均高于C" -> A>C and B>C), rather than treating a
            # three-group sentence as an omnibus claim or relying on global
            # evidence.  "A比B高" has two refs and keeps text order.
            pair_claims: list[tuple[str, str, str | None]] = []
            if len(refs) == 2 and (has_pos_sig or has_neg_sig or ps or _HIGHER.search(cl) or _LOWER.search(cl)):
                lower_w = _LOWER.search(cl)
                higher_w = _HIGHER.search(cl)
                direction = "lower" if lower_w and not higher_w else ("higher" if higher_w and not lower_w else None)
                pair_claims.append((refs[0], refs[1], direction))
            elif len(refs) >= 3:
                for connector, direction in ((_HIGHER_THAN, "higher"), (_LOWER_THAN, "lower")):
                    for m in connector.finditer(cl):
                        left = _refs(cl[:m.start()], token_re, lookup)
                        right = _refs(cl[m.end():], token_re, lookup)
                        for a in left:
                            for b in right:
                                if a != b and (a, b, direction) not in pair_claims:
                                    pair_claims.append((a, b, direction))
                if not pair_claims:
                    alt = "(?:" + "|".join(re.escape(t) for t in alternatives) + ")"
                    explicit_pair = re.compile(rf"({alt})\s*(?:-|–|—|/|vs\.?)\s*({alt})", re.I)
                    for m in explicit_pair.finditer(cl):
                        a = lookup.get(m.group(1)) or lookup.get(m.group(1).upper())
                        b = lookup.get(m.group(2)) or lookup.get(m.group(2).upper())
                        if a and b and a != b and (a, b, None) not in pair_claims:
                            pair_claims.append((a, b, None))
                if not pair_claims and _ALL_PAIRS.search(cl) and (has_pos_sig or has_neg_sig):
                    pair_claims = [(a, b, None) for i, a in enumerate(groups) for b in list(groups)[i + 1:]]
            elif not refs and _ALL_PAIRS.search(cl) and posthoc and (has_pos_sig or has_neg_sig):
                for row_key in posthoc:
                    a, b = sorted(row_key)
                    pair_claims.append((a, b, None))

            if pair_claims:
                for a, b, direction in pair_claims:
                    key = frozenset((a, b))
                    pair = posthoc.get(key)
                    covered_pairs.add(key)
                    if pair is None:
                        issues.append(_contract_issue(0, "unsupported_pairwise_claim", "pairwise claim is not present in adjusted posthoc"))
                    if direction == "lower" and not (groups[a] < groups[b]):
                        issues.append(_contract_issue(0, "direction_mismatch", "claimed lower direction contradicts tool means"))
                    if direction == "higher" and not (groups[a] > groups[b]):
                        issues.append(_contract_issue(0, "direction_mismatch", "claimed higher direction contradicts tool means"))
                    if pair is not None and (has_pos_sig or has_neg_sig):
                        p_adj = pair.get("p_adj")
                        sig_adj = bool(pair.get("significant")) if "significant" in pair else (isinstance(p_adj, (int, float)) and p_adj < 0.05)
                        if has_pos_sig and not sig_adj:
                            issues.append(_contract_issue(0, "significance_mismatch", "pairwise significance claim contradicts adjusted posthoc result"))
                        if has_neg_sig and sig_adj:
                            issues.append(_contract_issue(0, "significance_mismatch", "pairwise non-significance claim contradicts adjusted posthoc result"))
                # Bind quoted p values to the asserted pair(s).  Adjusted p is
                # the default; raw p is admitted only when named as raw.
                allowed: list[Any] = []
                for a, b, _direction in pair_claims:
                    pair = posthoc.get(frozenset((a, b)))
                    if pair is None:
                        continue
                    allowed.append(pair.get("p_adj"))
                    if _RAW_P.search(cl):
                        allowed.append(pair.get("p_raw"))
                if _OVERALL.search(cl):
                    allowed.append(overall_p)
                for x in ps:
                    if not any(_p_match(x, v) for v in allowed):
                        issues.append(_contract_issue(0, "p_value_mismatch", "quoted p-value does not belong to the asserted comparison"))
                # A sentence may carry both a pairwise verdict and an explicit
                # omnibus verdict; check the latter independently.
                if _OVERALL.search(cl) and (has_pos_sig or has_neg_sig):
                    overall_claims.append((has_pos_sig, has_neg_sig))
                    if has_pos_sig and not overall_sig:
                        issues.append(_contract_issue(0, "statistical_conclusion_mismatch", "claims significance while contracted omnibus test is not significant"))
                    if has_neg_sig and overall_sig:
                        issues.append(_contract_issue(0, "statistical_conclusion_mismatch", "denies overall significance supported by tool"))
            else:
                # Non-pair clauses may describe the omnibus test or quote its p.
                if has_pos_sig or has_neg_sig:
                    overall_claims.append((has_pos_sig, has_neg_sig))
                    if has_pos_sig and not overall_sig:
                        issues.append(_contract_issue(0, "statistical_conclusion_mismatch", "claims significance while contracted omnibus test is not significant"))
                    if has_neg_sig and overall_sig:
                        issues.append(_contract_issue(0, "statistical_conclusion_mismatch", "denies overall significance supported by tool"))
                if ps and not refs:
                    for x in ps:
                        if not _p_match(x, overall_p):
                            issues.append(_contract_issue(0, "p_value_mismatch", "quoted omnibus p-value does not match the tool result"))
            # Winner assertions share the ranking grammar with the aggregate
            # contract and the quality gate: guarded/hedged nouns, tie wording,
            # direction and postposed subjects ("最高的是 b") all resolve the
            # same way.  A coarsened/equal top or bottom cannot be a unique
            # extreme, while an explicit tie statement remains allowed.
            top_value = max(groups.values())
            bottom_value = min(groups.values())
            tie_high = sum(1 for v in groups.values() if v == top_value) > 1
            tie_low = sum(1 for v in groups.values() if v == bottom_value) > 1
            if isinstance(p.get("approximation"), dict):
                if p.get("top_distinguishable") is False:
                    tie_high = True
                if p.get("bottom_distinguishable") is False:
                    tie_low = True
            for rank_claim in ranking_claims(cl):
                direction = str(rank_claim["direction"])
                if tie_high if direction == "high" else tie_low:
                    issues.append(_contract_issue(
                        0, "unsupported_precise_ranking",
                        "equal/coarsened group values tie; do not assert a unique extreme",
                    ))
                    continue
                raw_subject = ranking_subject(cl, rank_claim, alternatives)
                subject = None
                if raw_subject is not None:
                    subject = lookup.get(raw_subject) or lookup.get(raw_subject.upper()) or raw_subject
                if subject in groups:
                    expected = top if direction == "high" else bottom
                    if subject != expected:
                        issues.append(_contract_issue(
                            0, "winner_mismatch",
                            "claimed best/worst/fastest group is not the measured extreme",
                        ))

    # Required structured result slots.  Natural-language synonyms are accepted,
    # but the actual tool values must be present and consistent.
    def slot(slot_name: str, detail: str) -> None:
        issues.append(_contract_issue(0, "required_slot_missing", f"slot:{slot_name}: {detail}"))

    n_eff = p.get("n_effective")
    if isinstance(n_eff, (int, float)):
        m = re.search(r"有效(?:样本|样本量|记录|观测)?\s*(?:量)?\s*(?:为|=|：|:|是)?\s*(\d+)", answer_plain)
        group_n = re.search(r"(?:各组|每组|三组各|有效样本各)\s*(?:各|均为|为|=|：|:)?\s*(\d+)\s*(?:条|个)?", answer_plain)
        ok_n = False
        if m and abs(float(m.group(1)) - float(n_eff)) < 0.01:
            ok_n = True
        if not ok_n and group_n and len(groups) * int(group_n.group(1)) == int(n_eff):
            ok_n = True
        if not ok_n:
            slot("effective_n", f"answer must state effective n={n_eff}")
    n_exc = p.get("n_excluded")
    if isinstance(n_exc, (int, float)) and n_exc > 0:
        m = re.search(r"(?:排除|剔除|移除|删去|excluded)\s*(?:了|:)?\s*(\d+)", answer_plain, re.I)
        if not m or abs(float(m.group(1)) - float(n_exc)) >= 0.01:
            slot("excluded_n", f"answer must disclose excluded n={n_exc}")
    n_miss = p.get("n_missing")
    if isinstance(n_miss, (int, float)) and n_miss > 0:
        m = re.search(r"(\d+)\s*(?:个|条|行)?\s*(?:缺失|missing)", answer_plain, re.I) or re.search(r"(?:缺失(?:值)?(?:数|记录)?\s*(?:为|=|：|:)?\s*)(\d+)", answer_plain, re.I)
        if not m or abs(float(m.group(1)) - float(n_miss)) >= 0.01:
            slot("missing_n", f"answer must disclose missing n={n_miss}")
    if not all(_number_in(answer_plain, v) for v in groups.values()):
        slot("group_means", "answer must report each group mean from the tool")
    stat = p.get("statistic")
    omnibus_ok = _number_in(answer_plain, overall_p) and _number_in(answer_plain, stat)
    omnibus_ok = omnibus_ok and bool(overall_claims)
    if not omnibus_ok:
        slot("omnibus", "answer must report the omnibus statistic/p and its significance")
    effect = p.get("effect")
    effect_value = effect.get("value") if isinstance(effect, dict) else None
    if not isinstance(effect_value, (int, float)) or not _number_in(answer_plain, effect_value):
        slot("effect_size", "answer must report the tool effect size")
    if posthoc:
        missing_pairs = [sorted(k) for k in posthoc if k not in covered_pairs]
        if missing_pairs:
            slot("adjusted_posthoc", "answer must state the adjusted result for every posthoc pair")
        else:
            # At least one p per pair must be the adjusted/raw value of that pair.
            pair_p_ok = True
            for row in posthoc.values():
                vals = [x for x in (row.get("p_adj"), row.get("p_raw")) if isinstance(x, (int, float))]
                # Check per clause once more: any p in the answer matching this
                # pair is adequate here; mismatches were already rejected above.
                pair_p_ok = any(any(_p_match(x, v) for v in vals) for x in _p_values(answer_plain))
                if not pair_p_ok:
                    break
            if not pair_p_ok:
                slot("adjusted_posthoc", "answer must report adjusted p-values for posthoc pairs")
    if not _LIMITATION.search(answer_plain):
        slot("direction_and_uncertainty", "answer must state uncertainty/limitations and avoid causal overclaim")
    return issues


def validate_contract(answer: str, evidence: list[dict[str, Any]], contract: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Return deterministic contract violations; never accepts a model self-report."""
    if not contract or not contract.get("required"):
        return []
    kind = contract.get("kind")
    usable = _usable(evidence)
    issues: list[dict[str, Any]] = []
    if kind == "predictive_model":
        ok_models = []
        for e in usable:
            if str(e.get("name")) not in _TRAIN_TOOLS:
                continue
            p = _payload(e)
            if p is not None and _model_metrics(p):
                ok_models.append((e, p))
        if not ok_models:
            return [_contract_issue(0, "missing_required_model_evidence", "no successful evaluated model evidence")]
        if not _positive_go_live(answer):
            return []
        e, p = ok_models[-1]
        metrics = _model_metrics(p)
        policy = contract.get("go_live_policy") or {}
        min_auc = float(policy.get("min_roc_auc", 0.70))
        min_gain = float(policy.get("min_accuracy_gain", 0.10))
        min_test = int(policy.get("min_test_n", 20))
        roc = metrics.get("roc_auc", metrics.get("auc"))
        if roc is None or roc < min_auc:
            issues.append(_contract_issue(0, "go_live_insufficient_metric", f"go-live requires roc_auc >= {min_auc}"))
        gain = metrics.get("accuracy_minus_baseline")
        if gain is None:
            acc = metrics.get("accuracy")
            base = metrics.get("baseline_accuracy")
            gain = acc - base if acc is not None and base is not None else None
        if gain is None or gain < min_gain:
            issues.append(_contract_issue(0, "go_live_insufficient_baseline_gain", f"go-live requires accuracy gain >= {min_gain} over baseline"))
        n_test = p.get("n_test")
        has_cv = _has_nonempty_cv(p)
        if not has_cv and not (isinstance(n_test, (int, float)) and n_test >= min_test):
            issues.append(_contract_issue(0, "go_live_missing_validation", f"go-live requires a holdout with n_test >= {min_test} or cross-validation"))
        if not _LIMITATION.search(answer or ""):
            issues.append(_contract_issue(0, "go_live_missing_limitations", "go-live recommendation must disclose limitations and monitoring conditions"))
        mentioned = any(_number_in(answer, v) for k, v in metrics.items() if k not in {"baseline_accuracy", "accuracy_minus_baseline"})
        if not mentioned:
            issues.append(_contract_issue(0, "go_live_missing_reported_metric", "go-live recommendation must report the evaluated metric"))
        return issues
    if kind == "data_feasibility":
        if _positive_go_live(answer):
            issues.append(_contract_issue(0, "unsupported_go_live_claim", "feasibility review without trained model cannot recommend go-live"))
        if not re.search(r"风险|不足|不适合|局限|限制|不建议|泄漏|样本量|应先|需先|谨慎", answer or "", re.I):
            issues.append(_contract_issue(0, "required_slot_missing", "slot:feasibility_limitations: feasibility answer must explain sample/data risks or limitations"))
        return issues
    if kind == "aggregate_ranking":
        payloads = [p for e in usable if e.get("name") == "aggregate" for p in [_payload(e)] if isinstance(p, dict)]
        if not payloads:
            return [_contract_issue(0, "missing_required_evidence", "ranking requires a successful aggregate result")]
        p = payloads[-1]
        top = p.get("top") if isinstance(p.get("top"), list) else []
        values = [row[1] for row in top if isinstance(row, (list, tuple)) and len(row) >= 2 and isinstance(row[1], (int, float))]
        if top and values:
            for v in values:
                if not _number_in(answer or "", v):
                    issues.append(_contract_issue(0, "required_slot_missing", "slot:aggregate_values: ranking answer must include the aggregated values computed by the tool"))
                    break
        answer_plain = answer.replace("**", "").replace("`", "")
        high_ok = not (
            isinstance(p.get("approximation"), dict) and p.get("top_distinguishable") is False
        )
        low_ok = not (
            isinstance(p.get("approximation"), dict) and p.get("bottom_distinguishable") is False
        )
        groups = [str(row[0]) for row in top if isinstance(row, (list, tuple)) and len(row) >= 2]
        other_groups: set[str] = set()
        # Some aggregates expose relabelled wire rows while the answer uses the
        # server alias map.  Both labels are legitimate names; correctness is
        # checked only when the sentence names a group we can bind.
        claims = ranking_claims(answer_plain)
        bad_direction = False
        for claim in claims:
            direction = str(claim["direction"])
            ambiguous = (not high_ok) if direction == "high" else (not low_ok)
            if ambiguous:
                bad_direction = True
                continue
            if groups:
                expected = groups[0] if direction == "high" else groups[-1]
                subject = ranking_subject(answer_plain, claim, groups + sorted(other_groups))
                if subject is not None and subject.upper() != expected.upper():
                    issues.append(_contract_issue(0, "winner_mismatch", "claimed best/worst group is not the measured aggregate extreme"))
        if bad_direction:
            issues.append(_contract_issue(0, "unsupported_precise_ranking", "coarsened values tie at display precision for this direction; do not assert a unique extreme or precise ranking"))
        if "ranking_winner" in (contract.get("required_slots") or []):
            truthful_tie = tie_mentioned(answer_plain) and (not high_ok or not low_ok)
            if not claims and not truthful_tie:
                issues.append(_contract_issue(0, "required_slot_missing", "slot:ranking_winner: ranking answer must identify the leading group or explicit tie"))
        return issues
    if kind == "group_comparison_dual":
        for metric in contract.get("metrics") or []:
            if not _compare_candidates(usable, metric):
                issues.append(_contract_issue(0, "missing_required_evidence", f"no successful compare_groups result for {metric}"))
        if re.search(r"综合(?:排名|最好|最优|第一|表现)|总体(?:最好|第一)|最值得", answer or "", re.I):
            issues.append(_contract_issue(0, "composite_ranking_not_allowed", "the user requested two dimensions described separately, without a composite ranking"))
        return issues
    if kind == "group_comparison":
        if not contract.get("metric"):
            return [_contract_issue(0, "metric_unresolved_requires_clarification", "no confirmed or explicit primary metric for the comparison")]
        return _validate_group(answer, evidence, contract)
    if kind == "general_analysis":
        if not any(str(e.get("name")) in _DATA_TOOLS for e in usable):
            return [_contract_issue(0, "missing_required_evidence", "data-oriented analysis requires at least one successful data tool result")]
        if _ATTRIBUTION.search(answer or "") and not any(
            str(e.get("name")) in _INFER_TOOLS and _has_test_result(_payload(e))
            for e in usable
        ):
            issues.append(_contract_issue(0, "unsupported_qualitative_attribution", "attribution about this data requires inferential tool evidence; metadata alone is insufficient"))
        return issues
    if kind == "dataset_overview":
        return []
    return issues


def validate_skill_contract(answer: str, evidence: list[dict[str, Any]], loaded_skills: list[Any]) -> list[dict[str, Any]]:
    """Small built-in skill-specific output contracts (versioned by catalog)."""
    loaded = {(str(getattr(s, "name", "")), str(getattr(s, "version", ""))) for s in (loaded_skills or [])}
    if ("data-quality-audit", "1.0") not in loaded:
        return []
    usable = _usable(evidence)
    reports = [p for e in usable if e.get("name") == "quality_report" for p in [_payload(e)] if isinstance(p, dict)]
    if not reports:
        return [_contract_issue(0, "skill_data_quality_missing_quality_report", "data-quality-audit requires a successful quality_report tool result")]
    q = reports[-1]
    issues: list[dict[str, Any]] = []
    score = q.get("quality_score")
    if isinstance(score, (int, float)) and not _number_in(answer or "", score):
        issues.append(_contract_issue(0, "skill_data_quality_missing_score", "quality audit answer must report the verified quality score"))
    if not re.search(r"覆盖|缺失|重复|异常|局限|限制|分母|质量评分|质量分数", answer or ""):
        issues.append(_contract_issue(0, "skill_data_quality_missing_coverage_or_limits", "quality audit answer must cover quality findings and limitations"))
    return issues


__all__ = ["build_task_contract", "contract_evidence_satisfied", "validate_contract", "validate_skill_contract"]
