from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

from .r12_claims import ranking_claims, ranking_subject, statistical_polarity

# Numeric claim tokenizer for the answer side.  Values are compared with the
# locally parsed, already-sanitized tool payloads; the model never grades itself.
_NUM = re.compile(r"(?<![A-Za-z_])(?:-?\d{1,3}(?:,\d{3})+|-?\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?%?")
_CAUSAL = re.compile(
    r"导致|引起|造成|证明|必然|根本原因|驱动|使得|"
    r"(?i:\b(?:caus(?:e|es|ed|ing)|leads? to|due to|proves?|root cause|drives?|results? in)\b)"
)
_STAT = re.compile(
    r"显著|置信区间|统计上显著|回归结果表明|"
    r"(?i:\b(?:significant|significantly|statistically|confidence interval)\b)"
)
_SIG = re.compile(r"显著|(?i:\b(?:significant|significantly|statistically)\b)")
_NEG_SIG = re.compile(
    r"不具有?(?:统计(?:学)?)?显著(?:性)?|不具(?:统计(?:学)?)?显著(?:性)?|"
    r"不显著|无显著|并无显著|未(?:发现|观察到|检测到|见)(?:统计(?:学)?)?显著|"
    r"未达(?:到)?显著|没有显著|无统计学|并非显著|显著性(?:不成立|未成立)|"
    r"差异无统计(?:学)?意义|无统计(?:学)?意义|"
    r"不统计学显著|difference\s+was\s+not|no\s+significant|not\s+statistically|not\s+significant|"
    r"(?i:\bnon[- ]?significant\b)"
)
_NO_DIFF = re.compile(
    r"无差异|没有差异|不存在差异|无统计(?:学)?差异|没有统计(?:学)?差异|差异无统计(?:学)?意义|"
    r"无影响|没有影响|完全相同|完全一致|零效应|"
    r"(?i:\b(?:no\s+difference|no\s+effect|identical|zero\s+effect|equivalent)\b)"
)
_NO_DIFF_CAVEAT = re.compile(
    r"(?:不等于|不能说明|不能声称|并不能|并不意味着|并非|不是|不能据此(?:认为|说|推断)?|不可(?:说|认为)|不能把|不等同于|切勿|不要)"
    r"[^。！？!?；;\n]{0,16}$"
)
_MODEL_ASSERT = re.compile(
    r"(?:可以|可|适合|能够|已准备好|具备条件|建议|推荐)[^。；，,\n]{0,10}"
    r"(?:上线|投入生产|部署|用于预测|用于生产|预测客户|建模应用)|"
    r"(?:模型|预测)(?:的)?(?:效果|表现|结果|能力|准确率|AUC|F1|ROC|泛化|性能)[^。；，,\n]{0,10}"
    r"(?:良好|优秀|很好|很强|不错|可靠|准确|有效|达标|满足)|"
    r"(?:模型|预测)(?:很|较|非常|足够)?(?:准确|有效|可靠)|"
    r"(?:模型|预测)的?(?:泛化|预测|推断)(?:能力|表现|性能|效果)?"
    r"[^。；，,\n]{0,8}(?:良好|优秀|很好|很强|不错|可靠|准确|有效|稳定|达标)|"
    r"(?:具有|具备|显示出?)(?:良好|优秀|可靠|较强|很强)的?(?:泛化|预测)(?:能力|性能|效果)",
    re.I,
)
_MODEL_METRIC_ASSERT = re.compile(
    r"(?:AUC|ROC|F1|R²|R2)\s*(?:为|=|＝|达到|高达)\s*[-+]?\d", re.I,
)
_CHART_ASSERT = re.compile(
    r"(?:如|见|下|上)图(?:所示)?|图表(?:显示|表明|可以看出|说明)|"
    r"图中(?:显示|可以看出|表明)|(?:ROC|PR|残差|分布)曲线(?:显示|表明|说明)|"
    r"(?:已|已经|成功|完成|为你|已为你)(?:为你)?(?:生成|绘制|画出|输出|制作|创建|给出)(?:了)?"
    r"[^。！？!?；;，,\n]{0,30}(?:箱线图|直方图|散点图|柱状图|条形图|折线图|饼图|残差图|曲线|图形|图表|图)|"
    r"(?:生成|绘制|画出|输出|制作|创建|给出)了[^。！？!?；;，,\n]{0,30}"
    r"(?:箱线图|直方图|散点图|柱状图|条形图|折线图|饼图|残差图|曲线|图形|图表)|"
    r"(?:箱线图|直方图|散点图|柱状图|条形图|折线图|饼图|残差图|图表)(?:已|已经)(?:生成|绘制|完成)|"
    r"图(?:见上|见下|如下)|(?:下|上)图(?:可见|展示|呈现)|"
    r"(?i:\b(?:i\s+)?(?:have\s+|has\s+)?(?:generated|created|drawn|plotted|produced|saved)\s+"
    r"(?:a\s+|an\s+|the\s+)?[^.!?;\n]{0,35}\b(?:chart|plot|figure|graph|histogram|boxplot|curve)\b)",
    re.I,
)
_CLAIM_CAVEAT = re.compile(
    r"(?:不能|不可|不得|不应|不宜|不建议|不推荐|不适合|无法|尚未|暂不|没有|缺少|尚无|"
    r"并非|不是|不一定|需(?:要)?(?:先|进一步)?|须先|应先|只有|若未|如果未|不具备|尚未训练|"
    r"建议|应该|应当|如需|可以通过)"
    r"[^。！？!?；;\n]{0,16}$"
)
_CHART_TOOLS = re.compile(r"^(?:plot_|chart_|.*_(?:plot|chart|roc))", re.I)
_STRONG = re.compile(
    r"大幅|明显|更高|更低|最高|最低|最多|最少|优于|劣于|领先|落后|更快|更慢|更强|更弱|"
    r"偏高|偏低|较高|较低|较好|较差|良好|优秀|更好|更差|"
    r"(?i:\b(?:higher|lower|highest|lowest|most|least|better|worse|best|worst|outperform\w*|underperform\w*|leading|lagging|faster|slower|stronger|weaker)\b)"
)
_STRONG_MAGNITUDE = re.compile(
    r"大幅|明显|领先|落后|优于|劣于|高出|低出|更快|更慢|更强|更弱|更好|更差|"
    r"(?i:\b(?:substantially|clearly|much|far|dramatically|outperform\w*|underperform\w*|leading|lagging)\b)"
)
_RANK_WIN = re.compile(
    r"最高|最低|最大|最小|最多|最少|第一|最好|最差|领先|垫底|首位|top|highest|lowest|largest|smallest|best|worst",
    re.I,
)
_RANK_HEDGE = re.compile(
    r"近似|约|大约|左右|不可区分|无法区分|难以区分|不能区分|并列|同值|接近|相当|约等于|近似值|"
    r"无法确定|不能确定|无法判断|不能判断|不确定|需要进一步|"
    r"(?i:\b(?:approximate(?:ly)?|approx|indistinguishable|tied?|close|similar|about|around|cannot distinguish|can't distinguish|uncertain|further analysis)\b)",
)
_ABSOLUTE = re.compile(
    r"总是|从未|必然|唯一|绝对|完全保证|100\s*%\s*确定|一定会|"
    r"(?i:\b(?:always|never|guarantee(?:d|s)?|absolute|definitely|undeniably)\b|100\s*%\s*(?:certain|sure|confidence))"
)
_DATA_CUE = re.compile(
    r"数据|字段|该列|此列|列名|列中|列的值|行数|行记录|记录|缺失|均值|中位数|合计|总计|"
    r"平均|共有|一共|共计|退款|订单|客户|渠道|地区|销售额|收入|利润|转化|占比|百分比|百分之|"
    r"率为|毛利率|增长率|利率|比率|比例|准确率|高达|达到|超过|至少|大约|左右|增加|减少|"
    r"增长|降低|提升|上升|下降|把握|置信|样本|显著|导致|偏高|偏低|表现(?:良好|较差)|多少|几个|"
    r"(?i:\b(?:data|dataset|row|rows|column|columns|field|fields|missing|mean|median|average|total|sum|"
    r"refund\w*|orders?|customers?|channels?|regions?|sales|revenue|profit\w*|conversion|rate|rates|ratio|"
    r"percent\w*|accuracy|confiden\w*|samples?|significant\w*|caus\w*|margin|growth|increase[ds]?|decrease[ds]?|"
    r"approximately|at least|exceed\w*)\b)"
)
_COMPARE_SUPPORT = frozenset(
    {
        # A descriptive aggregate ranking ("X is the highest") is strong
        # wording supported by the computed aggregate values, not a
        # hypothesis test.  Magnitude claims still require inferential
        # support through _STRONG_MAGNITUDE below.
        "aggregate",
        "compare_groups", "compare_models", "correlation_matrix",
        "test_relationship", "fit_regression", "two_way_anova", "ab_test",
        "time_drift", "distribution_fit", "train_tree", "train_forest",
        "train_mlp", "train_timeseries", "cluster",
    }
)
_INFERENTIAL = frozenset(
    {
        "correlation_matrix", "compare_groups", "compare_models", "test_relationship",
        "ab_test", "fit_regression", "two_way_anova", "bootstrap_ci", "time_drift",
        "train_tree", "train_forest", "train_mlp", "train_timeseries", "cluster",
        "distribution_fit", "vif_report", "power_analysis",
    }
)
_SENTENCE_SPLIT = re.compile(r"(?<=[。！？!?；;])|\n+")


def _sha(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _numbers(text: str) -> list[str]:
    """Extract claim numbers, excluding citation/step/alias identifiers."""
    cleaned = re.sub(r"\[E\d+\]", " ", text or "")
    cleaned = re.sub(r"(?m)^\s*(?:[-*]\s*)?\d+[.)、]\s+", " ", cleaned)
    cleaned = re.sub(r"\b(?:cat|f)_?\d+\b", " ", cleaned)
    cleaned = re.sub(r"\[(?:\d+)\]", " ", cleaned)
    out: list[str] = []
    for match in _NUM.finditer(cleaned):
        token = match.group(0)
        before = cleaned[max(0, match.start() - 1):match.start()]
        if before in ("E", "_", "@", "#"):
            continue
        out.append(token)
    return out


def _evidence_numbers(content: str) -> tuple[set[float], set[float]]:
    values: set[float] = set()
    explicit_percent_raw: set[float] = set()
    for token in _numbers(content):
        raw = token.replace(",", "")
        percent = raw.endswith("%")
        if percent:
            raw = raw[:-1]
        try:
            value = float(raw)
        except ValueError:
            continue
        if math.isfinite(value):
            values.add(value)
            if percent:
                explicit_percent_raw.add(value)
                values.add(value / 100.0)
    return values, explicit_percent_raw


def _matches(value: float, evidence: set[float], decimals: int) -> bool:
    tolerance = max(0.5 * (10 ** (-min(decimals, 8))), abs(value) * 1e-9, 1e-9)
    for seen in evidence:
        if abs(value - seen) <= tolerance:
            return True
    return False


def _token_matches(token: str, known: set[float], explicit_percent_raw: set[float]) -> bool:
    """Whether one claim number is supported by a given evidence-number set."""
    raw = token.replace(",", "")
    percent = raw.endswith("%")
    if percent:
        raw = raw[:-1]
    try:
        value = float(raw)
    except ValueError:
        return False
    decimals = len(raw.split(".", 1)[1]) if "." in raw else 0
    if percent:
        # A percentage can match a ratio (0.732), or an explicitly
        # percent-formatted tool value (73.2%), never a bare count 24.
        return _matches(value / 100.0, known, max(decimals + 2, 2)) or _matches(
            value, explicit_percent_raw, decimals
        )
    return _matches(value, known, decimals)


def _claim_evidence_ids(
    nums: list[str],
    ok_evidence: list[dict[str, Any]],
    *,
    causal: bool,
    statistical: bool,
    strong: bool,
    magnitude: bool,
) -> list[str]:
    """Evidence ids that actually match this claim's numbers and tool class.

    This is deliberately conservative: numbers must all be present in one
    real result, and comparative/inferential wording only cites results from
    the corresponding static tool families.  It is still a deterministic
    lexical check, not a semantic proof of the claim.
    """
    ids: list[str] = []
    for item in ok_evidence:
        name = str(item.get("name") or "")
        if causal and "causal" not in name:
            continue
        if (statistical or magnitude) and name not in _INFERENTIAL:
            continue
        if strong and not (statistical or magnitude) and name not in _COMPARE_SUPPORT:
            continue
        values, percents = _evidence_numbers(str(item.get("content") or ""))
        if nums and not all(_token_matches(token, values, percents) for token in nums):
            continue
        if not nums and not (causal or statistical or strong):
            continue
        ids.append(str(item.get("id")))
    return ids[-8:]


def _statistical_polarity(ok_evidence: list[dict[str, Any]]) -> tuple[bool, bool]:
    """Return (any positive significant evidence, any non-significant evidence).

    A p-value and its ``significant`` flag are read as data, never from the
    model's prose.  Negation in the answer must be matched to a negative
    result rather than borrowing any positive result elsewhere in the report.
    """
    positive = False
    negative = False

    def has_test_statistic(obj: Any) -> bool:
        """A p-value alone or a model-authored flag is not an inferential result."""
        stat_keys = {
            "statistic", "stat", "test_statistic", "chi2", "chi_square",
            "t_stat", "z_stat", "f_stat", "h_stat", "rho", "tau",
        }
        if isinstance(obj, dict):
            for key, value in obj.items():
                if (
                    str(key).lower() in stat_keys
                    and isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(float(value))
                ):
                    return True
                if isinstance(value, (dict, list)) and has_test_statistic(value):
                    return True
        elif isinstance(obj, list):
            return any(has_test_statistic(x) for x in obj)
        return False

    def visit(obj: Any) -> None:
        nonlocal positive, negative
        if isinstance(obj, dict):
            # An explicit corrected/omnibus significance flag is the tool's
            # verdict.  Never let an unadjusted p<.05 in the same record
            # override an explicit ``significant: false`` (or vice versa).
            explicit: bool | None = None
            for key, value in obj.items():
                if isinstance(value, bool) and "significant" in str(key).lower():
                    explicit = value
                    break
            if explicit is not None:
                if explicit:
                    positive = True
                else:
                    negative = True
            for key, value in obj.items():
                low = str(key).lower()
                if isinstance(value, bool) and "significant" in low:
                    continue
                if explicit is None and (
                    ("p_value" in low or "pvalue" in low or low in {"p", "pval", "p_val", "adj_p", "p_adj"})
                    and isinstance(value, (int, float, str)) and not isinstance(value, bool)
                ):
                    try:
                        p = float(str(value).strip().lstrip("<").replace(" ", ""))
                        if 0.0 <= p < 0.05:
                            positive = True
                        elif p >= 0.05:
                            negative = True
                    except (TypeError, ValueError):
                        pass
                if isinstance(value, (dict, list)):
                    visit(value)
        elif isinstance(obj, list):
            for item in obj:
                visit(item)

    for item in ok_evidence:
        if str(item.get("name") or "") not in _INFERENTIAL:
            continue
        try:
            parsed = json.loads(str(item.get("content") or ""))
        except (TypeError, ValueError):
            continue
        if not has_test_statistic(parsed):
            continue
        visit(parsed)
    return positive, negative


def _statistical_support(ok_evidence: list[dict[str, Any]]) -> bool:
    """Require a real positive inferential result, not a tool name."""
    return _statistical_polarity(ok_evidence)[0]


# ---------------------------------------------------------------------------
# Evidence-level statistical claim binding (R5 H03 follow-up)
#
# A global "some test was significant" flag lets a claim borrow significance
# from an unrelated test (another metric, another pair, or the omnibus test
# when the claim is about one pair).  The helpers below extract each real test
# verdict from trusted evidence records and bind a sentence clause to the
# verdict(s) that share its metric, pair, omnibus/adjusted scope.
# ---------------------------------------------------------------------------
_STAT_OVERALL_SCOPE = re.compile(
    r"整体|总体|各组|组间|所有组|全部组|组别之间|omnibus|overall|between[- ]?group|"
    r"all\s+groups|ANOVA|Kruskal|卡方|chi[- ]?square",
    re.I,
)
_STAT_ADJUSTED = re.compile(
    r"校正后|校正过的|经校正|调整后|经调整|多重比较|多重校正|多重检验|校正\s*p|调整\s*p|"
    r"adjusted|corrected|multiple[- ]comparison|Holm|Bonferroni|FDR|post[- ]?hoc",
    re.I,
)
_STAT_RAW = re.compile(r"未校正|未调整|原始\s*p|raw\s*p|unadjusted|名义\s*p", re.I)
_STAT_CONTRAST = re.compile(r"(?:但是?|然而|不过|可是|而(?!且|况)|\b(?:but|however|whereas)\b)", re.I)
_STAT_METRIC_KEY = re.compile(r"^(?:value_column|metric|column|field|target|outcome|feature|label|x|y)$", re.I)
_STAT_P_KEYS = ("p_value", "pvalue", "p", "pval", "p_val", "adj_p", "p_adj", "p_adjusted")


def _stat_clauses(sentence: str) -> list[str]:
    """Split a sentence into top-level clauses without breaking parentheses."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    i = 0
    text = sentence or ""
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in "(（":
            depth += 1
        elif ch in ")）":
            depth = max(0, depth - 1)
        if depth == 0 and ch in ",，;；":
            if "".join(buf).strip():
                parts.append("".join(buf).strip())
            buf = []
            i += 1
            continue
        if depth == 0:
            match = _STAT_CONTRAST.match(text, i)
            if match and "".join(buf).strip():
                parts.append("".join(buf).strip())
                buf = []
                i = match.end()
                continue
        buf.append(ch)
        i += 1
    if "".join(buf).strip():
        parts.append("".join(buf).strip())
    return parts


def _has_test_statistic(obj: Any) -> bool:
    stat_keys = {
        "statistic", "stat", "test_statistic", "chi2", "chi_square",
        "t_stat", "z_stat", "f_stat", "h_stat", "rho", "tau",
    }
    if isinstance(obj, dict):
        for key, value in obj.items():
            if (
                str(key).lower() in stat_keys
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value))
            ):
                return True
            if isinstance(value, (dict, list)) and _has_test_statistic(value):
                return True
    elif isinstance(obj, list):
        return any(_has_test_statistic(x) for x in obj)
    return False


def _explicit_significance(obj: dict[str, Any]) -> bool | None:
    for key, value in obj.items():
        if isinstance(value, bool) and "significant" in str(key).lower():
            return value
    return None


def _p_verdict(value: Any) -> bool | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        p = float(str(value).strip().lstrip("<").replace(" ", ""))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(p) or p < 0.0 or p > 1.0:
        return None
    return p < 0.05


def _payload_verdict(obj: dict[str, Any]) -> bool | None:
    explicit = _explicit_significance(obj)
    if explicit is not None:
        return explicit
    for key in _STAT_P_KEYS:
        if key in obj:
            verdict = _p_verdict(obj.get(key))
            if verdict is not None:
                return verdict
    return None


def _statistical_results(ok_evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize trusted inferential evidence into metric/scope-bound verdicts."""
    entries: list[dict[str, Any]] = []
    for item in ok_evidence:
        if str(item.get("name") or "") not in _INFERENTIAL:
            continue
        try:
            payload = json.loads(str(item.get("content") or ""))
        except (TypeError, ValueError):
            continue
        if not isinstance(payload, dict) or not _has_test_statistic(payload):
            continue
        metric = frozenset(
            str(value).strip().lower()
            for key, value in payload.items()
            if _STAT_METRIC_KEY.match(str(key)) and isinstance(value, str) and value.strip()
        )
        groups: list[str] = []
        if isinstance(payload.get("groups"), list):
            for row in payload["groups"]:
                if not isinstance(row, dict):
                    continue
                name = row.get("group", row.get("name"))
                if name is not None:
                    groups.append(str(name))
        top = _payload_verdict(payload)
        if top is not None:
            entries.append({
                "scope": "overall", "verdict": bool(top), "metric": metric,
                "pair": None, "adjusted": False, "groups": tuple(groups),
            })
        pair_rows: list[Any] = []
        for key in ("posthoc", "pairs", "comparisons", "pairwise"):
            if isinstance(payload.get(key), list):
                pair_rows = payload[key]
                break
        pair_entries = 0
        for row in pair_rows:
            if not isinstance(row, dict):
                continue
            a = row.get("a", row.get("group_a", row.get("group1", row.get("left"))))
            b = row.get("b", row.get("group_b", row.get("group2", row.get("right"))))
            if a is None or b is None:
                continue
            pair = frozenset((str(a), str(b)))
            explicit = _explicit_significance(row)
            raw_p = row.get("p_raw", row.get("p_value", row.get("pvalue", row.get("p"))))
            has_adj = any(k in row for k in ("p_adj", "p_adjusted", "adj_p"))
            adj_p = row.get("p_adj", row.get("p_adjusted", row.get("adj_p")))
            raw_verdict = _p_verdict(raw_p)
            adj_verdict = _p_verdict(adj_p) if has_adj else None
            if has_adj or (explicit is not None and raw_verdict is None):
                if adj_verdict is None and explicit is not None:
                    adj_verdict = explicit
            elif explicit is not None:
                raw_verdict = explicit
            if raw_verdict is not None:
                entries.append({
                    "scope": "pair", "verdict": bool(raw_verdict), "metric": metric,
                    "pair": pair, "adjusted": False, "groups": tuple(groups),
                })
                pair_entries += 1
            if adj_verdict is not None:
                entries.append({
                    "scope": "pair", "verdict": bool(adj_verdict), "metric": metric,
                    "pair": pair, "adjusted": True, "groups": tuple(groups),
                })
                pair_entries += 1
        if len(groups) == 2 and pair_entries == 0 and top is not None:
            # A two-group test is itself the direct pairwise comparison.
            entries.append({
                "scope": "pair", "verdict": bool(top), "metric": metric,
                "pair": frozenset(groups), "adjusted": False, "groups": tuple(groups),
            })
    return entries


def _known_groups(entries: list[dict[str, Any]]) -> list[str]:
    groups: set[str] = set()
    for entry in entries:
        for name in entry.get("groups") or ():
            if name:
                groups.add(str(name))
        for name in entry.get("pair") or ():
            if name:
                groups.add(str(name))
    return sorted(groups, key=len, reverse=True)


def _groups_mentioned(text: str, known: list[str]) -> list[str]:
    if not known:
        return []
    token_re = re.compile(
        r"(?<![A-Za-z0-9_])(?:" + "|".join(re.escape(n) for n in known) + r")(?![A-Za-z0-9_])",
        re.I,
    )
    found: list[str] = []
    lookup = {n.upper(): n for n in known}
    for match in token_re.finditer(text):
        name = lookup.get(match.group(0).upper(), match.group(0))
        if name not in found:
            found.append(name)
    return found


def _pair_mentioned(text: str, a: str, b: str) -> bool:
    def esc(value: str) -> str:
        return re.escape(value)
    connector = r"(?:与|和|跟|同|比|相比|对比|相对于|vs\.?|versus|[-–—/])"
    pat = (
        rf"(?<![A-Za-z0-9_])(?:{esc(a)})\s*{connector}\s*(?:{esc(b)})(?![A-Za-z0-9_])|"
        rf"(?<![A-Za-z0-9_])(?:{esc(b)})\s*{connector}\s*(?:{esc(a)})(?![A-Za-z0-9_])"
    )
    return bool(re.search(pat, text, re.I))


def _metric_mentions(text: str, entries: list[dict[str, Any]]) -> set[str]:
    tokens: set[str] = set()
    for entry in entries:
        tokens.update(entry.get("metric") or ())
    hits: set[str] = set()
    for token in tokens:
        if not token:
            continue
        if re.search(r"[A-Za-z0-9_]", token):
            if len(token) < 2:
                continue
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])", text, re.I):
                hits.add(token)
        elif token in text:
            hits.add(token)
    return hits


def _clause_stat_scope(
    clause: str, sentence: str, entries: list[dict[str, Any]],
) -> tuple[str, frozenset[str] | None, set[str], bool, bool]:
    known = _known_groups(entries)
    mentioned = _groups_mentioned(clause, known)
    overall_cue = bool(_STAT_OVERALL_SCOPE.search(clause))
    adjusted = bool(_STAT_ADJUSTED.search(clause))
    raw = bool(_STAT_RAW.search(clause))
    if raw:
        adjusted = False
    metric_hits = _metric_mentions(clause, entries) or _metric_mentions(sentence, entries)
    if len(mentioned) == 2 and (not overall_cue or _pair_mentioned(clause, mentioned[0], mentioned[1])):
        return "pair", frozenset(mentioned), metric_hits, adjusted, raw
    if overall_cue or len(mentioned) >= 2:
        return "overall", None, metric_hits, adjusted, raw
    return "any", None, metric_hits, adjusted, raw


def _bound_stat_verdicts(
    entries: list[dict[str, Any]], scope: str, pair: frozenset[str] | None,
    metric_hits: set[str], adjusted: bool, raw: bool,
) -> list[bool]:
    candidates = list(entries)
    if metric_hits:
        candidates = [e for e in candidates if (e.get("metric") or frozenset()) & metric_hits]
    if scope == "pair":
        if pair is None:
            return []
        candidates = [e for e in candidates if e["scope"] == "pair" and e["pair"] == pair]
        if raw:
            candidates = [e for e in candidates if not e["adjusted"]]
        elif adjusted:
            candidates = [e for e in candidates if e["adjusted"]]
    elif scope == "overall":
        candidates = [e for e in candidates if e["scope"] == "overall"]
        if adjusted:
            candidates = [e for e in candidates if e["adjusted"]]
    else:
        if adjusted:
            candidates = [e for e in candidates if e["adjusted"]]
        elif raw:
            candidates = [e for e in candidates if not e["adjusted"]]
    return [bool(e["verdict"]) for e in candidates]


def _statistical_binding(sentence: str, entries: list[dict[str, Any]]) -> tuple[list[str], bool, bool]:
    """Return (issue codes, positive claim supported, any statistical polarity)."""
    codes: list[str] = []
    positive_supported = False
    any_polarity = False
    for clause in _stat_clauses(sentence):
        positive, negative = statistical_polarity(clause)
        if not positive and not negative:
            continue
        any_polarity = True
        scope, pair, metric_hits, adjusted, raw = _clause_stat_scope(clause, sentence, entries)
        verdicts = _bound_stat_verdicts(entries, scope, pair, metric_hits, adjusted, raw)
        verdict_set = set(verdicts)
        if positive:
            if verdicts and verdict_set == {True}:
                positive_supported = True
            else:
                codes.append("unsupported_statistical_claim")
        if negative:
            if verdicts and verdict_set == {False}:
                pass
            elif verdicts and verdict_set == {True}:
                codes.append("statistical_claim_contradicts_evidence")
            else:
                codes.append("unsupported_statistical_claim")
    return codes, positive_supported, any_polarity


def _magnitude_supported(sentence: str, entries: list[dict[str, Any]]) -> bool:
    scope, pair, metric_hits, adjusted, raw = _clause_stat_scope(sentence, sentence, entries)
    verdicts = _bound_stat_verdicts(entries, scope, pair, metric_hits, adjusted, raw)
    return bool(verdicts) and set(verdicts) == {True}


def _nonempty_cv(payload: dict[str, Any]) -> bool:
    """Empty cv/cv_scores containers are not evidence of an evaluation."""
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


def _claims_no_difference(sentence: str) -> bool:
    """Detect an overclaim that non-significance proves no difference.

    Methodological reminders such as “不显著不等于无差异” are explicitly
    allowed; phrasing that turns a p >= .05 result into “无差异/无影响” is not.
    """
    for match in _NO_DIFF.finditer(sentence):
        prefix = sentence[max(0, match.start() - 24):match.start()]
        if _NO_DIFF_CAVEAT.search(prefix):
            continue
        return True
    return False


def _unguarded_match(sentence: str, pattern: re.Pattern[str]) -> bool:
    for match in pattern.finditer(sentence):
        prefix = sentence[max(0, match.start() - 28):match.start()]
        if _CLAIM_CAVEAT.search(prefix):
            continue
        return True
    return False


def _model_claim_support(ok_evidence: list[dict[str, Any]]) -> tuple[bool, bool]:
    """Return (a real numeric model metric, held-out/CV validation exists).

    An in-sample OLS R² is a legitimate descriptive result, but it is not a
    held-out evaluation.  Quality uses the second flag for performance/
    deployment assertions and the first only for quoting a fit statistic.
    """
    train_names = {
        "train_tree", "train_forest", "train_mlp", "train_timeseries",
        "fit_regression", "compare_models",
    }
    metric_keys = {
        "roc_auc", "auc", "accuracy", "f1", "f1_weighted", "r2", "rmse", "mae",
        "baseline_accuracy", "accuracy_minus_baseline",
    }

    def has_metric(obj: Any) -> bool:
        if isinstance(obj, dict):
            for key, value in obj.items():
                if (
                    str(key).lower() in metric_keys
                    and isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(float(value))
                ):
                    return True
                if isinstance(value, (dict, list)) and has_metric(value):
                    return True
        elif isinstance(obj, list):
            return any(has_metric(x) for x in obj)
        return False

    factual = False
    evaluated = False
    for item in ok_evidence:
        if str(item.get("name") or "") not in train_names:
            continue
        try:
            payload = json.loads(str(item.get("content") or ""))
        except (TypeError, ValueError):
            continue
        if has_metric(payload):
            factual = True
            if isinstance(payload, dict):
                n_test = payload.get("n_test")
                has_holdout = (
                    isinstance(n_test, (int, float)) and not isinstance(n_test, bool)
                    and math.isfinite(float(n_test)) and float(n_test) > 0
                )
                if has_holdout or _nonempty_cv(payload):
                    evaluated = True
    return factual, evaluated


def _model_claim_supported(ok_evidence: list[dict[str, Any]]) -> bool:
    """Legacy predicate: any numeric model result (including an OLS fit)."""
    return _model_claim_support(ok_evidence)[0]


def _chart_claim_supported(ok_evidence: list[dict[str, Any]]) -> bool:
    """A chart claim needs a successful chart tool result with an artifact id."""
    for item in ok_evidence:
        if not _CHART_TOOLS.match(str(item.get("name") or "")):
            continue
        refs = item.get("artifact_ids")
        if not isinstance(refs, list) or not refs:
            refs = item.get("artifacts")
        if isinstance(refs, dict):
            refs = list(refs)
        if isinstance(refs, list) and any(isinstance(x, (str, dict)) and x for x in refs):
            return True
    return False


def _aggregate_ranking_state(ok_evidence: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Latest aggregate payload with directional tie status and display groups."""
    state: dict[str, Any] | None = None
    for item in ok_evidence:
        if str(item.get("name") or "") != "aggregate":
            continue
        try:
            payload = json.loads(str(item.get("content") or ""))
        except (TypeError, ValueError):
            continue
        if not isinstance(payload, dict) or not isinstance(payload.get("top"), list):
            continue
        rows = [r for r in payload["top"] if isinstance(r, (list, tuple)) and len(r) >= 2]
        groups = [str(r[0]) for r in rows if r[0] is not None]
        approx = payload.get("approximation")
        if not isinstance(approx, dict):
            approx = None
        state = {
            "groups": groups,
            "top_distinguishable": payload.get("top_distinguishable") if isinstance(approx, dict) else None,
            "bottom_distinguishable": payload.get("bottom_distinguishable") if isinstance(approx, dict) else None,
        }
        # A later aggregate result is the current ranking evidence.
    return state


def _has_coarsened_ranking(ok_evidence: list[dict[str, Any]]) -> bool:
    """Legacy predicate retained for callers/tests; see directional state."""
    state = _aggregate_ranking_state(ok_evidence)
    return bool(state and (
        state.get("top_distinguishable") is False
        or state.get("bottom_distinguishable") is False
    ))


def evaluate_answer(
    answer: str, evidence: list[dict[str, Any]], *, data_scope_only: bool = False,
) -> dict[str, Any]:
    """Build a deterministic quality report and structured repair feedback.

    ``evidence`` contains current-run successful tool results only.  Entries
    are runtime records with safe fields: id, name, content, ok.
    """
    ok_evidence = [e for e in evidence if isinstance(e, dict) and e.get("ok")]
    known: set[float] = set()
    explicit_percent_raw: set[float] = set()
    names: set[str] = set()
    for item in ok_evidence:
        names.add(str(item.get("name") or ""))
        values, percents = _evidence_numbers(str(item.get("content") or ""))
        known.update(values)
        explicit_percent_raw.update(percents)
    claims: list[dict[str, Any]] = []
    issues: list[dict[str, str]] = []
    _statistical_support_global, nonsignificant_support = _statistical_polarity(ok_evidence)
    stat_entries = _statistical_results(ok_evidence)
    model_factual, model_evaluated = _model_claim_support(ok_evidence)
    chart_supported = _chart_claim_supported(ok_evidence)
    ranking_state = _aggregate_ranking_state(ok_evidence)
    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(answer or "") if s and s.strip()]
    for index, sentence in enumerate(sentences):
        # Lightweight metadata/concept answers may legitimately mention
        # non-dataset numbers (for example "two 5% thresholds").  Only check
        # sentences that actually talk about the dataset or a data claim.
        if data_scope_only and not _DATA_CUE.search(sentence):
            continue
        codes: list[str] = []
        nums = _numbers(sentence)
        for token in nums:
            if not _token_matches(token, known, explicit_percent_raw):
                codes.append("unsupported_number")
                break
        causal = bool(_CAUSAL.search(sentence))
        # Polarity is clause-aware and masks negative spans before looking for
        # affirmative significance; guarded positive wording is neither side.
        statistical, negative_statistical = statistical_polarity(sentence)
        if not statistical and not negative_statistical:
            # Non-polarity statistical language (e.g. confidence interval).
            statistical = bool(re.search(
                r"置信区间|回归结果表明|(?i:\b(?:confidence interval|regression shows?)\b)", sentence,
            ))
        if negative_statistical and not statistical:
            statistical_context = False
        else:
            statistical_context = statistical
        rank_claim_starts = {int(c["start"]) for c in ranking_claims(sentence)}
        strong = False
        for match in _STRONG.finditer(sentence):
            # "最高" inside an explicit tie / negation ("无法区分最高组",
            # "不能认为 A 最高") is not an affirmative superlative claim.
            if _RANK_WIN.fullmatch(match.group(0)) and match.start() not in rank_claim_starts:
                continue
            strong = True
            break
        magnitude = bool(_STRONG_MAGNITUDE.search(sentence))
        rank_assertions = ranking_claims(sentence)
        precise_ranking = False
        wrong_ranking = False
        if ranking_state:
            for rank_claim in rank_assertions:
                direction = str(rank_claim["direction"])
                flag = "top_distinguishable" if direction == "high" else "bottom_distinguishable"
                if ranking_state.get(flag) is False:
                    precise_ranking = True
                    continue
                groups = list(ranking_state.get("groups") or [])
                if groups:
                    expected = groups[0] if direction == "high" else groups[-1]
                    subject = ranking_subject(sentence, rank_claim, groups)
                    if subject is not None and subject.upper() != expected.upper():
                        wrong_ranking = True
        if precise_ranking:
            codes.append("unsupported_precise_ranking")
        if wrong_ranking:
            codes.append("unsupported_descriptive_ranking")
        no_difference = _claims_no_difference(sentence)
        model_strong_claim = _unguarded_match(sentence, _MODEL_ASSERT)
        model_metric_claim = _unguarded_match(sentence, _MODEL_METRIC_ASSERT)
        model_claim = model_strong_claim or model_metric_claim
        chart_claim = _unguarded_match(sentence, _CHART_ASSERT)
        if causal:
            if not any("causal" in n for n in names):
                codes.append("unsupported_causal_claim")
        stat_codes, stat_supported_here, _any_polarity = _statistical_binding(sentence, stat_entries)
        codes.extend(stat_codes)
        if no_difference and (negative_statistical or nonsignificant_support or statistical or strong or nums):
            codes.append("unsupported_no_difference_claim")
        if strong:
            # A descriptive "higher/lower" needs a real comparison result.
            # Magnitude wording ("substantially higher", "far ahead") also
            # needs an inferential result whose significance supports it; a
            # compare_groups payload with p=0.2 is not evidence of that claim.
            descriptive_verified = bool(rank_assertions and ranking_state and not precise_ranking and not wrong_ranking)
            if not (names & _COMPARE_SUPPORT) or not (
                nums or descriptive_verified or (model_strong_claim and model_evaluated)
            ):
                codes.append("unsupported_strong_claim")
            elif magnitude and not (
                stat_supported_here or _magnitude_supported(sentence, stat_entries)
            ):
                codes.append("unsupported_strong_claim")
        if _ABSOLUTE.search(sentence):
            codes.append("unsupported_absolute_claim")
        if model_strong_claim and not model_evaluated:
            codes.append("unsupported_model_claim")
        elif model_metric_claim and not model_factual:
            codes.append("unsupported_model_claim")
        if chart_claim and not chart_supported:
            codes.append("unsupported_chart_claim")
        has_claim = (
            bool(nums) or causal or statistical_context or negative_statistical or strong
            or no_difference or bool(_ABSOLUTE.search(sentence)) or model_claim or chart_claim
            or bool(rank_assertions) or precise_ranking or wrong_ranking
        )
        if has_claim:
            claims.append(
                {
                    "sentence_index": index,
                    "text_sha256": _sha(sentence),
                    "numbers_checked": len(nums),
                    "supported": not codes,
                    "codes": sorted(set(codes)),
                    "evidence_ids": _claim_evidence_ids(
                        nums,
                        ok_evidence,
                        causal=causal,
                        statistical=statistical_context or negative_statistical,
                        strong=strong,
                        magnitude=magnitude,
                    ),
                }
            )
        for code in sorted(set(codes)):
            issues.append({"sentence_index": int(index), "code": code})
    return {
        "checked": True,
        "status": "passed" if not issues else "needs_repair",
        "claims": claims,
        "issues": issues,
        "issue_codes": sorted({i["code"] for i in issues}),
        "evidence_count": len(ok_evidence),
        "evidence_ids": [str(e.get("id")) for e in ok_evidence],
        "scope": "data_claims_only" if data_scope_only else "all_sentences",
    }


def feedback_text(report: dict[str, Any], locale: str = "zh") -> str:
    codes = ", ".join(report.get("issue_codes") or [])
    locations = ", ".join(f"#{i['sentence_index'] + 1}:{i['code']}" for i in (report.get("issues") or [])[:8])
    if locale == "en":
        return (
            "QUALITY_GATE_FAILED. Structured feedback: "
            f"{locations or codes}. Revise the answer using only the actual tool evidence already "
            "returned. Remove or soften unsupported numeric/causal/statistical claims; do not invent data."
        )
    return (
        "本地质量门未通过。结构化反馈："
        f"{locations or codes}。只能引用本轮真实工具结果中的数字和结论；删除或弱化没有证据的数字、因果或统计显著性断言，不得编造数据，也不要调用工具。"
    )


def safe_stop_text(locale: str = "zh") -> str:
    if locale == "en":
        return (
            "I cannot give a reliable conclusion yet: the draft still contains claims that the "
            "actual tool results do not support. The unsupported draft was not shown. Please narrow "
            "the question or add a verifiable analysis step."
        )
    return "当前无法给出可靠结论：草稿仍包含本轮工具结果不能支持的断言，已安全停止展示。请缩小问题范围或补充可验证的分析步骤。"


__all__ = ["evaluate_answer", "feedback_text", "safe_stop_text"]
