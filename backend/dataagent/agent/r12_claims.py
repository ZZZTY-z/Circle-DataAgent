"""Shared, deterministic claim grammar for R12 contract and quality gates.

This module only reads prose (never data, tools or provider output).  Keeping
the polarity/ranking rules in one place prevents the aggregate contract and
the final quality gate from disagreeing about negation, ties or hedges.
"""
from __future__ import annotations

import re


_GUARD = re.compile(
    r"(?:不能|不可|不得|不应|不宜|不建议|不推荐|不适合|无法|尚未|暂不|没有|缺少|尚无|"
    r"并非|不是|不一定|需(?:要)?(?:先|进一步)?|须先|应先|只有|若未|如果未|不具备|"
    r"未(?:能|曾|经)?|不可据此|不能据此|不要|切勿)"
    r"[^。！？!?；;，,\n]{0,16}$"
)

_STAT_NEG = re.compile(
    r"(?:并)?不(?:具有?|存在|达到?|是|可称|能算)?(?:统计(?:学)?(?:上)?)?"
    r"(?:显著(?:性|差异|不同)?|具统计学意义|具统计意义)|"
    r"(?:无|没有|并无|未见|未发现|未观察到|未检测到|未达到?|未获)"
    r"(?:任何)?(?:统计(?:学)?(?:上)?)?(?:显著(?:性|差异|不同)?|统计学意义|统计意义)|"
    r"(?:不具|不具有?|无|没有|并无|不存在)(?:统计(?:学)?)(?:上)?(?:显著|意义|显著性)|"
    r"统计学(?:上)?不显著|统计学(?:上)?无显著(?:性|差异)?|"
    r"差异(?:不显著|无统计学意义|没有统计学意义|无统计意义|没有统计意义)|"
    r"显著(?:性)?(?:不成立|未成立|未达|未达到)|"
    r"(?i:\b(?:not|no)\s+(?:statistically\s+)?significant\b|\bnon[- ]?significant\b|"
    r"\bfail(?:s|ed)?\s+to\s+reach\s+(?:statistical\s+)?significance\b|"
    r"\bdifference\s+was\s+not\s+significant\b|\bwithout\s+statistical\s+significance\b)"
)
_STAT_POS = re.compile(
    r"显著(?:性)?(?!检验|水平)|"
    r"统计(?:学)?(?:上)?(?:显著(?:性|差异|不同)?|意义)|"
    r"(?:具|具有|存在|达到?|达|呈|显示出?|表现出?|有)\s*统计(?:学)?(?:上)?(?:意义|显著(?:性)?)|"
    r"显著(?:差异|不同|高于|低于|相关|正相关|负相关|提升|增加|减少|改善|效果|影响|关联)|"
    r"差异[^。！？!?；;，,\n]{0,8}显著|"
    r"(?i:\bstatistically\s+significant\b|\bsignificant(?:ly)?\s+"
    r"(?:different|difference|higher|lower|associated|correlated|increase[ds]?|decrease[ds]?|effect)\b|"
    r"\bsignificant\s+at\b)"
)

_RANK_HIGH = re.compile(
    r"最高|最大|最多|第一|最好|居首|排第一|领先|top|highest|largest|most|best", re.I,
)
_RANK_LOW = re.compile(
    r"最低|最小|最少|最差|垫底|末位|lowest|smallest|least|worst", re.I,
)
_TIE = re.compile(
    r"并列|同值|相同|相等|持平|不分伯仲|齐平|一致|"
    r"无法区分|难以区分|不能区分|不可区分|无法分出|难以分出|分不出|"
    r"无法确定|不能确定|难以确定|无法判断|不能判断|难以判断|"
    r"无法认定|不能认定|不确定|待确认|"
    r"(?i:\b(?:tied?|tie|equal|same\s+value|indistinguishable|"
    r"(?:cannot|can't|unable\s+to|hard\s+to)\s+(?:distinguish|determine|tell|rank)|"
    r"uncertain)\b)"
)


def _guarded(text: str, start: int) -> bool:
    return bool(_GUARD.search(text[max(0, start - 36):start]))


def statistical_polarity(text: str) -> tuple[bool, bool]:
    """Return (affirmative significant claim, non-significant claim).

    Negative spans are removed before looking for affirmative words; a
    positively worded claim inside an explicit caveat ("不能认为…显著") is
    neither an affirmative nor a negative verdict.
    """
    negative = bool(_STAT_NEG.search(text))
    masked = _STAT_NEG.sub(lambda m: " " * len(m.group(0)), text)
    positive = any(not _guarded(masked, m.start()) for m in _STAT_POS.finditer(masked))
    return positive, negative


def ranking_claims(text: str) -> list[dict[str, object]]:
    """Unguarded extreme/ranking assertions without an explicit tie/uncertainty.

    Approximation hedges (约/近似/仅参考) deliberately do *not* exempt a claim:
    a coarsened tie cannot become a unique winner by adding a hedge.  A tie
    phrase within the local clause/window does exempt it.  Negated assertions
    ("不能认为X最高") are omitted as claims altogether.
    """
    out: list[dict[str, object]] = []
    for direction, pattern in (("high", _RANK_HIGH), ("low", _RANK_LOW)):
        for match in pattern.finditer(text):
            if _guarded(text, match.start()):
                continue
            nearby = text[max(0, match.start() - 18):min(len(text), match.end() + 18)]
            if _TIE.search(nearby):
                continue
            out.append({
                "direction": direction,
                "term": match.group(0),
                "start": match.start(),
                "end": match.end(),
            })
    return out


def tie_mentioned(text: str) -> bool:
    return bool(_TIE.search(text))


def ranking_subject(text: str, claim: dict[str, object], groups: list[str]) -> str | None:
    """Resolve the nearest named group before, else just after, an extreme word.

    This is deliberately conservative name binding, not a semantic parser:
    callers only use a non-``None`` result to compare with the tool's extreme.
    """
    names = sorted({str(g) for g in groups if str(g)}, key=len, reverse=True)
    if not names:
        return None
    token_re = re.compile(
        r"(?<![A-Za-z0-9_])(?:" + "|".join(re.escape(n) for n in names) + r")(?![A-Za-z0-9_])",
        re.I,
    )
    start = int(claim["start"])
    end = int(claim["end"])
    lookup = {n.upper(): n for n in names}
    after = token_re.search(text[end:min(len(text), end + 24)])
    if after:
        # Prefer the postposed subject in "最高的是 b" / "最高组为 b",
        # even if an earlier group name is still inside the look-behind.
        bridge = text[end:end + after.start()]
        if re.fullmatch(r"[\s，,：:]*(?:组\s*)?(?:的\s*)?(?:是|为)?[\s，,：:]*", bridge):
            raw = after.group(0)
            return lookup.get(raw.upper(), raw)
    before_text = text[max(0, start - 36):start]
    # A group mentioned in a completed prior sentence is not the subject
    # of a subject-less extreme in the following sentence.
    before_text = re.split(r"[。！？!?；;\n]", before_text)[-1]
    before = list(token_re.finditer(before_text))
    if before:
        raw = before[-1].group(0)
        return lookup.get(raw.upper(), raw)
    if after:
        raw = after.group(0)
        return lookup.get(raw.upper(), raw)
    return None


__all__ = ["statistical_polarity", "ranking_claims", "tie_mentioned", "ranking_subject"]
