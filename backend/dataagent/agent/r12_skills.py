from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..tools.registry import CORE_TOOLS, TOOLS, TOOL_GROUP_CATEGORIES, _model_allowed


@dataclass(frozen=True)
class Skill:
    name: str
    version: str
    title: str
    instructions: str
    allowed_tools: tuple[str, ...] | None = None
    allowed_groups: tuple[str, ...] | None = None
    risk: str = "read_only_instructions"

    def public(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "title": self.title,
            "instructions": self.instructions,
            "allowed_tools": sorted(self.allowed_tools) if self.allowed_tools is not None else None,
            "allowed_groups": sorted(self.allowed_groups) if self.allowed_groups is not None else None,
            "risk": self.risk,
            "grants_tools": False,
            "grants_privacy": False,
        }


BUILTIN_SKILLS: tuple[Skill, ...] = (
    Skill(
        name="exploratory-analysis",
        version="1.0",
        title="探索性分析",
        instructions="先检查数据结构、质量与分布，再围绕用户口径做受控聚合；区分事实、推断与局限，不声称因果。",
        allowed_tools=(
            "describe_dataset", "describe_column", "quality_report", "aggregate",
            "correlation_matrix", "compare_groups", "outlier_scan", "plot_box",
            "plot_histogram", "offer_choices",
        ),
    ),
    Skill(
        name="data-quality-audit",
        version="1.0",
        title="数据质量审计",
        instructions="使用质量报告核查缺失、重复与异常，报告覆盖率、分母和样本限制；不要回显原始明细。",
        allowed_tools=("describe_dataset", "describe_column", "quality_report", "aggregate", "offer_choices"),
    ),
    Skill(
        name="trend-analysis",
        version="1.0",
        title="趋势与时间分析",
        instructions="先确认时间粒度与范围，再检查趋势、缺失时段和异常点；统计显著性只在真实检验结果支持时表述。",
        allowed_tools=(
            "describe_dataset", "describe_column", "quality_report", "aggregate",
            "time_drift", "correlation_matrix", "train_timeseries", "plot_line", "offer_choices",
        ),
    ),
    Skill(
        name="evidence-reporting",
        version="1.0",
        title="证据化结论写作",
        instructions="每个数字对应工具证据，说明样本、口径与局限；无证据的因果或强断言必须省略。",
        allowed_tools=(
            "describe_dataset", "describe_column", "quality_report", "aggregate",
            "correlation_matrix", "compare_groups", "test_relationship", "fit_regression",
            "offer_choices",
        ),
    ),
)


class SkillRegistry:
    """Static code-level skill catalog.  It is never populated from model output."""

    def __init__(self) -> None:
        self._items: dict[str, Skill] = {s.name: s for s in BUILTIN_SKILLS}

    def register(self, skill: Skill, *, replace: bool = False) -> None:
        # Explicit host/test registration only; no HTTP or model call path.
        if not isinstance(skill, Skill):
            raise TypeError("skill must be a Skill")
        if skill.name in self._items and not replace:
            raise ValueError(f"skill already registered: {skill.name}")
        self._items[skill.name] = skill

    def get(self, name: str) -> Skill | None:
        return self._items.get(name)

    def catalog(self) -> list[dict[str, Any]]:
        return [s.public() for s in self._items.values()]

    def names(self) -> list[str]:
        return sorted(self._items)


def base_tools_for(level: str, enabled_groups: set[str] | list[str] | tuple[str, ...]) -> list[dict[str, Any]]:
    """Current authoritative tool bindings before any skill narrowing."""
    from ..tools.registry import openai_tools

    return openai_tools(level, enabled_groups)


def apply_skill_contracts(
    tools: list[dict[str, Any]],
    loaded: list[Skill],
    level: str,
) -> list[dict[str, Any]]:
    """Return base_tools ∩ every loaded skill's static contract.

    Skills can only remove tools.  A wildcard/unknown permission in a skill
    never expands the authoritative base set, and ``sql_query`` stays blocked.
    """
    base_names = {str(t.get("function", {}).get("name") or "") for t in tools}
    base_names.discard("")
    allowed = set(base_names)
    for skill in loaded:
        constraint = set(base_names)
        if skill.allowed_tools is not None:
            constraint &= {
                n for n in skill.allowed_tools
                if n in TOOLS and n not in {"sql_query", "request_data_access"} and _model_allowed(n, level)
            }
        if skill.allowed_groups is not None:
            groups = {g for g in skill.allowed_groups if g in TOOL_GROUP_CATEGORIES}
            group_names = {
                n for n in base_names
                if n in CORE_TOOLS or TOOLS.get(n) is not None and TOOLS[n].category in groups
            }
            constraint &= group_names
        allowed &= constraint
    return [t for t in tools if t.get("function", {}).get("name") in allowed]


__all__ = [
    "BUILTIN_SKILLS", "Skill", "SkillRegistry", "apply_skill_contracts", "base_tools_for",
]
