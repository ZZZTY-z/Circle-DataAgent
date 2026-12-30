"""Dashboard Report Skill — loaded on demand, never resident in ordinary analysis.

Ordinary chat / tool prompts are untouched by R11: this module is imported and
its instructions are materialised only when the BI planner has already matched
a dashboard/report intent. The skill can only produce a declarative,
versioned spec; it cannot emit executable code/SQL/scripts/HTML, and its output
is always validated before use and again on save/load.
"""
from __future__ import annotations

from typing import Any

SKILL_ID = "dashboard-report"
SKILL_VERSION = "dashboard-report/1.0"

# Declarative-only output contract. No code, SQL, scripts, HTML or formulas as
# executable expressions are accepted; metric ids reference the registry.
OUTPUT_CONTRACT: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "allowed_assignment_keys": ["metrics", "charts", "layout", "name", "filters", "currency_assumption", "report_title"],
    "forbidden": ["code", "sql", "script", "html", "javascript", "formula", "expression", "function", "path", "url", "template"],
}

_INSTRUCTIONS = """你是 Dashboard Report Skill，只在用户明确要求创建/修改 BI 看板或经营报表时启用。
你的唯一输出是符合 bi-spec/1 的声明式 JSON 补丁，字段只能来自允许的赋值键：
metrics（指标注册表 ID 列表）、charts（趋势/贡献/重点变化声明）、layout（卡片与图表的排列）、
name、filters（month/regions/channels）、currency_assumption、report_title。
硬约束：
1. 禁止输出任何可执行内容：代码、SQL、脚本、HTML、JavaScript、公式表达式、路径、URL 或模板。
2. 只能使用用户消息中给出的列名/指标 ID；禁止编造字段、指标或数据值，禁止推测成本/目标/转化分母类指标。
3. 不读取也不请求任何具体数据值；你看不到原始记录或聚合值，只看到列名、类型、覆盖月份、枚举维度与指标注册表。
4. 不得生成无依据综合评分；不得推断因果；不得把报告叙述当作真实模型生成。
5. 只返回一个 JSON 对象，不要 Markdown 代码围栏或解释。
"""

# The provider request is an internal, provider-neutral chat shape.  It is
# never a real external API call: the only adapter is an injected local
# callable supplied by tests / an embedding application.  Output is limited to
# a small declarative patch; no tool is bound and no executable output is
# accepted.
PROVIDER_MAX_TOKENS = 1536
PROVIDER_BASE_SYSTEM = (
    "你是 DataAgent 的声明式规划边界。只输出一个 JSON 对象；"
    "禁止生成或执行代码、SQL、脚本、HTML、公式表达式或路径。"
    "下方 Digest 只有列名、类型、角色、覆盖月份与枚举；你看不到任何记录值或聚合值。"
)


def load_skill() -> dict[str, Any]:
    """Materialise the skill on demand; callers record that it was loaded."""
    return {
        "id": SKILL_ID,
        "version": SKILL_VERSION,
        "system_prompt": _INSTRUCTIONS,
        "output_contract": OUTPUT_CONTRACT,
        "declarative_only": True,
        "executes_generated_code": False,
        "ordinary_chat_token_increase": 0,
    }


def skill_catalog() -> list[dict[str, Any]]:
    return [{"id": SKILL_ID, "version": SKILL_VERSION, "load": "on_demand", "intents": ["dashboard", "report", "bi"]}]
