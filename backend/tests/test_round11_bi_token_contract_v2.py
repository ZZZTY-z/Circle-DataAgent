"""T13 token-accounting re-review: intent boundary and provider contract.

All assertions are offline.  No real provider/network call is made and every
token figure checked here is either explicitly provider-reported by an
injected fake or labelled as a local estimate.
"""
from __future__ import annotations

import pytest

from dataagent.bi.spec import has_bi_intent


POSITIVE_MESSAGES = [
    "创建看板",
    "生成经营报表",
    "做经营dashboard",
    "创建一个BI看板",
    "画趋势图并做看板",
    "帮我生成销售报表",
    "经营分析看板",
    "新建一个本月经营分析看板",
    "给我做一张区域贡献看板",
    "生成华东渠道A经营分析报告",
    "我要看月度销售仪表盘",
    "创建可交互商业智能报表",
    "帮我做一个利润报表",
    "把销售数据做成看板",
    "生成财务管理报表",
    "编辑这个经营看板",
    "刷新季度业绩报告",
    "生成一个经营分析报告",
    "帮我做业绩看板",
    "创建一个KPI报表",
    "做客户运营看板",
    "生成BI分析报告",
    "create dashboard",
    "build an executive dashboard",
    "generate sales report",
    "create a sales report for June",
    "make business report",
    "create operating report",
    "build management report",
    "create kpi report",
    "generate monthly sales report",
    "build bi dashboard",
    "design financial report",
    "produce performance report",
    "update executive dashboard",
    "open BI dashboard",
    "refresh dashboard template",
    "export a dashboard",
]


NEGATIVE_MESSAGES = [
    "quality_report",
    "vif_report",
    "data_quality_report",
    "数据质量报告",
    "VIF报告",
    "解释数据质量报告",
    "画图",
    "导出notebook",
    "训练模型",
    "相关性",
    "汇总",
    "export notebook",
    "correlation",
    "解释这份report",
    "show quality_report summary",
    "data_quality_report",
    "vif_report 2026",
    "帮我解释VIF报告",
    "生成数据质量看板",
    "模型诊断报告",
    "残差分析报告",
    "解释统计质量报告",
    "report",
    "report quality",
    "模型评估报告",
    "相关性分析报告",
    "方差膨胀因子报告",
    "generate vif_report",
    "plot quality_report",
    "data quality dashboard",
    "generate a report",
    "draw sales chart",
    "请画一个相关性矩阵",
    "帮我做个数据质量报表",
    "explain data_quality_report",
    "summary report",
    "经营分析",
    "查看各区域销售情况",
]


def test_intent_gate_has_at_least_twenty_positive_and_negative_examples():
    assert len(POSITIVE_MESSAGES) >= 20
    assert len(NEGATIVE_MESSAGES) >= 20
    missed = [message for message in POSITIVE_MESSAGES if not has_bi_intent(message)]
    assert missed == []
    false_positives = [message for message in NEGATIVE_MESSAGES if has_bi_intent(message)]
    assert false_positives == []
    assert has_bi_intent("") is False
    assert has_bi_intent("   ") is False


@pytest.mark.parametrize("message", NEGATIVE_MESSAGES[:12])
def test_negative_intent_examples_remain_ordinary_analysis(message):
    assert has_bi_intent(message) is False


def test_provider_contract_proxy_is_labelled_and_per_attempt():
    from dataagent.bi.usage import estimate_component_proxies

    first = [("base_system", "系统规则" * 10), ("digest", '{"columns":["订单号"]}'), ("user_message", "创建看板")]
    second = first + [("repair", "只输出JSON")]
    result = estimate_component_proxies([first, second])
    assert result["estimated"] is True and result["is_provider_usage"] is False
    assert len(result["attempts"]) == 2
    assert [item["name"] for item in result["attempts"][0]["components"]] == [
        "base_system",
        "digest",
        "user_message",
    ]
    assert [item["name"] for item in result["attempts"][1]["components"]][-1] == "repair"
    chars = result["totals_by_component"]["chars"]
    assert chars["base_system"] == len("系统规则" * 10) * 2
    assert chars["repair"] == len("只输出JSON")
    for attempt in result["attempts"]:
        assert all(item["estimated"] is True for item in attempt["components"])
        assert attempt["char_total"] == sum(item["chars"] for item in attempt["components"])
        if attempt["tiktoken_cl100k_total"] is not None:
            assert attempt["tiktoken_cl100k_total"] > 0
