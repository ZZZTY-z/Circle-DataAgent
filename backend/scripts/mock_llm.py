"""A tiny OpenAI-compatible mock used to exercise the full agent loop without a key.

Run: uv run python scripts/mock_llm.py
Then start the sidecar with:
  DATAAGENT_LLM_BASE_URL=http://127.0.0.1:8899/v1
  DATAAGENT_LLM_API_KEY=mock
"""

from __future__ import annotations

import json
import time

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

app = FastAPI()


def _chunk(delta: dict, finish: str | None = None) -> str:
    payload = {
        "id": "chatcmpl-mock",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": "mock",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _pick(user_text: str) -> tuple[str, dict]:
    if "清洗" in user_text or "干净" in user_text:
        return "clean_data", {}
    if any(word in user_text for word in ("删除", "删掉", "移除")) and "广告投入" in user_text:
        return "drop_columns", {"columns": ["广告投入"]}
    if "树" in user_text:
        return "train_tree", {"target": "销售额"}
    if "回归" in user_text or "决策树" in user_text or "预测" in user_text:
        return "fit_regression", {"target": "销售额"}
    if "地区" in user_text and "性别" in user_text:
        return "plot_grouped_means", {
            "value_column": "销售额",
            "x_column": "地区",
            "group_column": "性别",
        }
    if "时间" in user_text or "趋势" in user_text:
        return "plot_decomposition", {"time_column": "订单日期", "value_column": "销售额"}
    if "相关" in user_text:
        return "correlation_matrix", {}
    if "sql" in user_text.lower() or "查询" in user_text:
        return "sql_query", {
            "sql": "SELECT 地区, AVG(销售额) AS avg_sales FROM data GROUP BY 地区 ORDER BY avg_sales DESC"
        }
    return "plot_histogram", {"column": "销售额"}


@app.post("/v1/chat/completions")
async def completions(request: Request):
    body = await request.json()
    messages = body.get("messages", [])
    used_tool = any(message.get("role") == "tool" for message in messages)
    user_text = ""
    for message in reversed(messages):
        if message.get("role") == "user":
            user_text = str(message.get("content") or "")
            break

    async def gen():
        if not used_tool:
            name, args = _pick(user_text)
            yield _chunk({"role": "assistant", "content": "我先调用本地工具算一下。"})
            yield _chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_mock_1",
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(args, ensure_ascii=False),
                            },
                        }
                    ]
                }
            )
            yield _chunk({}, "tool_calls")
        else:
            text = (
                "已完成本地计算。结论：销售额分布明显右偏，均值约 505，中位数更低，"
                "Q-Q 图两端偏离参考线，说明不是正态分布。建议下一步按地区做组间比较，"
                "并检查「地区 × 性别」的交互作用。"
            )
            for char in text:
                yield _chunk({"content": char})
            yield _chunk({}, "stop")
        yield (
            "data: "
            + json.dumps(
                {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": "mock",
                    "choices": [],
                    "usage": {"prompt_tokens": 321, "completion_tokens": 45, "total_tokens": 366},
                }
            )
            + "\n\n"
        )
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8899, log_level="warning")
