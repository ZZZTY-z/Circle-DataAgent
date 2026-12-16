from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _source(text: str) -> list[str]:
    lines = text.splitlines(keepends=True)
    return lines or [""]


def _markdown(text: str) -> dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": _source(text)}


def _code(text: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _source(text),
    }


def build_notebook(
    *,
    dataset_id: str,
    dataset_name: str,
    storage_dir: Path,
    backend_dir: Path,
    traces: list[dict[str, Any]],
) -> dict[str, Any]:
    setup = f"""import asyncio
import sys

sys.path.insert(0, {str(backend_dir)!r})

from dataagent.store import DatasetStore
from dataagent.artifacts import ArtifactStore
from dataagent.privacy import PrivacyBroker, build_alias_map
from dataagent.tools.registry import ToolContext, execute

STORE = DatasetStore({str(storage_dir / "datasets")!r})
ARTIFACTS = ArtifactStore({str(storage_dir / "artifacts")!r})
DATASET_ID = {dataset_id!r}
PROFILE = STORE.get_profile(DATASET_ID)
CTX = ToolContext(
    dataset_id=DATASET_ID,
    store=STORE,
    artifacts=ARTIFACTS,
    broker=PrivacyBroker("aggregate", alias_map=build_alias_map(PROFILE, "aggregate")),
    locale="zh",
)
print(f"{{PROFILE.rows}} rows x {{PROFILE.cols}} cols")
"""

    cells: list[dict[str, Any]] = [
        _markdown(
            f"# {dataset_name} · 分析复现\n\n"
            "该 Notebook 由 DataAgent 自动生成，按顺序重放本次会话中执行过的本地工具调用。\n\n"
            "> 数据始终留在本机。运行前请确认已安装后端依赖（`cd backend && uv sync`），"
            "并保证 `storage/datasets` 中的数据集文件仍然存在。\n"
        ),
        _markdown("## 1. 环境与数据加载"),
        _code(setup),
        _markdown("## 2. 分析步骤"),
    ]

    if not traces:
        cells.append(
            _markdown(
                "_本次会话还没有工具调用记录。先去对话里执行一次分析，再重新导出。_"
            )
        )

    for index, entry in enumerate(traces, start=1):
        tool = entry.get("tool", "unknown")
        args = entry.get("args") or {}
        summary = entry.get("summary") or ""
        cells.append(
            _markdown(
                f"### {index}. `{tool}`\n\n"
                + (f"结果：{summary}\n" if summary else "")
            )
        )
        call = (
            f"result = asyncio.run(execute({tool!r}, {json.dumps(args, ensure_ascii=False)!r}, CTX))\n"
            "print(result.summary)\n"
            "if result.artifacts:\n"
            "    print('artifacts:', result.artifacts)\n"
            "if not result.ok:\n"
            "    print('error:', result.error)\n"
        )
        cells.append(_code(call))

    cells.append(
        _markdown(
            "## 3. 说明\n\n"
            "- 每个代码单元直接调用 DataAgent 的本地工具实现，等价于界面上看到的那一步。\n"
            "- 图表以 Plotly JSON 保存在 `storage/artifacts/`，可在 Notebook 中读取并重新渲染。\n"
            "- 如果修改了数据或工具版本，重放结果可能与原会话不同。\n"
        )
    )

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
