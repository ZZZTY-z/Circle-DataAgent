import asyncio
import json
import pathlib
import tempfile

from dataagent.artifacts import ArtifactStore
from dataagent.demo import make_demo_csv
from dataagent.privacy import PrivacyBroker, build_alias_map
from dataagent.store import DatasetStore
from dataagent.tools.registry import ToolContext, execute

ROOT = pathlib.Path(tempfile.gettempdir()) / "da_preview"
ROOT.mkdir(parents=True, exist_ok=True)
PLOTLY = (
    pathlib.Path(__file__).resolve().parents[2]
    / "desktop"
    / "node_modules"
    / "plotly.js-dist-min"
    / "plotly.min.js"
)

store = DatasetStore(ROOT / "datasets")
csv_path = make_demo_csv(ROOT / "demo.csv", rows=1200, seed=7)
meta = store.ingest(csv_path, "示例销售数据")
profile = store.get_profile(meta.id, refresh=True)
artifacts = ArtifactStore(ROOT / "artifacts")
broker = PrivacyBroker("aggregate", alias_map=build_alias_map(profile, "aggregate"))
ctx = ToolContext(
    dataset_id=meta.id,
    store=store,
    artifacts=artifacts,
    broker=broker,
    locale="zh",
)

specs = [
    ("plot_histogram", {"column": "销售额"}, "销售额分布"),
    ("plot_mean_ci", {"value_column": "销售额", "group_column": "地区"}, "地区均值与置信区间"),
    ("plot_grouped_means", {"value_column": "销售额", "x_column": "地区", "group_column": "性别"}, "地区 × 性别"),
    ("correlation_matrix", {}, "相关性矩阵"),
    ("plot_residual", {"target": "销售额"}, "回归残差诊断"),
    ("plot_violin", {"value_column": "销售额", "group_column": "品类"}, "品类分布"),
]

cards = []
for tool, args, label in specs:
    result = asyncio.run(execute(tool, args, ctx))
    assert result.ok, f"{tool}: {result.error}"
    for artifact_id in result.artifacts:
        artifact = artifacts.get(artifact_id)
        if artifact is None or artifact.plotly is None:
            continue
        cards.append(
            {
                "title": artifact.title.get("zh") or label,
                "caption": artifact.caption.get("zh") or "",
                "plotly": artifact.plotly,
            }
        )

blocks = []
scripts = []
for index, card in enumerate(cards):
    blocks.append(
        f"""<div class="card">
  <h3>{card['title']}</h3>
  <p>{card['caption']}</p>
  <div id="chart{index}" class="chart"></div>
</div>"""
    )
    scripts.append(
        f"""Plotly.newPlot('chart{index}', {json.dumps(card['plotly']['data'], ensure_ascii=False)},
  Object.assign({{}}, {json.dumps(card['plotly']['layout'], ensure_ascii=False)}, {{height: 330, autosize: true, width: null}}),
  {{displayModeBar: false, responsive: true}});"""
    )

html = f"""<!doctype html>
<html><head><meta charset="utf-8"/>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: #f6f5f2; font-family: 'Segoe UI Variable Text','Segoe UI','Microsoft YaHei UI',sans-serif; color: #24262d; }}
  .page {{ max-width: 1280px; margin: 0 auto; padding: 36px 32px 48px; }}
  .page h1 {{ font-size: 18px; font-weight: 600; letter-spacing: -0.01em; margin: 0 0 4px; }}
  .page > p {{ font-size: 12px; color: #8b909d; margin: 0 0 26px; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 22px; }}
  .card {{ background: #fff; border: 1px solid #ede9e1; border-radius: 24px; padding: 20px 20px 10px;
           box-shadow: 0 1px 2px rgba(24,28,40,.03), 0 18px 40px -28px rgba(24,28,40,.18); }}
  .card h3 {{ font-size: 13.5px; font-weight: 500; letter-spacing: -0.005em; margin: 0 0 5px; }}
  .card p {{ font-size: 11.5px; line-height: 1.65; color: #8b909d; margin: 0 0 6px; min-height: 19px; }}
  .chart {{ background: linear-gradient(#fff,#fcfaf5); border-radius: 14px; overflow: hidden; }}
</style></head>
<body><div class="page">
<h1>DataAgent · 图表主题预览</h1>
<p>柔和低饱和配色 · 去标题化 · 点状网格 · Segoe UI Variable</p>
<div class="grid">{''.join(blocks)}</div>
</div>
<script src="{PLOTLY.as_uri()}"></script>
<script>{''.join(scripts)}</script>
</body></html>"""

out = ROOT / "preview.html"
out.write_text(html, encoding="utf-8")
print(out)
