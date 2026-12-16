from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FIRST = ["张", "王", "李", "赵", "陈", "刘", "杨", "黄", "周", "吴"]
LAST = ["伟", "芳", "娜", "敏", "静", "磊", "洋", "勇", "艳", "杰"]
REGIONS = ["华东", "华南", "华北", "西南", "东北"]
CATEGORIES = ["家电", "美妆", "服饰", "食品"]
GENDERS = ["女", "男"]


def make_demo_csv(path: Path, rows: int = 1800, seed: int = 7) -> Path:
    """Synthetic sales data with a deliberate region × gender interaction and PII columns."""
    rng = np.random.default_rng(seed)

    region = rng.choice(REGIONS, size=rows, p=[0.34, 0.24, 0.2, 0.13, 0.09])
    category = rng.choice(CATEGORIES, size=rows, p=[0.28, 0.26, 0.28, 0.18])
    gender = rng.choice(GENDERS, size=rows, p=[0.54, 0.46])
    day = rng.integers(0, 730, size=rows)
    dates = pd.Timestamp("2023-01-01") + pd.to_timedelta(day, unit="D")

    region_effect = {"华东": 120.0, "华南": 80.0, "华北": 20.0, "西南": -30.0, "东北": -60.0}
    category_effect = {"家电": 210.0, "美妆": 95.0, "服饰": 40.0, "食品": -25.0}

    base = np.array([region_effect[r] for r in region])
    base += np.array([category_effect[c] for c in category])
    # deliberate interaction: female customers in 华东 spend noticeably more
    base += np.where((gender == "女") & (region == "华东"), 130.0, 0.0)
    base += np.where(gender == "女", 35.0, 0.0)

    season = 55 * np.sin(2 * np.pi * day / 365.0) + 18 * np.sin(2 * np.pi * day / 7.0)
    ad_spend = np.clip(60 + 0.18 * (base + season) + rng.normal(0, 18, rows), 10, None)
    sales = np.clip(320 + base + season + 0.85 * ad_spend + rng.normal(0, 55, rows), 20, None)

    satisfaction = np.clip(
        3.2 + 0.0009 * sales + 0.15 * np.where(gender == "女", 1, 0) + rng.normal(0, 0.6, rows), 1, 5
    ).round(1)
    reorder = (rng.random(rows) < 0.18 + 0.09 * (satisfaction - 3)).astype(int)
    unit_price = np.clip(sales / rng.integers(1, 4, rows), 30, None).round(2)

    # a little realistic missingness so the quality workflow has something to do
    ad_spend = ad_spend.astype(float)
    satisfaction = satisfaction.astype(float)
    ad_spend[rng.choice(rows, size=max(1, rows // 40), replace=False)] = np.nan
    satisfaction[rng.choice(rows, size=max(1, rows // 50), replace=False)] = np.nan

    names = [FIRST[int(i)] + LAST[int(j)] for i, j in zip(rng.integers(0, 10, rows), rng.integers(0, 10, rows), strict=False)]
    phones = [f"13{rng.integers(100000000, 999999999)}" for _ in range(rows)]

    df = pd.DataFrame(
        {
            "订单日期": dates.strftime("%Y-%m-%d"),
            "地区": region,
            "品类": category,
            "性别": gender,
            "客户姓名": names,
            "手机号": phones,
            "广告投入": ad_spend.round(1),
            "销售额": sales.round(2),
            "客单价": unit_price,
            "满意度": satisfaction,
            "是否复购": reorder,
        }
    ).sort_values("订单日期")

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path
