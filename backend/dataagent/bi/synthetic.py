"""Deterministic SYNTHETIC order-line data for BI demos and tests.

Only fabricated identifiers and amounts appear here.  No real sample values are
read or embedded.  The product engine never imports this module; it is a local
data generator for demos and fixtures, so data-specific constants cannot leak
into metric logic.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

COLUMNS = ["订单号", "订单日期", "客户ID", "区域", "渠道", "商品", "数量", "金额", "退款额", "订单状态"]
RENAMED_COLUMNS = ["订单编号", "交易日期", "会员ID", "大区", "销售渠道", "产品名称", "件数", "订单金额", "退款金额", "状态"]
RENAME_MAP = dict(zip(COLUMNS, RENAMED_COLUMNS))


def _month_key(start_year: int, start_month: int, offset: int) -> tuple[int, int]:
    index = start_year * 12 + (start_month - 1) + offset
    return index // 12, index % 12 + 1


def generate_synthetic_orders(start_year: int = 2023, start_month: int = 7, months: int = 36) -> list[dict[str, Any]]:
    """Return 36 consecutive natural months of fabricated order lines.

    Covers: two regions x two channels (plus a third region), multiple lines
    sharing one order id, a repeat customer, full and partial refunds, a
    cancelled row, an empty amount and an empty refund (in different months).
    """
    rows: list[dict[str, Any]] = []
    for i in range(months):
        year, month = _month_key(start_year, start_month, i)
        ym = f"{year:04d}{month:02d}"
        date = f"{year:04d}-{month:02d}-10"

        def row(suffix: str, customer: str, region: str, channel: str, product: str, qty: int, amount: Any, refund: Any, status: str, order: str | None = None) -> dict[str, Any]:
            return {
                "订单号": order if order is not None else f"SY-{ym}-{suffix}", "订单日期": date, "客户ID": customer,
                "区域": region, "渠道": channel, "商品": product, "数量": qty,
                "金额": amount, "退款额": refund, "订单状态": status,
            }

        latest = i == months - 1
        rows.extend([
            row("01", "C-001", "华东", "渠道A", "主产品", 1, 60.0, 0.0, "已完成"),
            # two lines of the same order: amounts add per line, order is de-duplicated
            row("02", "C-001", "华东", "渠道A", "基础模块", 1, 40.0, 0.0, "已完成", order=f"SY-{ym}-02"),
            row("02", "C-001", "华东", "渠道A", "增值服务", 1, 35.0, 5.0, "部分退款", order=f"SY-{ym}-02"),
            row("03", "C-002", "华北", "渠道A", "主产品", 1, 50.0, 0.0, "已完成"),
            row("04", "C-003", "华南", "渠道B", "主产品", 1, 80.0, 0.0, "已完成"),
            # Zero-denominator coverage slice (latest month, 华北×渠道B): amount and
            # refund exist, order id is empty → order count incomplete, AOV denominator 0.
            row("05", "C-002", "华北", "渠道B", "主产品", 1, 30.0, 30.0, "全额退款", order="" if latest else None),
            row("06", "C-004", "华南", "渠道A", "主产品", 1, 45.0, 0.0, "已完成"),
            row("07", "C-003", "华北", "渠道A", "主产品", 1, 70.0, 0.0, "已完成"),
            row("C1", "C-999", "华东", "渠道A", "主产品", 1, 999.0, 0.0, "已取消"),
        ])
        # Missing-value rows: amount empty in month 21 (2025-03), refund empty in month 22 (2025-04).
        if i == 20:
            rows.append(row("08", "C-006", "华南", "渠道B", "主产品", 1, None, 0.0, "已完成"))
        if i == 21:
            rows.append(row("09", "C-007", "华东", "渠道B", "主产品", 1, 55.0, None, "已完成"))
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str] | None = None) -> Path:
    columns = columns or COLUMNS
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: ("" if row.get(col) is None else row.get(col)) for col in columns})
    return path


def make_variants(outdir: Path, *, start_year: int = 2023, start_month: int = 7, months: int = 36, missing_month: str = "2024-12") -> dict[str, Any]:
    """Write base, missing-month and renamed-column CSV variants + manifest."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows = generate_synthetic_orders(start_year, start_month, months)
    base = write_csv(outdir / "synthetic_orders_36m.csv", rows)
    missing_rows = [r for r in rows if str(r["订单日期"])[:7] != missing_month]
    missing = write_csv(outdir / "synthetic_orders_missing_month.csv", missing_rows)
    renamed_rows = [{RENAME_MAP[k]: v for k, v in r.items()} for r in rows]
    renamed = write_csv(outdir / "synthetic_orders_renamed.csv", renamed_rows, RENAMED_COLUMNS)

    def sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    manifest = {
        "synthetic_only": True,
        "seed": "deterministic-local-formula",
        "base": {"file": base.name, "rows": len(rows), "sha256": sha(base)},
        "missing_month": {"file": missing.name, "rows": len(missing_rows), "excluded_month": missing_month, "sha256": sha(missing)},
        "renamed": {"file": renamed.name, "rows": len(renamed_rows), "rename_map": RENAME_MAP, "sha256": sha(renamed)},
        "coverage": {"start": f"{start_year:04d}-{start_month:02d}", "months": months},
        "notes": [
            "合成经营数据：仅用于演示与测试，不含任何真实样本值。",
            "含多行同单、重复客户、取消、全额/部分退款、金额/退款额空值；最近月华北×渠道B为全额退款切片。",
        ],
    }
    (outdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate deterministic synthetic order-line CSVs")
    parser.add_argument("--out", default="synthetic-bi-demo")
    args = parser.parse_args()
    print(json.dumps(make_variants(Path(args.out)), ensure_ascii=False, indent=2))
