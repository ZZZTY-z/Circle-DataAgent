"""P1 privacy regression: full-column value classification (policy v2).

Synthetic fixtures only.  These tests never read real samples and never call
an external service.
"""
from __future__ import annotations

import copy
import json

import pandas as pd
import pytest

from dataagent.bi.errors import BIError
from dataagent.bi.field_policy import (
    FIELD_POLICY_VERSION,
    assert_no_restricted_values,
    classify_column,
    classify_columns,
)
from dataagent.bi.service import BIService
from dataagent.bi.synthetic import COLUMNS, write_csv
from dataagent.store import DatasetStore


LATE = "SYN-MOB-LATE-"


def _rows(late_notes: list[str] | None = None) -> list[dict]:
    late_notes = late_notes or [f"{LATE}{i:04d}" for i in range(5)]
    rows: list[dict] = []
    for i in range(205):
        rows.append(
            {
                "订单号": f"LP-ORD-{i:04d}",
                "订单日期": "2026-06-15",
                "客户ID": f"LP-CUST-{i:04d}",
                "区域": "华东" if i % 2 == 0 else "华南",
                "渠道": "渠道A" if i % 3 else "渠道B",
                "商品": "合成隐私回归商品",
                "数量": 1,
                "金额": 10.0,
                "退款额": 0.0,
                "订单状态": "已完成",
                "备注": "常规履约说明",
            }
        )
    for offset, note in enumerate(late_notes):
        rows[200 + offset]["备注"] = note
    return rows


def _seed(tmp_path):
    rows = _rows()
    path = write_csv(tmp_path / "p1_late_pii.csv", rows, COLUMNS + ["备注"])
    store = DatasetStore(tmp_path / "datasets")
    meta = store.ingest(path, "P1 合成晚段隐私探针")
    svc = BIService(store, root=tmp_path / "bi", clock=lambda: "2026-07-01T00:00:00Z")
    return svc, meta, rows


def test_policy_version_is_bumped():
    assert FIELD_POLICY_VERSION == "bi-public-business-fields/2"


def test_late_row_synthetic_values_are_restricted_even_when_first_200_are_benign():
    rows = _rows()
    df = pd.DataFrame(rows)
    # The old head-only decision would have called this free-text column public.
    assert not any(LATE in value for value in df["备注"].iloc[:200])
    assert classify_column("备注", df["备注"].iloc[:200]) == "public"
    # Full deterministic scan sees rows 201..205 and fails closed.
    assert classify_column("备注", df["备注"]) == "pii"
    assert classify_columns(df)["备注"] == "pii"
    assert df["备注"].iloc[200] == f"{LATE}0000"


@pytest.mark.parametrize(
    "late_value",
    [
        "备注里夹带手机号 13800138000，请勿外传",
        "邮件联系 a@example.invalid 跟进订单",
        "证件号 11010519491231002X 已核验",
        "银行卡 6222021234567890123 待退款",
        "SYN-MOB-LATE-9999 晚段合成哨兵",
        "头像 https://example.invalid/avatar/user-1.png",
    ],
)
def test_full_scan_detects_embedded_pii_only_after_row_200(late_value):
    ser = pd.Series(["普通说明"] * 200 + ["普通说明"] * 9 + [late_value])
    assert classify_column("备注", ser.iloc[:200]) == "public"
    assert classify_column("备注", ser) == "pii"


def test_mapping_late_pii_free_text_to_region_is_rejected_before_artifacts(tmp_path):
    svc, meta, rows = _seed(tmp_path)
    schema = svc.get_schema(meta.id)
    assert "备注" not in [col["name"] for col in schema["columns"]]
    assert LATE not in json.dumps(schema, ensure_ascii=False)

    draft = svc.draft(meta.id, "P1 晚段隐私看板")
    spec = copy.deepcopy(draft["draft_spec"])
    assert "备注" not in spec["field_map"].values()
    # Synthetic bypass attempt from the t12 probe: map innocuous-looking free
    # text to the region role.  Validation must reject before rows/cache/snap.
    spec["field_map"]["region"] = "备注"
    spec["filters"] = {}
    with pytest.raises(BIError) as raised:
        svc.create_dashboard(spec)
    err = raised.value
    assert err.code == "field_forbidden"
    assert err.status == 422
    assert err.details.get("role") == "region"
    assert LATE not in str(err) and LATE not in json.dumps(err.details, ensure_ascii=False)

    # No snapshot, cache, dashboard, report or audit artifact may carry values.
    root = tmp_path / "bi"
    for path in root.rglob("*"):
        if path.is_file():
            content = path.read_text(encoding="utf-8", errors="ignore")
            assert LATE not in content, f"sensitive sentinel leaked into {path.name}"
    assert svc.list_dashboards(meta.id) == []
    assert "SYN-MOB-LATE" not in json.dumps(svc.metrics(), ensure_ascii=False)
    # The raw synthetic source only lives in the local dataset store, never in
    # any API-facing response asserted above.
    assert any(LATE in row["备注"] for row in rows[200:])


def test_export_value_scan_reads_beyond_row_500(tmp_path):
    values = ["普通说明"] * 595 + [f"{LATE}0999"]
    df = pd.DataFrame({"备注": values})
    policies = classify_columns(df)
    assert policies["备注"] == "pii"
    assert_no_restricted_values(df, {"net_sales": "10.00"}, policies=policies)
    with pytest.raises(BIError) as raised:
        assert_no_restricted_values(
            df, {"leak": {"label": f"{LATE}0999"}}, policies=policies
        )
    assert raised.value.code == "field_forbidden"
    # Even a payload containing a fragment of the late value is refused.
    with pytest.raises(BIError):
        assert_no_restricted_values(df, {"leak": f"前缀 {LATE}0999 后缀"}, policies=policies)


def test_policy_bump_purges_old_cache_and_snapshots_but_keeps_current(tmp_path):
    svc, meta, _ = _seed(tmp_path)
    root = tmp_path / "bi"
    cache_dir = root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = svc._snap_dir()
    snap_dir.mkdir(parents=True, exist_ok=True)

    old_cache = cache_dir / "legacy-v1.json"
    old_cache.write_text(
        json.dumps(
            {"field_policy_version": "bi-public-business-fields/1", "record": {"value": f"{LATE}0001"}},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    old_snap = snap_dir / "snap_legacy_v1.json"
    old_snap.write_text(
        json.dumps(
            {
                "field_policy_version": "bi-public-business-fields/1",
                "snapshot": {"field_policy_version": "bi-public-business-fields/1", "title": f"{LATE}0001"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    # A mismatch in the inner snapshot marker is also legacy and removed.
    old_inner = snap_dir / "snap_legacy_inner.json"
    old_inner.write_text(
        json.dumps(
            {
                "field_policy_version": FIELD_POLICY_VERSION,
                "snapshot": {"field_policy_version": "bi-public-business-fields/1", "title": f"{LATE}0002"},
            }
        ),
        encoding="utf-8",
    )
    current_cache = cache_dir / "current-v2.json"
    current_cache.write_text(
        json.dumps({"field_policy_version": FIELD_POLICY_VERSION, "record": {"value": "普通汇总"}}),
        encoding="utf-8",
    )
    current_snap = snap_dir / "snap_current_v2.json"
    current_snap.write_text(
        json.dumps(
            {
                "field_policy_version": FIELD_POLICY_VERSION,
                "snapshot": {"field_policy_version": FIELD_POLICY_VERSION, "title": "普通汇总"},
            }
        ),
        encoding="utf-8",
    )

    restarted = BIService(svc.store, root=root, clock=lambda: "2026-07-01T00:00:00Z")
    assert not old_cache.exists() and not old_snap.exists() and not old_inner.exists()
    assert current_cache.exists() and current_snap.exists()
    for path in root.rglob("*.json"):
        assert LATE not in path.read_text(encoding="utf-8", errors="ignore")
    assert restarted.principal == svc.principal
