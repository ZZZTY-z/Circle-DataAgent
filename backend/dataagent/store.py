from __future__ import annotations

import csv
import json
import re
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
import polars as pl

from .models import DatasetMeta

_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030", "big5", "latin-1")
_DELIMS = (",", ";", "\t", "|")
_COPY_SUFFIXES = {".csv", ".tsv", ".txt", ".parquet", ".json", ".jsonl", ".xlsx", ".xls"}
_INDEX_LOCK = threading.Lock()


def _detect_encoding(path: Path, probe: int = 128 * 1024) -> str:
    raw = path.open("rb").read(probe)
    if raw.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    for enc in ("utf-8", "gb18030", "big5"):
        try:
            raw.decode(enc)
            return enc
        except UnicodeDecodeError:
            continue
    return "latin-1"


def _detect_delimiter(path: Path, encoding: str) -> str:
    text = ""
    try:
        with path.open("r", encoding=encoding, errors="replace") as fh:
            text = fh.read(8192)
    except OSError:
        return ","
    try:
        return csv.Sniffer().sniff(text, delimiters="".join(_DELIMS)).delimiter
    except csv.Error:
        first = text.splitlines()[0] if text else ""
        counts = {d: first.count(d) for d in _DELIMS}
        best = max(counts, key=counts.get)
        return best if counts[best] > 0 else ","


def _unique_columns(columns: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for i, raw in enumerate(columns):
        name = str(raw).replace("\n", " ").strip()
        if not name or name.lower().startswith("unnamed"):
            name = f"col_{i + 1}"
        base = name
        k = 1
        while name in seen:
            name = f"{base}_{k}"
            k += 1
        seen.add(name)
        out.append(name)
    return out


def excel_sheets(source) -> list[str]:
    with pd.ExcelFile(source, engine="openpyxl") as workbook:
        if not workbook.sheet_names:
            raise ValueError("工作簿中没有可读取的工作表")
        return workbook.sheet_names


def _read_frame(path: Path, sheet: str | None = None) -> pl.DataFrame:
    suffix = path.suffix.lower()
    if sheet is not None and suffix not in {".xlsx", ".xlsm"}:
        raise ValueError("仅支持为 xlsx、xlsm 指定工作表")
    if suffix in {".parquet", ".pq"}:
        return pl.read_parquet(path)

    if suffix in {".xlsx", ".xls", ".xlsm"}:
        pdf = pd.read_excel(path, sheet_name=sheet if sheet is not None else 0)
        pdf.columns = _unique_columns([str(c) for c in pdf.columns])
        return pl.from_pandas(pdf, include_index=False)

    if suffix in {".json", ".jsonl", ".ndjson"}:
        if suffix == ".json":
            try:
                return pl.read_json(path)
            except Exception:
                pass
        return pl.read_ndjson(path)

    if suffix in {".csv", ".txt", ".tsv"}:
        enc = _detect_encoding(path)
        delim = "\t" if suffix == ".tsv" else _detect_delimiter(path, enc)
        if enc in ("utf-8", "utf-8-sig"):
            try:
                df = pl.read_csv(
                    path,
                    separator=delim,
                    infer_schema_length=20000,
                    try_parse_dates=True,
                    ignore_errors=True,
                    null_values=["", "NA", "N/A", "null", "NULL", "None", "-", "--"],
                )
                return df.rename(dict(zip(df.columns, _unique_columns(df.columns), strict=False)))
            except Exception:
                pass
        pdf = pd.read_csv(
            path,
            encoding=enc,
            sep=delim,
            low_memory=False,
            on_bad_lines="skip",
            na_values=["", "NA", "N/A", "null", "NULL", "None", "-", "--"],
        )
        pdf.columns = _unique_columns([str(c) for c in pdf.columns])
        return pl.from_pandas(pdf, include_index=False)

    raise ValueError(f"Unsupported file type: {suffix or '(no extension)'}")


def _stringify_dates(pdf: pd.DataFrame) -> pd.DataFrame:
    out = pdf.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].dt.strftime("%Y-%m-%d %H:%M:%S").str.replace(" 00:00:00", "", regex=False)
    return out


class DatasetStore:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._index_path = self.root / "index.json"

    # ---------- index ----------
    def _read_index(self) -> list[dict]:
        if not self._index_path.exists():
            return []
        try:
            payload = json.loads(self._index_path.read_text(encoding="utf-8"))
            return payload.get("datasets", [])
        except (OSError, json.JSONDecodeError):
            return []

    def _write_index(self, items: list[dict]) -> None:
        tmp = self._index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"datasets": items}, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self._index_path)

    def list(self) -> list[DatasetMeta]:
        return [DatasetMeta(**item) for item in self._read_index()]

    def get(self, dataset_id: str) -> DatasetMeta:
        for item in self._read_index():
            if item["id"] == dataset_id:
                return DatasetMeta(**item)
        raise KeyError(f"dataset not found: {dataset_id}")

    def version(self, dataset_id: str) -> str:
        """Content fingerprint of the exact local data snapshot.

        Consent bindings use this byte hash (plus the dataset id and resolved
        field names), so replacing/deriving a dataset invalidates old grants.
        """
        import hashlib

        meta = self.get(dataset_id)
        h = hashlib.sha256()
        with open(meta.parquet_path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1_048_576), b""):
                h.update(chunk)
        return h.hexdigest()

    # ---------- ingest ----------
    def ingest(
        self, source: Path, name: str | None = None, parent_id: str | None = None,
        *, sheet: str | None = None,
    ) -> DatasetMeta:
        source = Path(source)
        df = _read_frame(source, sheet)
        if df.width == 0:
            raise ValueError("No columns detected")
        if df.height == 0:
            raise ValueError("No rows detected")

        dataset_id = uuid.uuid4().hex[:12]
        target = self.root / f"{dataset_id}.parquet"
        df.write_parquet(target, compression="zstd")

        meta = DatasetMeta(
            id=dataset_id,
            name=name or (f"{source.stem} · {sheet}" if sheet else source.stem),
            source_path=str(source),
            parquet_path=str(target),
            rows=df.height,
            cols=df.width,
            size_mb=round(target.stat().st_size / 1_048_576, 2),
            parent_id=parent_id,
        )
        with _INDEX_LOCK:
            items = self._read_index()
            items.insert(0, meta.model_dump())
            self._write_index(items)
        return meta

    def save_upload(self, filename: str, data: bytes, sheet: str | None = None) -> DatasetMeta:
        safe = re.sub(r"[^\w.\-\u4e00-\u9fff]+", "_", filename) or "dataset.csv"
        # Keep the uploaded file so derived copies can live next to a real source file.
        folder = self.root.parent / "uploads" / uuid.uuid4().hex[:10]
        folder.mkdir(parents=True, exist_ok=True)
        upload = folder / safe
        upload.write_bytes(data)
        try:
            stem = Path(filename).stem
            return self.ingest(upload, name=f"{stem} · {sheet}" if sheet else stem, sheet=sheet)
        except Exception:
            upload.unlink(missing_ok=True)
            raise

    def ingest_frame(self, pdf: pd.DataFrame, name: str, source_path: str = "") -> DatasetMeta:
        if pdf.empty or pdf.shape[1] == 0:
            raise ValueError("查询没有返回任何数据")
        working = pdf.copy()
        working.columns = _unique_columns([str(c) for c in working.columns])
        dataset_id = uuid.uuid4().hex[:12]
        target = self.root / f"{dataset_id}.parquet"
        pl.from_pandas(_stringify_dates(working), include_index=False).write_parquet(
            target, compression="zstd"
        )
        meta = DatasetMeta(
            id=dataset_id,
            name=name or "database query",
            source_path=source_path,
            parquet_path=str(target),
            rows=int(working.shape[0]),
            cols=int(working.shape[1]),
            size_mb=round(target.stat().st_size / 1_048_576, 2),
        )
        with _INDEX_LOCK:
            items = self._read_index()
            items.insert(0, meta.model_dump())
            self._write_index(items)
        return meta

    def derive(
        self,
        parent_id: str,
        pdf: pd.DataFrame,
        suffix: str,
        name: str | None = None,
        source_path: str | None = None,
        derived_kind: str | None = None,
        derivation_rule: str | None = None,
    ) -> DatasetMeta:
        dataset_id = uuid.uuid4().hex[:12]
        target = self.root / f"{dataset_id}.parquet"
        pl.from_pandas(_stringify_dates(pdf), include_index=False).write_parquet(
            target, compression="zstd"
        )
        parent = self.get(parent_id)
        base_name = name or f"{parent.name} · {suffix}"
        existing = {item.name for item in self.list()}
        final_name = base_name
        counter = 2
        while final_name in existing:
            final_name = f"{base_name} {counter}"
            counter += 1
        meta = DatasetMeta(
            id=dataset_id,
            name=final_name,
            source_path=source_path or parent.source_path,
            parquet_path=str(target),
            rows=len(pdf),
            cols=pdf.shape[1],
            size_mb=round(target.stat().st_size / 1_048_576, 2),
            parent_id=parent_id,
            derived_kind=derived_kind,
            derivation_rule=derivation_rule,
        )
        with _INDEX_LOCK:
            items = self._read_index()
            items.insert(0, meta.model_dump())
            self._write_index(items)
        return meta

    def _lineage_root(self, dataset_id: str, items: list[dict] | None = None) -> DatasetMeta:
        """Find the lineage root, recovering if an old ancestor metadata entry is missing."""
        source_items = items if items is not None else self._read_index()
        by_id = {item["id"]: item for item in source_items}
        current = by_id.get(dataset_id)
        if current is None:
            return self.get(dataset_id)
        seen: set[str] = set()
        missing_parent = False
        while current.get("parent_id"):
            parent_id = current["parent_id"]
            if parent_id in seen or parent_id not in by_id:
                missing_parent = parent_id not in by_id
                break
            seen.add(current["id"])
            current = by_id[parent_id]
        if missing_parent:
            child_path = Path(str(by_id[dataset_id].get("source_path") or ""))
            if str(child_path):
                best: dict | None = None
                for item in source_items:
                    if item.get("parent_id") or item.get("id") == dataset_id:
                        continue
                    raw = item.get("source_path")
                    if not raw:
                        continue
                    candidate = Path(str(raw))
                    if (
                        candidate.parent == child_path.parent
                        and candidate.suffix.lower() == child_path.suffix.lower()
                        and child_path.stem.startswith(f"{candidate.stem}（副本）")
                    ):
                        if best is None or len(candidate.stem) > len(Path(str(best["source_path"])).stem):
                            best = item
                if best is not None:
                    current = best
        return DatasetMeta(**current)

    def write_copy_beside_source(
        self, parent_id: str, pdf: pd.DataFrame, label: str = "副本"
    ) -> Path | None:
        """Write a human-friendly copy next to the original file when possible."""
        parent = self.get(parent_id)
        # Always base copy names on the lineage root's source, not on a previous copy,
        # so repeated clean/drop operations don't create nested "副本的副本" names.
        root = self._lineage_root(parent_id)
        raw = root.source_path or parent.source_path or ""
        if not raw or "://" in raw:
            return None
        source = Path(raw)
        if not source.exists() or not source.is_file():
            return None
        suffix = source.suffix.lower()
        if suffix not in _COPY_SUFFIXES:
            return None

        target_suffix = ".xlsx" if suffix == ".xls" else source.suffix
        base = f"{source.stem}（{label}）"
        target = source.with_name(base + target_suffix)
        counter = 2
        while target.exists():
            target = source.with_name(f"{base}{counter}{target_suffix}")
            counter += 1

        try:
            if suffix in {".csv", ".txt"}:
                pdf.to_csv(target, index=False, encoding="utf-8-sig")
            elif suffix == ".tsv":
                pdf.to_csv(target, index=False, sep="\t", encoding="utf-8-sig")
            elif suffix == ".parquet":
                pdf.to_parquet(target, index=False)
            elif suffix in {".json", ".jsonl"}:
                pdf.to_json(
                    target,
                    orient="records",
                    force_ascii=False,
                    lines=(suffix == ".jsonl"),
                )
            elif suffix in {".xlsx", ".xls"}:
                pdf.to_excel(target, index=False)
            else:
                return None
        except (OSError, ValueError, ImportError):
            return None
        return target

    def delete(self, dataset_id: str) -> None:
        with _INDEX_LOCK:
            items = self._read_index()
            keep, drop = [], []
            for item in items:
                (drop if item["id"] == dataset_id else keep).append(item)
            self._write_index(keep)
        for item in drop:
            try:
                Path(item["parquet_path"]).unlink(missing_ok=True)
            except OSError:
                pass
            try:
                self.profile_path(item["id"]).unlink(missing_ok=True)
            except OSError:
                pass

    def prune_superseded_copies(self, latest_id: str) -> dict[str, Any]:
        """Keep the original dataset and newest cleaning/feature-removal copy."""
        with _INDEX_LOCK:
            items = self._read_index()
            by_id = {item["id"]: item for item in items}
            latest = by_id.get(latest_id)
            if latest is None:
                raise KeyError(f"dataset not found: {latest_id}")

            def root_for(dataset_id: str) -> str:
                return self._lineage_root(dataset_id, items).id

            root_id = root_for(latest_id)

            def is_managed_copy(item: dict) -> bool:
                if item.get("derived_kind") in {"clean", "drop_columns"}:
                    return True
                # Recognize copies created by older app versions before derived_kind existed.
                name = str(item.get("name") or "").lower()
                if any(marker in name for marker in ("清洗后", "特征删减后", "cleaned", "features_reduced")):
                    return True
                parent = by_id.get(item.get("parent_id") or "")
                child_source = item.get("source_path")
                parent_source = parent.get("source_path") if parent else None
                if not child_source or not parent_source or child_source == parent_source:
                    return False
                try:
                    child_path = Path(child_source)
                    parent_path = Path(parent_source)
                    expected_stem = f"{parent_path.stem}（副本）"
                    suffix = child_path.stem[len(expected_stem) :] if child_path.stem.startswith(expected_stem) else None
                    return (
                        child_path.parent == parent_path.parent
                        and child_path.suffix.lower() == parent_path.suffix.lower()
                        and suffix is not None
                        and (suffix == "" or suffix.isdigit())
                    )
                except (OSError, ValueError):
                    return False

            remove_items = [
                item
                for item in items
                if item["id"] not in {root_id, latest_id}
                and item.get("parent_id")
                and root_for(item["id"]) == root_id
                and is_managed_copy(item)
            ]
            removed_ids = {item["id"] for item in remove_items}
            latest["parent_id"] = root_id
            kept = [item for item in items if item["id"] not in removed_ids]
            self._write_index(kept)

        removed_files = 0
        failed_files = 0
        root_source = by_id.get(root_id, {}).get("source_path")
        latest_source = by_id.get(latest_id, {}).get("source_path")
        for item in remove_items:
            try:
                Path(item["parquet_path"]).unlink(missing_ok=True)
                self.profile_path(item["id"]).unlink(missing_ok=True)
            except OSError:
                failed_files += 1
            child_source = item.get("source_path")
            if not is_managed_copy(item) or not child_source or not root_source:
                continue
            if child_source in {root_source, latest_source}:
                continue
            try:
                child_path = Path(child_source)
                root_path = Path(root_source)
                expected_prefix = f"{root_path.stem}（副本）"
                is_expected_copy = (
                    child_path.exists()
                    and child_path.parent == root_path.parent
                    and child_path.suffix.lower() == root_path.suffix.lower()
                    and child_path.stem.startswith(expected_prefix)
                )
                if is_expected_copy:
                    child_path.unlink()
                    removed_files += 1
            except OSError:
                failed_files += 1

        return {
            "removed_count": len(remove_items),
            "removed_files": removed_files,
            "failed_files": failed_files,
            "removed_ids": sorted(removed_ids),
            "root_id": root_id,
        }

    # ---------- load ----------
    def load_polars(self, dataset_id: str) -> pl.DataFrame:
        meta = self.get(dataset_id)
        return pl.read_parquet(meta.parquet_path)

    def load_pandas(self, dataset_id: str) -> pd.DataFrame:
        return self.load_polars(dataset_id).to_pandas()

    # ---------- profile cache ----------
    def profile_path(self, dataset_id: str) -> Path:
        return self.root / f"{dataset_id}.profile.json"

    def get_profile(self, dataset_id: str, refresh: bool = False):
        from .models import DatasetProfile
        from .profiling import PROFILE_FORMAT_VERSION, build_profile

        path = self.profile_path(dataset_id)
        meta = self.get(dataset_id)
        # R12-R4/P-05: bind the cache to the exact content version as well as
        # the profile format/algorithm version.  A legacy cache without these
        # fields is a miss and is recomputed; this prevents cross-version
        # schema/statistics reuse after clean/derive/patch or code changes.
        current_version = self.version(dataset_id)
        if path.exists() and not refresh:
            try:
                cached = DatasetProfile.model_validate_json(path.read_text(encoding="utf-8"))
                if (
                    cached.dataset_id == dataset_id
                    and cached.dataset_version == current_version
                    and int(cached.profile_format_version or 0) == PROFILE_FORMAT_VERSION
                ):
                    return cached
            except (ValueError, OSError):
                pass
        profile = build_profile(dataset_id, meta.name, self.load_polars(dataset_id))
        profile.dataset_version = current_version
        profile.profile_format_version = PROFILE_FORMAT_VERSION
        path.write_text(profile.model_dump_json(), encoding="utf-8")
        return profile

    def preview(self, dataset_id: str, limit: int = 50) -> dict:
        meta = self.get(dataset_id)
        df = pl.read_parquet(meta.parquet_path, n_rows=limit)
        return {
            "columns": df.columns,
            "rows": [[_json_safe(v) for v in row] for row in df.iter_rows()],
            "total": meta.rows,
        }

    def parquet_path(self, dataset_id: str) -> Path:
        return Path(self.get(dataset_id).parquet_path)

    def duplicate(self, dataset_id: str) -> str:
        meta = self.get(dataset_id)
        src = Path(meta.parquet_path)
        new_id = uuid.uuid4().hex[:12]
        dst = self.root / f"{new_id}.parquet"
        shutil.copyfile(src, dst)
        new_meta = meta.model_copy(update={"id": new_id, "parquet_path": str(dst), "name": f"{meta.name} copy"})
        with _INDEX_LOCK:
            items = self._read_index()
            items.insert(0, new_meta.model_dump())
            self._write_index(items)
        return new_id


def _json_safe(value):
    if value is None:
        return None
    if isinstance(value, int) and abs(value) >= 2**53:
        return str(value)
    if isinstance(value, (int, str, bool)):
        return value
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)
