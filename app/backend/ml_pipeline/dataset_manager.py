# app/backend/ml_pipeline/dataset_manager.py
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Dict, Any, Optional
import pandas as pd
from .config import DATASETS_ROOT, PROCESSED_ROOT


@dataclass
class DatasetInfo:
    name: str  # logical name (for uploads: folder name; for core: stem)
    filename: str  # file on disk
    path: Path  # full path
    exists: bool
    rows: Optional[int] = None
    cols: Optional[int] = None
    format: Optional[str] = None  # "csv", "json", "jsonl"
    notes: Optional[str] = None
    source: Optional[str] = None  # "core" or "uploaded"


SUPPORTED_EXTS = {
    ".csv": "csv",
    ".json": "json",
    ".jsonl": "jsonl",
    ".ndjson": "jsonl",
}


def _guess_format(path: Path) -> Optional[str]:
    ext = path.suffix.lower()
    return SUPPORTED_EXTS.get(ext)


def _read_dataset(path: Path, fmt: str) -> pd.DataFrame:
    if fmt == "csv":
        return pd.read_csv(path)
    if fmt == "json":
        return pd.read_json(path)
    if fmt == "jsonl":
        # lines=True means each line is a separate JSON object
        return pd.read_json(path, lines=True)

    raise ValueError(f"Unsupported format: {fmt}")


# Discover datasets directly under DATASETS_ROOT (excluding 'uploads' and 'processed')
def list_core_datasets() -> List[DatasetInfo]:
    infos: List[DatasetInfo] = []

    if not DATASETS_ROOT.exists():
        return infos

    for item in DATASETS_ROOT.iterdir():
        if item.name in {"uploads", "processed"}:
            continue

        if not item.is_file():
            continue

        fmt = _guess_format(item)
        if not fmt:
            continue

        info = DatasetInfo(
            name=item.stem,
            filename=item.name,
            path=item,
            exists=item.exists(),
            format=fmt,
            notes="Core dataset discovered from DATASETS_ROOT.",
            source="core",
        )

        if info.exists:
            try:
                df = _read_dataset(info.path, fmt)
                info.rows, info.cols = df.shape
            except Exception as e:
                info.notes = f"{info.notes or ''} (read error: {e})".strip()

        infos.append(info)

    return infos


# Discover datasets under DATASETS_ROOT/uploads/<name>/file.ext.
def list_uploaded_datasets() -> List[DatasetInfo]:
    infos: List[DatasetInfo] = []
    uploads_dir = DATASETS_ROOT / "uploads"
    if not uploads_dir.exists():
        return infos

    for ds_dir in uploads_dir.iterdir():
        if not ds_dir.is_dir():
            continue

        logical_name = ds_dir.name

        for file in ds_dir.iterdir():
            if not file.is_file():
                continue

            fmt = _guess_format(file)
            if not fmt:
                continue

            info = DatasetInfo(
                name=logical_name,
                filename=file.name,
                path=file,
                exists=file.exists(),
                format=fmt,
                notes="Uploaded dataset.",
                source="uploaded",
            )

            if info.exists:
                try:
                    df = _read_dataset(info.path, fmt)
                    info.rows, info.cols = df.shape
                except Exception as e:
                    info.notes = f"{info.notes or ''} (read error: {e})".strip()
            infos.append(info)
    return infos


# Kept for backward compatibility: return 'core' datasets.
def list_raw_datasets() -> List[DatasetInfo]:
    return list_core_datasets()


def list_raw_datasets_as_dict() -> List[Dict[str, Any]]:
    return [asdict(info) for info in list_raw_datasets()]


def list_uploaded_datasets_as_dict() -> List[Dict[str, Any]]:
    return [asdict(info) for info in list_uploaded_datasets()]


# Convenience: core + uploaded.
def all_datasets() -> List[DatasetInfo]:
    return list_core_datasets() + list_uploaded_datasets()


# Filter core+uploaded datasets by file name.
def dataset_infos_for_filenames(filenames: List[str]) -> List[DatasetInfo]:
    if not filenames:
        return []
    filename_set = set(filenames)
    return [info for info in all_datasets() if info.filename in filename_set]


def debug_print_summary() -> None:
    print(f"DATASETS_ROOT = {DATASETS_ROOT}")

    print("Core datasets:")
    for info in list_core_datasets():
        status = "MISSING"
        if info.exists and info.rows is not None:
            status = f"OK ({info.rows} rows, {info.cols} cols)"
        elif info.exists:
            status = "EXISTS (unreadable)"

        print(f"- {info.name:20s} [{status}]  -> {info.filename}")

    print("\nUploaded datasets:")
    for info in list_uploaded_datasets():
        status = "MISSING"
        if info.exists and info.rows is not None:
            status = f"OK ({info.rows} rows, {info.cols} cols)"
        elif info.exists:
            status = "EXISTS (unreadable)"

        print(f"- {info.name:20s} [{status}]  -> {info.filename}")
