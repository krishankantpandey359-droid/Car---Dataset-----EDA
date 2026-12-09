"""Reusable data-quality, provenance and outlier helpers for the Cars EDA project."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"Make", "Model", "Year", "Engine HP", "MSRP"}
QUALITY_COLUMNS = {
    "Year": "non_positive_year",
    "Engine HP": "non_positive_horsepower",
    "Engine Cylinders": "non_positive_cylinders",
    "highway MPG": "non_positive_highway_mpg",
    "city mpg": "non_positive_city_mpg",
    "MSRP": "non_positive_msrp",
}


def validate_cars(frame: pd.DataFrame) -> None:
    """Validate the minimum schema required for the car dataset."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
    if frame.empty:
        raise ValueError("Cars dataset is empty.")
    if frame.columns.has_duplicates:
        duplicates = frame.columns[frame.columns.duplicated()].unique().tolist()
        raise ValueError(f"Cars dataset contains duplicate column names: {duplicates}")
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"Cars dataset is missing required columns: {sorted(missing)}")


def data_quality_flags(frame: pd.DataFrame) -> pd.DataFrame:
    """Count missing, non-numeric, non-finite and non-positive values per field."""
    validate_cars(frame)
    records = []
    for column, non_positive_label in QUALITY_COLUMNS.items():
        if column not in frame.columns:
            continue
        raw = frame[column]
        numeric = pd.to_numeric(raw, errors="coerce")
        finite = pd.Series(
            np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan)),
            index=frame.index,
        )
        invalid = ~raw.isna() & (numeric.isna() | ~finite)
        records.append({
            "column": column,
            "missing_values": int(raw.isna().sum()),
            "non_numeric_or_non_finite": int(invalid.sum()),
            non_positive_label: int((finite & numeric.le(0)).sum()),
            "valid_positive_values": int((finite & numeric.gt(0)).sum()),
        })
    return pd.DataFrame(records).set_index("column") if records else pd.DataFrame()


def remove_exact_duplicates(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicate rows from a prepared analysis dataframe."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
    if frame.empty:
        raise ValueError("Cannot deduplicate an empty dataframe.")
    return frame.drop_duplicates().copy()


def iqr_sensitivity_filter(
    frame: pd.DataFrame,
    columns: tuple[str, ...] = ("Engine HP", "MSRP"),
    multiplier: float = 1.5,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return an IQR-filtered copy and row mask; original data stays unchanged."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
    if frame.empty:
        raise ValueError("Cannot calculate IQR on an empty dataframe.")
    valid_multiplier_type = isinstance(
        multiplier, (int, float, np.integer, np.floating)
    ) and not isinstance(multiplier, (bool, np.bool_))
    if (
        not valid_multiplier_type
        or not np.isfinite(multiplier)
        or multiplier <= 0
    ):
        raise ValueError(
            "IQR multiplier must be a finite positive number, "
            "not a boolean or non-numeric value."
        )
    if not columns:
        raise ValueError("At least one IQR column is required.")
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing IQR columns: {sorted(missing)}")
    numeric = frame.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError("IQR columns must contain only finite numeric values.")
    q1, q3 = numeric.quantile(.25), numeric.quantile(.75)
    spread = q3 - q1
    mask = (
        (numeric < q1 - multiplier * spread)
        | (numeric > q3 + multiplier * spread)
    ).any(axis=1)
    return frame.loc[~mask].copy(), mask


def build_dataset_manifest(
    csv_path: str | Path,
    *,
    source_type: str,
    source_reference: str | None = None,
    dataset_version: int | None = None,
) -> dict:
    """Fingerprint CSV bytes and avoid inferring provenance or reuse rights.

    Kaggle publisher/licence references are recorded only for the pinned
    Kaggle source. Local files and uploads retain unknown provenance/licence.
    A checksum proves file identity/integrity, not ownership or licence.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file does not exist: {path}")
    if not isinstance(source_type, str) or not source_type.strip():
        raise ValueError("source_type must be a non-empty string.")
    if dataset_version is not None and (
        isinstance(dataset_version, bool)
        or not isinstance(dataset_version, int)
        or dataset_version < 1
    ):
        raise ValueError("dataset_version must be a positive integer or None.")
    if source_type == "kaggle_versioned" and not source_reference:
        raise ValueError("source_reference is required for kaggle_versioned data.")
    if source_type != "kaggle_versioned" and dataset_version is not None:
        raise ValueError("dataset_version is only valid for kaggle_versioned data.")

    payload = path.read_bytes()
    frame = pd.read_csv(path)
    validate_cars(frame)
    is_kaggle_source = source_type == "kaggle_versioned"
    return {
        "file_name": path.name,
        "file_size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "rows": int(len(frame)),
        "columns": [str(column) for column in frame.columns],
        "source_type": source_type,
        "source_reference": source_reference,
        "dataset_version": dataset_version,
        "retrieval_date": None,
        "original_publisher": "CooperUnion" if is_kaggle_source else None,
        "licence_status": (
            "refer to original Kaggle dataset page; not independently re-verified by this manifest"
            if is_kaggle_source
            else "unknown; verify the original source and licence before reuse"
        ),
        "interpretation": (
            "The SHA-256 fingerprint identifies the exact downloaded/local CSV bytes. "
            "It does not by itself establish publisher ownership, data accuracy or reuse rights."
        ),
    }


def write_dataset_manifest(
    csv_path: str | Path,
    output_path: str | Path,
    *,
    source_type: str,
    source_reference: str | None = None,
    dataset_version: int | None = None,
) -> dict:
    """Write a JSON provenance/integrity manifest for one loaded CSV."""
    manifest = build_dataset_manifest(
        csv_path,
        source_type=source_type,
        source_reference=source_reference,
        dataset_version=dataset_version,
    )
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest
