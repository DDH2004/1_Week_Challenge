from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass
class MetadataFingerprint:
    n_rows: int
    n_cols: int
    columns: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_rows": self.n_rows,
            "n_cols": self.n_cols,
            "columns": self.columns,
        }


def _series_stats(series: pd.Series) -> dict[str, Any]:
    non_null = series.dropna()
    dtype_name = str(series.dtype)
    base = {
        "dtype": dtype_name,
        "null_count": int(series.isna().sum()),
        "unique_count": int(non_null.nunique()),
    }

    if pd.api.types.is_numeric_dtype(series):
        base.update(
            {
                "min": float(non_null.min()) if not non_null.empty else None,
                "max": float(non_null.max()) if not non_null.empty else None,
                "mean": float(non_null.mean()) if not non_null.empty else None,
                "std": float(non_null.std()) if len(non_null) > 1 else 0.0,
            }
        )
    else:
        value_counts = non_null.astype(str).value_counts(dropna=True)
        top_values = value_counts.head(10).to_dict()
        base.update({"top_values": {str(k): int(v) for k, v in top_values.items()}})

    return base


def build_metadata_fingerprint(df: pd.DataFrame) -> MetadataFingerprint:
    columns = {col: _series_stats(df[col]) for col in df.columns}
    return MetadataFingerprint(n_rows=len(df), n_cols=len(df.columns), columns=columns)


def dataframe_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compact table for UI display."""
    rows = []
    for col in df.columns:
        series = df[col]
        row = {
            "column": col,
            "dtype": str(series.dtype),
            "nulls": int(series.isna().sum()),
            "unique": int(series.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(series):
            row.update(
                {
                    "min": float(series.min()) if not series.dropna().empty else None,
                    "max": float(series.max()) if not series.dropna().empty else None,
                    "mean": float(series.mean()) if not series.dropna().empty else None,
                    "std": float(series.std()) if len(series.dropna()) > 1 else 0.0,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)
