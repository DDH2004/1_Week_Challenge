from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from privacy_mirror.narrative_pipeline import extract_sensitive_tokens


@dataclass
class AuditResult:
    tabular_row_overlap_pct: float
    tabular_column_value_overlap_pct: dict[str, float]
    narrative_sensitive_token_leaks: list[str]
    utility_notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tabular_row_overlap_pct": self.tabular_row_overlap_pct,
            "tabular_column_value_overlap_pct": self.tabular_column_value_overlap_pct,
            "narrative_sensitive_token_leaks": self.narrative_sensitive_token_leaks,
            "utility_notes": self.utility_notes,
        }


def _row_overlap(original_df: pd.DataFrame, synthetic_df: pd.DataFrame) -> float:
    if original_df.empty or synthetic_df.empty:
        return 0.0
    common_cols = [c for c in original_df.columns if c in synthetic_df.columns]
    if not common_cols:
        return 0.0
    left = original_df[common_cols].astype(str)
    right = synthetic_df[common_cols].astype(str)
    right_rows = set(map(tuple, right.to_numpy()))
    overlap = sum(1 for row in map(tuple, left.to_numpy()) if row in right_rows)
    return 100.0 * overlap / max(len(left), 1)


def _column_overlap(original_df: pd.DataFrame, synthetic_df: pd.DataFrame) -> dict[str, float]:
    overlaps: dict[str, float] = {}
    for col in original_df.columns:
        if col not in synthetic_df.columns:
            continue
        orig_values = set(original_df[col].dropna().astype(str).unique().tolist())
        syn_values = set(synthetic_df[col].dropna().astype(str).unique().tolist())
        if not orig_values:
            overlaps[col] = 0.0
            continue
        common = len(orig_values.intersection(syn_values))
        overlaps[col] = 100.0 * common / len(orig_values)
    return overlaps


def audit_package(
    original_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    original_text: str,
    mirrored_text: str,
) -> AuditResult:
    row_overlap = _row_overlap(original_df, synthetic_df)
    col_overlap = _column_overlap(original_df, synthetic_df)

    sensitive = extract_sensitive_tokens(original_text)
    leaks = sorted([token for token in sensitive if token in mirrored_text])

    utility = [
        f"Rows preserved statistically: original={len(original_df)}, synthetic={len(synthetic_df)}",
        f"Average per-column unique-value overlap: {sum(col_overlap.values()) / max(len(col_overlap), 1):.2f}%",
        "Lower overlap is usually better for privacy; compare histograms for utility retention.",
    ]

    return AuditResult(
        tabular_row_overlap_pct=row_overlap,
        tabular_column_value_overlap_pct=col_overlap,
        narrative_sensitive_token_leaks=leaks,
        utility_notes=utility,
    )
