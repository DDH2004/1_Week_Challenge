from __future__ import annotations

import re
from importlib.util import find_spec
from typing import Any

import numpy as np
import pandas as pd
from faker import Faker

fake = Faker()

PII_HINTS = {
    "name": "name",
    "first_name": "first_name",
    "last_name": "last_name",
    "email": "email",
    "phone": "phone_number",
    "mobile": "phone_number",
    "address": "address",
    "city": "city",
    "country": "country",
    "id": "bothify",
    "ssn": "ssn",
    "doctor": "name",
    "researcher": "name",
}


def infer_pii_columns(columns: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for col in columns:
        c = col.lower()
        for hint, faker_method in PII_HINTS.items():
            if hint in c:
                mapping[col] = faker_method
                break
    return mapping


def _fake_value(method: str) -> str:
    if method == "bothify":
        return fake.bothify(text="ID-####??")
    return str(getattr(fake, method)())


def _sample_categorical(top_values: dict[str, int], size: int) -> np.ndarray:
    if not top_values:
        return np.array(["Unknown"] * size)
    labels = list(top_values.keys())
    counts = np.array(list(top_values.values()), dtype=float)
    probs = counts / counts.sum()
    return np.random.choice(labels, size=size, p=probs)


def generate_with_numpy(blueprint: dict[str, Any], pii_cols: dict[str, str]) -> pd.DataFrame:
    row_count = int(blueprint.get("row_count", 0))
    strategies = blueprint.get("strategies", {})

    data: dict[str, Any] = {}
    for col, strat in strategies.items():
        if col in pii_cols:
            data[col] = [_fake_value(pii_cols[col]) for _ in range(row_count)]
            continue

        stype = strat.get("type", "categorical")
        if stype == "numeric":
            mean = float(strat.get("mean", strat.get("params", {}).get("mean", 0.0)) or 0.0)
            std = float(strat.get("std", strat.get("params", {}).get("std", 1.0)) or 1.0)
            min_v = strat.get("min", strat.get("params", {}).get("min"))
            max_v = strat.get("max", strat.get("params", {}).get("max"))
            values = np.random.normal(loc=mean, scale=max(std, 1e-6), size=row_count)
            if min_v is not None or max_v is not None:
                lo = float(min_v) if min_v is not None else values.min()
                hi = float(max_v) if max_v is not None else values.max()
                values = np.clip(values, lo, hi)
            data[col] = values
        else:
            tops = strat.get("top_values", strat.get("params", {}).get("top_values", {}))
            data[col] = _sample_categorical(tops, row_count)

    return pd.DataFrame(data)


def _tabgan_available() -> bool:
    return find_spec("tabgan") is not None and find_spec("tabgan.sampler") is not None


def generate_synthetic_tabular(
    original_df: pd.DataFrame,
    blueprint: dict[str, Any],
    method: str = "numpy",
    target_col: str | None = None,
) -> tuple[pd.DataFrame, dict[str, str]]:
    pii_cols = infer_pii_columns(list(original_df.columns))

    if method == "tabgan" and target_col and target_col in original_df.columns and _tabgan_available():
        try:
            from tabgan.sampler import GANGenerator

            train_df = original_df.copy()
            test_df = train_df.sample(min(len(train_df), 200), random_state=42)
            x_gen, y_gen = GANGenerator(gen_x_times=1.0).generate_data_pipe(
                train_df=train_df.drop(columns=[target_col]),
                train_labels=train_df[target_col],
                test_df=test_df.drop(columns=[target_col]),
            )
            synthetic = x_gen.copy()
            synthetic[target_col] = y_gen
            for col, faker_method in pii_cols.items():
                synthetic[col] = [_fake_value(faker_method) for _ in range(len(synthetic))]
            return synthetic.reset_index(drop=True), pii_cols
        except (ImportError, RuntimeError, ValueError, TypeError):
            pass

    synthetic = generate_with_numpy(blueprint, pii_cols)

    for col in original_df.columns:
        if col not in synthetic.columns:
            if col in pii_cols:
                synthetic[col] = [_fake_value(pii_cols[col]) for _ in range(len(synthetic))]
            elif pd.api.types.is_numeric_dtype(original_df[col]):
                synthetic[col] = np.random.normal(original_df[col].mean(), max(original_df[col].std(), 1e-6), len(synthetic))
            else:
                vocab = original_df[col].dropna().astype(str).unique().tolist() or ["Unknown"]
                synthetic[col] = np.random.choice(vocab, len(synthetic))

    synthetic = synthetic[original_df.columns]

    for col in synthetic.columns:
        if pd.api.types.is_integer_dtype(original_df[col]) and col not in pii_cols:
            synthetic[col] = np.round(synthetic[col]).astype("Int64")
        elif pd.api.types.is_float_dtype(original_df[col]) and col not in pii_cols:
            synthetic[col] = pd.to_numeric(synthetic[col], errors="coerce")
        elif col in pii_cols:
            synthetic[col] = synthetic[col].astype(str)
        else:
            synthetic[col] = synthetic[col].astype(str)

    # Ensure no lingering NaNs in numeric columns
    if not synthetic.empty:
        # Prevent completely NaN columns crashing things
        synthetic = synthetic.replace([np.inf, -np.inf], np.nan).ffill().bfill()

    return synthetic.reset_index(drop=True), pii_cols


def quick_numeric_mapping(original_df: pd.DataFrame, synthetic_df: pd.DataFrame) -> dict[str, dict[str, float]]:
    mapping: dict[str, dict[str, float]] = {}
    numeric_cols = [c for c in original_df.columns if pd.api.types.is_numeric_dtype(original_df[c]) and c in synthetic_df.columns]
    for col in numeric_cols:
        mapping[col] = {
            "orig_mean": float(original_df[col].mean()),
            "syn_mean": float(pd.to_numeric(synthetic_df[col], errors="coerce").mean()),
            "orig_min": float(original_df[col].min()),
            "orig_max": float(original_df[col].max()),
            "syn_min": float(pd.to_numeric(synthetic_df[col], errors="coerce").min()),
            "syn_max": float(pd.to_numeric(synthetic_df[col], errors="coerce").max()),
        }
    return mapping


def infer_temperature_column(columns: list[str]) -> str | None:
    for col in columns:
        if re.search(r"temp|temperature|celsius|°c", col, flags=re.IGNORECASE):
            return col
    return None
