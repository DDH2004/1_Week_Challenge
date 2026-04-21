from __future__ import annotations

import json
from typing import Any

from privacy_mirror.llm_clients import LLMConfig, call_llm


def _heuristic_blueprint(fingerprint: dict[str, Any]) -> dict[str, Any]:
    strategies: dict[str, dict[str, Any]] = {}
    for col, meta in fingerprint.get("columns", {}).items():
        dtype = str(meta.get("dtype", "")).lower()
        if any(token in dtype for token in ["int", "float", "double"]):
            strategies[col] = {
                "type": "numeric",
                "distribution": "gaussian_clipped",
                "mean": meta.get("mean"),
                "std": max(float(meta.get("std") or 0.0), 1e-6),
                "min": meta.get("min"),
                "max": meta.get("max"),
            }
        elif "bool" in dtype:
            strategies[col] = {"type": "categorical", "distribution": "bernoulli"}
        else:
            strategies[col] = {
                "type": "categorical",
                "distribution": "frequency_based",
                "top_values": meta.get("top_values", {}),
            }

    return {
        "row_count": fingerprint.get("n_rows", 0),
        "strategies": strategies,
        "notes": "Heuristic blueprint generated locally (no external LLM call).",
    }


def design_generation_blueprint(fingerprint: dict[str, Any], llm_config: LLMConfig) -> dict[str, Any]:
    if llm_config.provider == "none":
        return _heuristic_blueprint(fingerprint)

    prompt = (
        "You are the Blueprint Agent for privacy-preserving synthetic data.\n"
        "Given ONLY metadata (no raw rows), produce a JSON object with keys:"
        " row_count, strategies, notes.\n"
        "For each column, add a strategy object with fields:"
        " type (numeric|categorical), distribution, params.\n"
        "Use gaussian_clipped for continuous values, poisson for counts when sensible,"
        " frequency_based for categoricals.\n"
        "Return valid JSON only.\n\n"
        f"METADATA_FINGERPRINT:\n{json.dumps(fingerprint, indent=2)}"
    )
    system = "Never request raw rows. Output strict JSON."

    try:
        response = call_llm(llm_config, prompt=prompt, system=system)
        start = response.find("{")
        end = response.rfind("}")
        if start == -1 or end == -1:
            raise ValueError("No JSON object found in LLM response")
        parsed = json.loads(response[start : end + 1])
        if "strategies" not in parsed:
            raise ValueError("Missing strategies in blueprint response")
        return parsed
    except (RuntimeError, ValueError, json.JSONDecodeError, TypeError):
        return _heuristic_blueprint(fingerprint)
