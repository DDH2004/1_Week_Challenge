from __future__ import annotations

import random
import re

from privacy_mirror.llm_clients import LLMConfig, call_llm

ENTITY_PATTERNS = {
    r"\bRoom\s*\d+\b": "a controlled lab",
    r"\bLab\s*\d+\b": "a controlled lab",
    r"\bDr\.\s+[A-Z][a-z]+\b": "a lead researcher",
    r"\bProf\.\s+[A-Z][a-z]+\b": "a senior investigator",
    r"\bBrand\s+[A-Z]\b": "a commercial instrument",
    r"\b[A-Z]{2,}-\d{2,}\b": "an internal asset",
    r"\bID[-_ ]?\w+\b": "an anonymized record",
}


def scrub_entities(text: str) -> str:
    scrubbed = text
    for pattern, replacement in ENTITY_PATTERNS.items():
        scrubbed = re.sub(pattern, replacement, scrubbed)

    # Fallback for likely personal names: two capitalized tokens.
    scrubbed = re.sub(r"\b([A-Z][a-z]+\s+[A-Z][a-z]+)\b", "a research team member", scrubbed)
    return scrubbed


def _replace_numeric_mentions(text: str, numeric_mapping: dict[str, dict[str, float]]) -> str:
    synced = text

    for col, stats in numeric_mapping.items():
        col_pattern = re.escape(col)
        number_pattern = re.compile(
            rf"({col_pattern}[^\n\r\d-]{{0,24}})(-?\d+(?:\.\d+)?)",
            flags=re.IGNORECASE,
        )

        syn_min = stats.get("syn_min", stats.get("syn_mean", 0.0))
        syn_max = stats.get("syn_max", stats.get("syn_mean", 0.0))
        syn_mean = stats.get("syn_mean", 0.0)

        def _rewrite(
            match: re.Match,
            syn_min: float = syn_min,
            syn_max: float = syn_max,
            syn_mean: float = syn_mean,
        ) -> str:
            prefix = match.group(1)
            old = float(match.group(2))
            jitter = random.uniform(-0.2, 0.2) * max(abs(syn_max - syn_min), 1.0)
            candidate = min(max(syn_mean + jitter, syn_min), syn_max)
            decimals = 1 if abs(old) >= 10 else 2
            return f"{prefix}{candidate:.{decimals}f}"

        synced = number_pattern.sub(_rewrite, synced)

    # Special handling for generic °C mentions when a temperature-like signal exists.
    temp_keys = [k for k in numeric_mapping if re.search(r"temp|temperature|celsius", k, flags=re.IGNORECASE)]
    if temp_keys:
        tstats = numeric_mapping[temp_keys[0]]
        c_pattern = re.compile(r"(-?\d+(?:\.\d+)?)\s*°?C", flags=re.IGNORECASE)

        def _rewrite_c(match: re.Match) -> str:
            old = float(match.group(1))
            syn_min = tstats.get("syn_min", old)
            syn_max = tstats.get("syn_max", old)
            candidate = min(max(random.uniform(syn_min, syn_max), syn_min), syn_max)
            decimals = 1 if abs(old) >= 10 else 2
            return f"{candidate:.{decimals}f}°C"

        synced = c_pattern.sub(_rewrite_c, synced)

    return synced


def synchronize_narrative(
    original_text: str,
    numeric_mapping: dict[str, dict[str, float]],
    llm_config: LLMConfig,
) -> str:
    scrubbed = scrub_entities(original_text)
    local_synced = _replace_numeric_mentions(scrubbed, numeric_mapping)

    if llm_config.provider == "none":
        return local_synced

    prompt = (
        "Rewrite the lab note with strict privacy abstraction and logical consistency.\n"
        "Requirements:\n"
        "1) Keep methodology and scientific intent.\n"
        "2) Replace specific entities with generalized roles/objects.\n"
        "3) Ensure quantitative references match synthetic ranges.\n"
        "4) Do not introduce any original names, room numbers, IDs, or brands.\n\n"
        f"NUMERIC_MAPPING (synthetic targets):\n{numeric_mapping}\n\n"
        f"DRAFT_TEXT:\n{local_synced}"
    )
    system = "Return only rewritten narrative text."

    try:
        improved = call_llm(llm_config, prompt=prompt, system=system)
        return improved.strip() or local_synced
    except RuntimeError:
        return local_synced


def extract_sensitive_tokens(text: str) -> set[str]:
    tokens = set()
    patterns = [
        r"\bRoom\s*\d+\b",
        r"\bDr\.\s+[A-Z][a-z]+\b",
        r"\bProf\.\s+[A-Z][a-z]+\b",
        r"\b[A-Z]{2,}-\d{2,}\b",
        r"\bID[-_ ]?\w+\b",
    ]
    for pattern in patterns:
        for m in re.findall(pattern, text):
            tokens.add(m)
    return tokens
