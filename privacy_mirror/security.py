from __future__ import annotations

import shutil
from pathlib import Path


TEMP_DIR = Path("temp_data")


def ensure_temp_dir() -> Path:
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    return TEMP_DIR


def clear_temp_data() -> None:
    if TEMP_DIR.exists() and TEMP_DIR.is_dir():
        shutil.rmtree(TEMP_DIR)
