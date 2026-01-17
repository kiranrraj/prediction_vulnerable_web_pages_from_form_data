# consolidation/modules/utils.py
from __future__ import annotations
from pathlib import Path
import pandas as pd


def safe_read_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    return pd.read_csv(path, encoding="utf-8", engine="python", on_bad_lines="skip")


# Convert common label/safety representations to 0/1. Returns None if unknown.
def coerce_label(val) -> int | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return 1 if val else 0

    s = str(val).strip().lower()

    # Positive / vulnerable
    if s in {
        "1",
        "true",
        "vuln",
        "vulnerable",
        "yes",
        "y",
        "malicious",
        "unsafe",
        "insecure",
        "not_safe",
        "bad",
        "buggy",
    }:
        return 1

    # Negative / safe
    if s in {
        "0",
        "false",
        "safe",
        "secure",
        "no",
        "n",
        "benign",
        "clean",
        "fixed",
        "patched",
        "good",
    }:
        return 0

    return None
