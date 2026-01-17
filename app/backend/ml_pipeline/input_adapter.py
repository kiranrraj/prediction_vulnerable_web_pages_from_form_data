# app/backend/ml_pipeline/input_adapter.py
from __future__ import annotations
from typing import Any, Dict
import pandas as pd

try:
    from .hybrid_research_core import NUMERICAL_FEATURES  # type: ignore
except Exception:
    NUMERICAL_FEATURES = []


def build_single_row(text: str) -> pd.DataFrame:
    """
    Build a single-row DataFrame that matches training schema:
      - raw_text, semantic_text
      - NUMERICAL_FEATURES (filled with 0 if you don't compute them at inference)
    This mirrors your evaluator's "ensure_required_columns" approach.
    """
    row: Dict[str, Any] = {
        "raw_text": str(text or ""),
        "semantic_text": str(text or ""),
    }

    for f in NUMERICAL_FEATURES:
        row[f] = 0

    return pd.DataFrame([row])
