from __future__ import annotations
from typing import Dict, Any
import re
import pandas as pd

# IMPORTANT:
# Put your uploaded hybrid_research_core.py inside:
# app/backend/ml_pipeline/hybrid_research_core.py
from .hybrid_research_core import NUMERICAL_FEATURES


_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def _strip_html(text: str) -> str:
    t = _TAG_RE.sub(" ", text or "")
    t = _WS_RE.sub(" ", t).strip()
    return t


def _basic_semantic(text: str) -> str:
    # Minimal semantic representation, safe and fast.
    # (You can replace later with your real semantic builder.)
    return _strip_html(text).lower()


def build_features_from_text(text: str) -> pd.DataFrame:
    """
    Convert a raw text/code/html snippet into the exact 2D input structure
    expected by your trained 'hybrid' pipelines:
      raw_text, semantic_text, + NUMERICAL_FEATURES

    We default numeric features to 0 (safe fallback).
    """
    raw = (text or "").strip()
    semantic = _basic_semantic(raw)

    row: Dict[str, Any] = {
        "raw_text": raw,
        "semantic_text": semantic,
    }

    # Fill required numeric features with zeros if you don't compute them yet.
    for c in NUMERICAL_FEATURES:
        row[c] = 0

    return pd.DataFrame([row])
