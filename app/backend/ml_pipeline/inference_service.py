# app\backend\ml_pipeline\inference_service.py
from __future__ import annotations

import os
import json
import joblib
import threading
import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

from .config import PROJECT_ROOT
from .feature_builder import build_features_from_text
from .model_registry import resolve_model_metadata

# Cache for loaded models
_model_lock = threading.Lock()
_model_cache: Dict[str, Any] = {}
_default_model_name = "binary_vuln_model"


class ScanResult(TypedDict):
    vulnerable: bool
    score: float
    label: int
    modelVersion: str
    modelMeta: Dict[str, Any] | None


def _saved_models_root() -> Path:
    return PROJECT_ROOT / "saved_models"


# Tries domain folder first (frontend/backend), then fallback to root.
def _model_path(model_name: str, domain: Optional[str] = None) -> Path:
    base = _saved_models_root()

    if domain:
        p = base / domain / f"{model_name}.joblib"
        if p.exists():
            return p

    # if someone saved it directly in saved_models/
    return base / f"{model_name}.joblib"


def _load_model(model_name: str, domain: Optional[str] = None):
    key = f"{domain or 'any'}::{model_name}"
    if key in _model_cache:
        return _model_cache[key]

    with _model_lock:
        if key not in _model_cache:
            path = _model_path(model_name, domain)
            if not path.exists():
                raise RuntimeError(f"Model file not found: {path}")
            try:
                _model_cache[key] = joblib.load(path)
            except ModuleNotFoundError as e:
                missing = str(e).replace("No module named ", "").strip("'").strip('"')
                raise RuntimeError(
                    f"This selected model requires '{missing}' but it is not installed in your backend environment. "
                    f"Install it (pip install {missing}) OR select a non-{missing.upper()} model."
                ) from e

    return _model_cache[key]


# Try text-only shape.
# If it raises 'Expected 2D array', build a 2D dataframe features row and retry
def _predict_with_best_input_shape(model: Any, text: str) -> tuple[int, float]:

    # Attempt 1: text-only
    try:
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba([text])[0]
            label_int = int(np.argmax(probs))
            score = float(probs[1]) if len(probs) > 1 else float(probs[0])
            return label_int, score
        else:
            label_int = int(model.predict([text])[0])
            score = 1.0 if label_int == 1 else 0.0
            return label_int, score
    except ValueError as e:
        msg = str(e).lower()
        if "expected 2d array" not in msg and "2d array" not in msg:
            raise

    # Attempt 2: hybrid-style dataframe (2D)
    X = build_features_from_text(text)

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        label_int = int(np.argmax(probs))
        score = float(probs[1]) if len(probs) > 1 else float(probs[0])
        return label_int, score

    label_int = int(model.predict(X)[0])
    score = 1.0 if label_int == 1 else 0.0
    return label_int, score


def scan_text(
    text: str, model_name: str = _default_model_name, domain: Optional[str] = None
) -> ScanResult:

    model = _load_model(model_name, domain=domain)
    label_int, score = _predict_with_best_input_shape(model, text)
    meta = resolve_model_metadata(model_name)

    return ScanResult(
        vulnerable=bool(label_int == 1),
        score=float(score),
        label=int(label_int),
        modelVersion=model_name,
        modelMeta=meta,
    )


# Lists .joblib files from saved_models/frontend or saved_models/backend.
def list_available_models(
    scope: Optional[str] = None, refresh: bool = False
) -> List[Dict[str, Any]]:
    base = _saved_models_root()
    if not base.exists():
        return []

    scopes = []
    if scope:
        scopes = [scope]
    else:
        scopes = ["frontend", "backend"]

    results: List[Dict[str, Any]] = []

    for sc in scopes:
        folder = base / sc
        if not folder.exists():
            continue

        for f in folder.glob("*.joblib"):
            stat = f.stat()
            results.append(
                {
                    "name": f.stem,
                    "algorithm": "Unknown",
                    "trainedAt": stat.st_mtime * 1000,
                    "scope": sc,
                }
            )

    # newest first
    results.sort(key=lambda x: x.get("trainedAt") or 0, reverse=True)
    return results
