# app/backend/ml_pipeline/model_registry.py
from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
import json
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(r"D:/mca_main_projects")
BASE_MODELS_DIR = PROJECT_ROOT / "saved_models"
REGISTRY_PATH = PROJECT_ROOT / "app" / "backend" / "data" / "model_registry.json"
REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)


def infer_algorithm(name: str) -> str:
    lname = name.lower()
    if "logistic" in lname:
        return "Logistic Regression"
    if "random_forest" in lname:
        return "Random Forest"
    if "xgboost" in lname or "xgb" in lname:
        return "XGBoost"
    if "lightgbm" in lname or "lgbm" in lname:
        return "LightGBM"
    if "catboost" in lname:
        return "CatBoost"
    if "svm" in lname:
        return "Linear SVM"
    return "Unknown"


def scan_saved_models() -> List[Dict[str, Any]]:
    models: List[Dict[str, Any]] = []

    for scope in ("frontend", "backend"):
        scope_dir = BASE_MODELS_DIR / scope
        if not scope_dir.exists():
            continue

        for model_file in scope_dir.glob("*.joblib"):
            stat = model_file.stat()
            models.append(
                {
                    "id": model_file.stem,  # used by dropdown
                    "name": model_file.stem,
                    "scope": scope,  # frontend/backend
                    "filename": model_file.name,
                    "path": str(model_file),
                    "algorithm": infer_algorithm(model_file.name),
                    "size_kb": round(stat.st_size / 1024, 2),
                    "trainedAt": datetime.fromtimestamp(
                        stat.st_mtime, tz=timezone.utc
                    ).isoformat(),
                }
            )

    models.sort(key=lambda m: m.get("trainedAt") or "", reverse=True)
    REGISTRY_PATH.write_text(json.dumps(models, indent=2), encoding="utf-8")
    return models


def load_models() -> List[Dict[str, Any]]:
    if not REGISTRY_PATH.exists():
        return scan_saved_models()
    try:
        return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    except Exception:
        return scan_saved_models()


# Returns models for dropdown.
def list_models(scope: Optional[str] = None) -> List[Dict[str, Any]]:
    models = load_models()
    if scope:
        s = scope.strip().lower()
        models = [m for m in models if str(m.get("scope", "")).lower() == s]
    return models


def get_model_by_id(model_id: str) -> Optional[Dict[str, Any]]:
    mid = (model_id or "").strip()
    if not mid:
        return None
    for m in load_models():
        if m.get("id") == mid or m.get("name") == mid:
            return m
    return None


# Adds/updates a single model entry into model_registry.json.
def register_model(
    *,
    model_path: Path,
    scope: str,
    model_id: Optional[str] = None,
    algorithm: Optional[str] = None,
) -> Dict[str, Any]:
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    stat = model_path.stat()
    entry = {
        "id": model_id or model_path.stem,
        "name": model_id or model_path.stem,
        "scope": scope.strip().lower(),
        "filename": model_path.name,
        "path": str(model_path),
        "algorithm": algorithm or infer_algorithm(model_path.name),
        "size_kb": round(stat.st_size / 1024, 2),
        "trainedAt": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
    }

    models = load_models()
    models = [m for m in models if m.get("id") != entry["id"]]
    models.append(entry)
    models.sort(key=lambda m: m.get("trainedAt") or "", reverse=True)

    REGISTRY_PATH.write_text(json.dumps(models, indent=2), encoding="utf-8")
    return entry


def resolve_model_metadata(model_id_or_name: str) -> Optional[Dict[str, Any]]:
    """
    Returns registry metadata for a model chosen in UI.
    Uses model_registry.json (scan_saved_models / load_models).
    """
    m = get_model_by_id(model_id_or_name)
    if not m:
        return None

    return {
        "id": m.get("id"),
        "name": m.get("name"),
        "scope": m.get("scope"),
        "algorithm": m.get("algorithm"),
        "trainedAt": m.get("trainedAt"),
        "path": m.get("path"),
        "filename": m.get("filename"),
        "size_kb": m.get("size_kb"),
    }
