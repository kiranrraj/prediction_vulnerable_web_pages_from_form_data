# app/backend/api/v1/status.py
from __future__ import annotations
from datetime import datetime, timezone
import json
import os
from fastapi import APIRouter
import joblib
from ml_pipeline.config import PROCESSED_ROOT
from db.database import get_db

DEFAULT_MODEL_NAME = os.getenv("DEFAULT_MODEL_NAME", "binary_vuln_model")
router = APIRouter(prefix="", tags=["Status"])


async def _check_db() -> str:
    try:
        db = get_db()
        await db.command("ping")
        return "OK"
    except Exception as e:
        return f"ERROR ({e.__class__.__name__})"


def _model_file_path(model_name: str):
    return PROCESSED_ROOT / "models" / f"{model_name}.joblib"


def _check_model():
    model_file = _model_file_path(DEFAULT_MODEL_NAME)

    if not model_file.exists():
        return {
            "mlStatus": "NOT_LOADED",
            "lastModelLoad": None,
            "modelVersion": None,
            "modelName": DEFAULT_MODEL_NAME,
        }

    loaded = False
    try:
        _ = joblib.load(model_file)
        loaded = True
    except Exception:
        loaded = False

    meta_path = PROCESSED_ROOT / "training_meta.json"
    trained_at = None
    algorithm = None

    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            trained_at = meta.get("trainedAt")
            algorithm = meta.get("algorithm")
        except Exception:
            pass

    if not trained_at:
        trained_at = datetime.fromtimestamp(
            model_file.stat().st_mtime, tz=timezone.utc
        ).isoformat()

    if not algorithm:
        algorithm = "Unknown"

    return {
        "mlStatus": "OK" if loaded else "BROKEN",
        "modelVersion": algorithm,
        "lastModelLoad": trained_at,
        "modelName": DEFAULT_MODEL_NAME,
    }


@router.get("/status")
async def status():
    model_info = _check_model()
    db_status = await _check_db()

    return {
        "status": "ok",
        "serverTime": datetime.now(timezone.utc).isoformat(),
        "dbStatus": db_status,
        **model_info,
    }
