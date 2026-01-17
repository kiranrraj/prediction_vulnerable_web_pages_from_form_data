# app\backend\api\v1\admin_models.py
from fastapi import APIRouter, Depends, HTTPException
from authentication.deps import require_admin
from ml_pipeline.model_registry import load_models, scan_saved_models
from ml_pipeline.train_binary_model import train_and_save
from ml_pipeline.training_metrics import load_summary_metrics, normalize_algo_name

router = APIRouter(prefix="/admin/models", tags=["Admin Models"])


@router.get("")
@router.get("/")
def list_models(_: dict = Depends(require_admin)):
    models = load_models()
    summary_frontend = load_summary_metrics("frontend")
    summary_backend = load_summary_metrics("backend")

    out = []
    for m in models:
        scope = (m.get("scope") or "").lower()
        algo = m.get("algorithm") or "Unknown"
        algo_key = normalize_algo_name(algo)

        summary = {}
        if scope == "frontend":
            summary = summary_frontend.get(algo_key, {})
        elif scope == "backend":
            summary = summary_backend.get(algo_key, {})

        out.append(
            {
                "id": m.get("id") or m.get("name"),
                "modelVersion": m.get("name") or m.get("id"),
                "algorithm": algo,
                "trainedAt": m.get("trainedAt"),
                "scope": scope or None,
                "datasets": m.get("datasets") or [],
                "metrics": {
                    "accuracy": summary.get("accuracy"),
                    "precision": summary.get("precision"),
                    "recall": summary.get("recall"),
                    "f1": summary.get("f1"),
                },
                "auc": summary.get("auc"),
                "timeMins": summary.get("time_mins"),
            }
        )
    return {"models": out, "count": len(out)}


# @router.post("/{model_id}/rerun")
# def rerun_model(model_id: str, _: dict = Depends(require_admin)):
#     try:
#         train_and_save()
#         scan_saved_models()
#         return {"status": "ok", "message": f"Model '{model_id}' retrained"}
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))
