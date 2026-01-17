# app/backend/api/v1/admin_pipeline.py
from __future__ import annotations
import json
from fastapi import APIRouter, Depends, HTTPException, status
from jose import JWTError
from authentication.auth import oauth2_scheme, decode_access_token, TokenData
from ml_pipeline.config import PROCESSED_ROOT
from ml_pipeline.train_binary_model import train_and_save

router = APIRouter(
    prefix="/admin/pipeline",
    tags=["Admin Pipeline"],
)


# AUTH
async def get_current_admin(token: str = Depends(oauth2_scheme)) -> TokenData:
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication token",
        )

    try:
        _, token_data = decode_access_token(token)
    except JWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
        )

    if token_data.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin privileges required",
        )

    return token_data


# MODEL METADATA
@router.get("/model")
async def get_current_model(_: TokenData = Depends(get_current_admin)):
    """
    Returns metadata of the currently trained backend model
    (read from training_meta.json).
    """
    meta_path = PROCESSED_ROOT / "training_meta.json"

    if not meta_path.exists():
        return {
            "trained": False,
            "algorithm": None,
            "trainedAt": None,
            "datasets": [],
        }

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Failed to read training metadata",
        )

    return {
        "trained": True,
        "algorithm": meta.get("algorithm"),
        "trainedAt": meta.get("trainedAt"),
        "datasets": meta.get("datasets", []),
    }


# MODEL RE-RUN
# @router.post("/rerun")
# async def rerun_model(_: TokenData = Depends(get_current_admin)):
#     try:
#         train_and_save()
#     except Exception as e:
#         raise HTTPException(
#             status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
#             detail=f"Model retraining failed: {e}",
#         )

#     meta_path = PROCESSED_ROOT / "training_meta.json"
#     meta = (
#         json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
#     )

#     return {
#         "status": "ok",
#         "message": "Model retrained successfully using existing configuration.",
#         "algorithm": meta.get("algorithm"),
#         "trainedAt": meta.get("trainedAt"),
#     }
