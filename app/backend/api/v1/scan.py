# app/backend/api/v1/scan.py
from __future__ import annotations
from typing import Annotated, Optional, Literal
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException, status, Query
from pydantic import BaseModel, Field
from authentication.deps import get_current_user
from authentication.auth import TokenData
from ml_pipeline.inference_service import scan_text, ScanResult
from ml_pipeline.model_registry import list_models, scan_saved_models, get_model_by_id

router = APIRouter(prefix="/scan", tags=["Scan"])
EvalDomain = Literal["frontend", "backend"]


class ModelInfo(BaseModel):
    name: str
    algorithm: str
    trainedAt: str | float | None = None
    scope: str | None = None  # frontend/backend


class ScanRequest(BaseModel):
    content: str = Field(..., description="Code or form HTML to analyze")
    filename: str | None = Field(None, description="Optional filename")
    model_name: str = Field(..., description="Selected ML model id/name")
    domain: Optional[EvalDomain] = Field(None, description="frontend or backend")


class Finding(BaseModel):
    severity: str
    type: str
    message: str
    line: int | None = None


class ScanSummary(BaseModel):
    total: int
    high: int
    medium: int
    low: int


class ScanReport(BaseModel):
    status: str
    findings: list[Finding]
    summary: ScanSummary
    error: str | None = None
    inputMeta: dict | None = None
    modelVersion: str | None = None
    trainedAt: str | None = None
    algorithm: str | None = None
    scope: str | None = None
    score: float | None = None
    generatedAt: str | None = None


@router.get("/models", response_model=list[ModelInfo])
async def list_models_api(
    current_user: Annotated[TokenData, Depends(get_current_user)],
    scope: Optional[EvalDomain] = Query(
        None, description="Filter models by scope=frontend|backend"
    ),
    refresh: bool = Query(
        False, description="If true, rescans saved_models folders before returning."
    ),
):
    if refresh:
        scan_saved_models()

    ms = list_models(scope=scope)

    out: list[ModelInfo] = []
    for m in ms:
        out.append(
            ModelInfo(
                name=m.get("name") or m.get("id"),
                algorithm=m.get("algorithm") or "Unknown",
                trainedAt=m.get("trainedAt"),
                scope=m.get("scope"),
            )
        )
    return out


@router.post("/", response_model=ScanReport)
async def run_scan(
    payload: ScanRequest,
    current_user: Annotated[TokenData, Depends(get_current_user)],
):
    text = (payload.content or "").strip()
    if not text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Content must not be empty.",
        )

    # Validate model exists in registry
    m = get_model_by_id(payload.model_name)
    if not m:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"ML Model '{payload.model_name}' not found. Click refresh or train it.",
        )

    try:
        res: ScanResult = scan_text(
            text,
            model_name=payload.model_name,
            domain=payload.domain,
        )

    except RuntimeError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference service failed: {e}",
        )

    findings: list[Finding] = []

    if res["vulnerable"]:
        if res["score"] >= 0.7:
            severity = "high"
            msg = f"High risk: Model predicts vulnerability (score={res['score']:.2f})."
        elif res["score"] >= 0.5:
            severity = "medium"
            msg = f"Medium risk: Model predicts potential vulnerability (score={res['score']:.2f})."
        else:
            severity = "low"
            msg = f"Low risk: Model predicts vulnerability (score={res['score']:.2f})."

        findings.append(
            Finding(
                severity=severity,
                type="ML Vulnerability Prediction",
                message=msg,
                line=None,
            )
        )
    else:
        findings.append(
            Finding(
                severity="low",
                type="Security Confidence",
                message=f"Model predicts this snippet is secure (score={res['score']:.2f}).",
                line=None,
            )
        )

    summary = ScanSummary(
        total=len(findings),
        high=sum(1 for f in findings if f.severity == "high"),
        medium=sum(1 for f in findings if f.severity == "medium"),
        low=sum(1 for f in findings if f.severity == "low"),
    )
    meta = res.get("modelMeta") or {}
    return ScanReport(
        status="ok",
        findings=findings,
        summary=summary,
        inputMeta={
            "source": "file" if payload.filename else "text",
            "filename": payload.filename,
            "domain": payload.domain,
        },
        modelVersion=res["modelVersion"],
        trainedAt=meta.get("trainedAt"),
        algorithm=meta.get("algorithm"),
        scope=meta.get("scope"),
        score=res["score"],
        generatedAt=datetime.now(timezone.utc).isoformat(),
    )
