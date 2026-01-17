# app\backend\ml_pipeline\training_metrics.py
from __future__ import annotations
from pathlib import Path
from typing import Dict, Any
import csv
from .config import PROJECT_ROOT


def _summary_csv_path(scope: str) -> Path:
    scope = (scope or "").lower().strip()
    return (
        PROJECT_ROOT
        / "final_report_graphics"
        / scope
        / f"final_research_summary_{scope}.csv"
    )


def load_summary_metrics(scope: str) -> Dict[str, Dict[str, Any]]:
    path = _summary_csv_path(scope)
    if not path.exists():
        return {}

    out: Dict[str, Dict[str, Any]] = {}

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            model = (row.get("Model") or "").strip().lower()
            if not model:
                continue

            def fnum(k: str):
                v = row.get(k)
                try:
                    return float(v) if v is not None and v != "" else None
                except Exception:
                    return None

            out[model] = {
                "accuracy": fnum("Accuracy"),
                "precision": fnum("Precision"),
                "recall": fnum("Recall"),
                "f1": fnum("F1_Score"),
                "auc": fnum("AUC"),
                "time_mins": fnum("Time_Mins"),
            }

    return out


def normalize_algo_name(name: str) -> str:
    """
    model_registry has algorithm like "XGBoost", "Random Forest", "Logistic Regression"
    CSV has "XGBoost", "Random_Forest", "Logistic_Regression"
    We normalize both to comparable keys: xgboost, random_forest, logistic_regression
    """
    s = (name or "").strip().lower()
    s = s.replace(" ", "_")
    s = s.replace("-", "_")
    return s
