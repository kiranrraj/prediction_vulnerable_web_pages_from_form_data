# scripts/threshold_optimizer.py
import numpy as np
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    confusion_matrix,
)


def scan_thresholds(
    y_true,
    probs,
    metric="f1",
    thresholds=None,
):
    """
    Finds best threshold for given metric on probabilities.
    metric: "f1" | "precision" | "recall" | "accuracy"
    """
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs).astype(float)

    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 19)

    best = {
        "threshold": 0.5,
        "metric": -1.0,
        "accuracy": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "cm": None,
    }

    for t in thresholds:
        preds = (probs >= t).astype(int)

        acc = accuracy_score(y_true, preds)
        prec = precision_score(y_true, preds, zero_division=0)
        rec = recall_score(y_true, preds, zero_division=0)
        f1 = f1_score(y_true, preds, zero_division=0)
        cm = confusion_matrix(y_true, preds)

        if metric == "f1":
            score = f1
        elif metric == "precision":
            score = prec
        elif metric == "recall":
            score = rec
        elif metric == "accuracy":
            score = acc
        else:
            raise ValueError("metric must be one of: f1, precision, recall, accuracy")

        if score > best["metric"]:
            best = {
                "threshold": float(t),
                "metric": float(score),
                "accuracy": float(acc),
                "precision": float(prec),
                "recall": float(rec),
                "f1": float(f1),
                "cm": cm,
            }

    return best


def pick_operating_point_high_recall(
    y_true,
    probs,
    min_recall=0.95,
    thresholds=None,
):
    """
    Useful for security: choose the threshold that achieves at least min_recall
    while maximizing precision among those thresholds.
    """
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs).astype(float)

    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 99)

    best = None
    for t in thresholds:
        preds = (probs >= t).astype(int)
        rec = recall_score(y_true, preds, zero_division=0)
        if rec < min_recall:
            continue

        prec = precision_score(y_true, preds, zero_division=0)
        f1 = f1_score(y_true, preds, zero_division=0)
        acc = accuracy_score(y_true, preds)

        row = {
            "threshold": float(t),
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "cm": confusion_matrix(y_true, preds),
        }

        if best is None or row["precision"] > best["precision"]:
            best = row

    return best
