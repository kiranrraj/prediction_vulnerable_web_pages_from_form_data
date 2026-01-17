# scripts/label_validation.py
import pandas as pd
import numpy as np
import re
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT_PATH = Path(r"D:\mca_main_projects")
TEST_FILE = ROOT_PATH / "datasets" / "consolidated" / "real_world_test_expanded.csv"

FRONT_PATTERNS = [
    "<script",
    "<form",
    "<input",
    "<textarea",
    "<select",
    "onerror",
    "onclick",
    "innerhtml",
    "document.write",
]

BACK_RISK_KEYWORDS = [
    "statement",
    "executequery",
    "exec",
    "runtime.getruntime",
    "processbuilder",
    "select * from",
    "where",
    "concat",
    "password",
    "token",
    "auth",
    "deserialize",
    "objectinputstream",
]


def pattern_count(text: str, patterns):
    t = str(text).lower()
    return sum(1 for p in patterns if p in t)


def main():
    print(f"Loading: {TEST_FILE}")
    df = pd.read_csv(TEST_FILE)

    # Basic cleaning
    for c in ["raw_text", "semantic_text"]:
        if c in df.columns:
            df[c] = df[c].fillna("").astype(str)
    df["label"] = df["label"].fillna(0).astype(int)

    print("\n=== Overall Label Distribution ===")
    print(df["label"].value_counts().to_dict())

    if "domain" in df.columns:
        print("\n=== Label Distribution by Domain ===")
        print(df.groupby("domain")["label"].value_counts().unstack(fill_value=0))

    # If no domain, infer like your evaluator
    if "domain" not in df.columns:
        txt = df["raw_text"].astype(str).str.lower()
        is_front = (
            txt.str.contains("<form", na=False)
            | txt.str.contains("<input", na=False)
            | txt.str.contains("<textarea", na=False)
            | txt.str.contains("<select", na=False)
            | txt.str.contains("<script", na=False)
            | txt.str.contains("onerror", na=False)
            | txt.str.contains("onclick", na=False)
        )
        df["domain"] = np.where(is_front, "frontend", "backend")

    print("\n=== Heuristic sanity checks ===")

    for domain in ["frontend", "backend"]:
        d = df[df["domain"] == domain].copy()
        if len(d) < 50:
            print(f"[SKIP] {domain}: too few samples")
            continue

        vuln = d[d["label"] == 1]
        safe = d[d["label"] == 0]

        if domain == "frontend":
            v_score = (
                vuln["raw_text"]
                .apply(lambda x: pattern_count(x, FRONT_PATTERNS))
                .mean()
                if len(vuln)
                else 0
            )
            s_score = (
                safe["raw_text"]
                .apply(lambda x: pattern_count(x, FRONT_PATTERNS))
                .mean()
                if len(safe)
                else 0
            )
            print(
                f"\n[frontend] avg frontend-pattern-count: label1={v_score:.3f} vs label0={s_score:.3f}"
            )
            if v_score < s_score:
                print(
                    "  Warning: label=1 seems LESS frontend-like than label=0. Possible label mismatch or noisy data."
                )

        if domain == "backend":
            v_score = (
                vuln["raw_text"]
                .apply(lambda x: pattern_count(x, BACK_RISK_KEYWORDS))
                .mean()
                if len(vuln)
                else 0
            )
            s_score = (
                safe["raw_text"]
                .apply(lambda x: pattern_count(x, BACK_RISK_KEYWORDS))
                .mean()
                if len(safe)
                else 0
            )
            print(
                f"\n[backend] avg backend-risk-keyword-count: label1={v_score:.3f} vs label0={s_score:.3f}"
            )
            if v_score < s_score:
                print(
                    "  Warning: label=1 seems LESS risky than label=0. Possible label mismatch or noisy data."
                )

    print("\n=== Quick AUC sanity check (tiny baseline on test file itself) ===")
    # This is not for accuracy; it’s a label sanity signal.
    for domain in ["frontend", "backend"]:
        d = df[df["domain"] == domain].copy()
        if len(d) < 100:
            print(f"[SKIP] {domain}: too few samples for AUC sanity check")
            continue

        # Very simple features: semantic_text length + raw_text length
        d["len_raw"] = d["raw_text"].str.len()
        d["len_sem"] = d["semantic_text"].str.len()
        X = d[["len_raw", "len_sem"]]
        y = d["label"].astype(int)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, stratify=y, random_state=42
        )

        clf = LogisticRegression(max_iter=1000)
        clf.fit(X_train, y_train)
        probs = clf.predict_proba(X_test)[:, 1]

        auc_val = roc_auc_score(y_test, probs)
        print(f"{domain}: AUC={auc_val:.3f}")
        if auc_val < 0.45:
            print(
                "  Very low AUC. If many models also show AUC<0.5, labels may be flipped or features are non-informative."
            )
        elif auc_val > 0.55:
            print(
                "  AUC looks reasonable for a weak baseline (labels likely consistent)."
            )

    print("\nDone.")


if __name__ == "__main__":
    main()
