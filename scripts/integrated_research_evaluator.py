# scripts/integrated_research_evaluator.py
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import time
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc,
    precision_recall_curve,
    confusion_matrix,
)
from hybrid_research_core import NUMERICAL_FEATURES

# CONFIGURATION
ROOT_PATH = Path(r"D:\mca_main_projects")
DATA_FOLDER = ROOT_PATH / "datasets"
MODEL_FOLDER = ROOT_PATH / "saved_models"
ASSETS_FOLDER = ROOT_PATH / "FINAL_PROJECT_ASSETS"
TEST_FILE = DATA_FOLDER / "consolidated" / "real_world_test_expanded.csv"

DOMAINS = ["frontend", "backend"]
ALGO_FILES = {
    "Logistic Regression": "logistic_regression_model.joblib",
    "Random Forest": "random_forest_model.joblib",
    "XGBoost": "xgboost_model.joblib",
}

ASSETS_FOLDER.mkdir(parents=True, exist_ok=True)
plt.rcParams.update(
    {"font.size": 12, "axes.labelweight": "bold", "figure.titlesize": 15}
)


# SANITIZATION
def sanitize_X(X: pd.DataFrame) -> pd.DataFrame:
    """
    Make X safe for sklearn pipelines that include text vectorizers.
    Fixes: ValueError: np.nan is an invalid document.
    """
    if not isinstance(X, pd.DataFrame):
        return X

    X = X.copy()

    # Ensure text columns exist and are clean strings
    for c in ["raw_text", "semantic_text"]:
        if c in X.columns:
            X[c] = X[c].fillna("").astype(str)

    # Ensure numeric columns are numeric and NaN-free
    for c in NUMERICAL_FEATURES:
        if c in X.columns:
            X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0)

    # Any other object columns: also make safe
    obj_cols = X.select_dtypes(include=["object"]).columns
    for c in obj_cols:
        X[c] = X[c].fillna("").astype(str)

    return X


def safe_predict_proba(model, X):
    X = sanitize_X(X)

    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
        return scores
    preds = model.predict(X)
    return preds.astype(float)


def ensure_required_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Evaluator expects: raw_text, semantic_text, label + NUMERICAL_FEATURES.
    - Fill NaNs in text fields with empty string (vectorizers cannot handle NaN).
    - Fill NaNs in numeric features with 0.
    """
    required_cols = ["raw_text", "semantic_text", "label"] + NUMERICAL_FEATURES

    # validate existence
    for c in ["raw_text", "semantic_text", "label"]:
        if c not in df.columns:
            raise ValueError(f"Test file missing required column: {c}")

    # fix NaNs + enforce correct types
    df["raw_text"] = df["raw_text"].fillna("").astype(str)
    df["semantic_text"] = df["semantic_text"].fillna("").astype(str)

    # label should never be NaN
    df["label"] = df["label"].fillna(0).astype(int)

    # numeric features: fill missing columns and NaNs
    for c in NUMERICAL_FEATURES:
        if c not in df.columns:
            df[c] = 0
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

    # return clean slice
    return df[required_cols].copy()


def domain_filter(df: pd.DataFrame, domain: str) -> pd.DataFrame:
    """
    If you later add a 'domain' column in test file, we filter.
    Otherwise, we infer frontend rows by presence of <form>/<input>/<script> etc.
    """
    if "domain" in df.columns:
        return df[df["domain"].astype(str).str.lower() == domain].copy()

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
    if domain == "frontend":
        return df[is_front].copy()
    return df[~is_front].copy()


# LOAD TEST DATA
print(f"Loading test file: {TEST_FILE} ...")
df_all_raw = pd.read_csv(TEST_FILE)

print("\n[DEBUG] NaN counts in raw test file (top 30 non-zero):")
nan_counts = df_all_raw.isna().sum()
nan_counts = nan_counts[nan_counts > 0].sort_values(ascending=False)
if len(nan_counts) == 0:
    print("No NaNs found in raw CSV.")
else:
    print(nan_counts.head(30).to_string())

# Force required columns + sanitize
df_all = ensure_required_columns(df_all_raw)

#  DEBUG: confirm after cleaning
print("\n[DEBUG] NaN counts AFTER ensure_required_columns (should be 0):")
nan_counts2 = df_all.isna().sum()
nan_counts2 = nan_counts2[nan_counts2 > 0].sort_values(ascending=False)
if len(nan_counts2) == 0:
    print(" No NaNs remain in evaluation dataframe.")
else:
    print(" Still has NaNs:")
    print(nan_counts2.head(30).to_string())

print(f"\nLoaded {len(df_all):,} samples.")


# EVALUATION
all_domain_stats = []

for domain in DOMAINS:
    domain_dir = ASSETS_FOLDER / domain
    domain_dir.mkdir(parents=True, exist_ok=True)

    df = domain_filter(df_all, domain)
    if len(df) < 50:
        print(
            f"[WARNING] Domain '{domain}' has too few test samples ({len(df)}). Skipping domain evaluation."
        )
        continue

    y_true = df["label"].astype(int).values
    X = df.drop("label", axis=1)

    # final safety: sanitize X before any model run
    X = sanitize_X(X)

    print(f"\n--- Domain: {domain} ---")
    print(
        f"Samples: {len(df):,} | Class balance: {pd.Series(y_true).value_counts().to_dict()}"
    )

    stats_list = []

    # ROC / PR figures per domain
    plt.figure(1, figsize=(10, 8))
    plt.figure(2, figsize=(10, 8))

    for model_name, file_name in ALGO_FILES.items():
        model_path = MODEL_FOLDER / domain / f"{domain}_{file_name}"
        if not model_path.exists():
            print(
                f"Skipping {domain}::{model_name}: model file not found -> {model_path}"
            )
            continue

        print(f"Analyzing {domain}::{model_name} ...")
        model = joblib.load(model_path)

        start_time = time.time()
        probs = safe_predict_proba(model, X)
        preds = (probs >= 0.5).astype(int)
        latency = (time.time() - start_time) / len(df)

        acc = accuracy_score(y_true, preds)
        prec = precision_score(y_true, preds, zero_division=0)
        rec = recall_score(y_true, preds, zero_division=0)
        f1 = f1_score(y_true, preds, zero_division=0)

        fpr, tpr, _ = roc_curve(y_true, probs)
        roc_auc = auc(fpr, tpr)

        pr_precision, pr_recall, _ = precision_recall_curve(y_true, probs)
        ap = auc(pr_recall, pr_precision)

        # Confusion matrix
        cm = confusion_matrix(y_true, preds)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Purples", cbar=False)
        plt.title(f"Confusion Matrix: {domain} | {model_name}")
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.tight_layout()
        plt.savefig(
            domain_dir
            / f"conf_matrix_{domain}_{model_name.lower().replace(' ', '_')}.png"
        )
        plt.close()

        # ROC curve add
        plt.figure(1)
        plt.plot(fpr, tpr, lw=2, label=f"{model_name} (AUC={roc_auc:.3f})")

        # PR curve add
        plt.figure(2)
        plt.plot(pr_recall, pr_precision, lw=2, label=f"{model_name} (AP={ap:.3f})")

        row = {
            "Domain": domain,
            "Algorithm": model_name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1_Score": f1,
            "ROC_AUC": roc_auc,
            "AvgPrecision_AP": ap,
            "Latency_per_Sample": latency,
            "Model_Path": str(model_path),
        }
        stats_list.append(row)
        all_domain_stats.append(row)

    # finalize domain ROC
    plt.figure(1)
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.title(f"ROC Curve: {domain} models")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(domain_dir / f"roc_{domain}.png")
    plt.close()

    # finalize domain PR
    plt.figure(2)
    plt.title(f"Precision-Recall Curve: {domain} models")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(domain_dir / f"pr_{domain}.png")
    plt.close()

    # domain CSV
    stats_df = pd.DataFrame(stats_list)
    stats_df.to_csv(domain_dir / f"final_model_statistics_{domain}.csv", index=False)

# combined CSV
combined_df = pd.DataFrame(all_domain_stats)
combined_df.to_csv(
    ASSETS_FOLDER / "final_model_statistics_all_domains.csv", index=False
)

print("\n" + "=" * 80)
print("FINAL PROJECT PERFORMANCE SUMMARY (FRONTEND + BACKEND)")
print("=" * 80)
if len(combined_df) == 0:
    print("No models were evaluated (missing .joblib files).")
else:
    print(
        combined_df.sort_values(
            ["Domain", "F1_Score"], ascending=[True, False]
        ).to_string(
            index=False,
            formatters={
                "Accuracy": "{:,.2%}".format,
                "Precision": "{:,.2%}".format,
                "Recall": "{:,.2%}".format,
                "F1_Score": "{:,.2%}".format,
                "ROC_AUC": "{:,.4f}".format,
                "AvgPrecision_AP": "{:,.4f}".format,
                "Latency_per_Sample": "{:,.6f}s".format,
            },
        )
    )
print("=" * 80)
print(f"All graphics + CSV saved to: {ASSETS_FOLDER}")
