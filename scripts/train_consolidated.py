import argparse
import gc
import time
from pathlib import Path
from datetime import datetime
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_curve,
    auc,
    confusion_matrix,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False

from hybrid_research_core import build_custom_hybrid_pipeline, NUMERICAL_FEATURES

# PATHS
ROOT_PATH = Path(r"D:\mca_main_projects")
DATASETS_PROCESSED = ROOT_PATH / "datasets" / "processed"
DEFAULT_FRONTEND_MASTER = DATASETS_PROCESSED / "master_frontend.csv"
DEFAULT_BACKEND_MASTER = DATASETS_PROCESSED / "master_backend.csv"
DEFAULT_SINGLE_MASTER = DATASETS_PROCESSED / "master_dataset_5M.cs"
MODEL_FOLDER = ROOT_PATH / "saved_models"
GRAPH_FOLDER = ROOT_PATH / "final_report_graphics"
RANDOM_STATE = 42

for folder in [MODEL_FOLDER, GRAPH_FOLDER]:
    folder.mkdir(parents=True, exist_ok=True)


# LOGGING
def log_research(message, log_file: Path):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    msg = f"[{ts}] {message}"
    print(msg)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


# ARGUMENTS
## Sample usage: --domain frontend --model rf --rows 2000000 --test-size 0.2
def parse_args():
    p = argparse.ArgumentParser("Train hybrid models (5-model suite)")
    p.add_argument(
        "--domain", choices=["frontend", "backend", "mixed"], default="frontend"
    )
    p.add_argument(
        "--model",
        choices=["lr", "rf", "et", "svm", "xgb", "all"],
        default="all",
        help="lr=LogReg, rf=RandomForest, et=ExtraTrees, svm=LinearSVM(calibrated), xgb=XGBoost, all=all available",
    )
    p.add_argument("--rows", type=int, default=2_000_000)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--master", type=str, default="")
    return p.parse_args()


def resolve_master_path(domain: str, override: str) -> Path:
    if override:
        return Path(override)
    if domain == "frontend" and DEFAULT_FRONTEND_MASTER.exists():
        return DEFAULT_FRONTEND_MASTER
    if domain == "backend" and DEFAULT_BACKEND_MASTER.exists():
        return DEFAULT_BACKEND_MASTER
    return DEFAULT_SINGLE_MASTER


def get_models_to_train(which: str):
    """
    5-model training suite:
      1) Logistic Regression
      2) Random Forest
      3) Extra Trees
      4) Linear SVM (Calibrated, so it has predict_proba)
      5) XGBoost
    """
    models = {}

    if which in ("lr", "all"):
        models["Logistic_Regression"] = LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        )

    if which in ("rf", "all"):
        models["Random_Forest"] = RandomForestClassifier(
            n_estimators=200,
            max_depth=14,
            n_jobs=-1,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )

    if which in ("et", "all"):
        models["Extra_Trees"] = ExtraTreesClassifier(
            n_estimators=300,
            max_depth=14,
            n_jobs=-1,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )

    if which in ("svm", "all"):
        base_svm = LinearSVC(class_weight="balanced", random_state=RANDOM_STATE)
        models["Linear_SVM"] = CalibratedClassifierCV(base_svm, method="sigmoid", cv=3)

    if which in ("xgb", "all"):
        if XGBOOST_AVAILABLE:
            models["XGBoost"] = XGBClassifier(
                eval_metric="logloss",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            )
        else:
            if which == "xgb":
                raise RuntimeError(
                    "XGBoost selected but not available. Install with: pip install xgboost"
                )
            print(
                "[WARN] XGBoost not installed -> skipping XGBoost. Install with: pip install xgboost"
            )

    return models


def ensure_required_columns(df: pd.DataFrame) -> pd.DataFrame:
    if "semantic_text" not in df.columns:
        if "raw_text" in df.columns:
            df["semantic_text"] = df["raw_text"].astype(str)
        elif "text" in df.columns:
            df["semantic_text"] = df["text"].astype(str)
        else:
            raise RuntimeError(
                "No text column found (expected semantic_text/raw_text/text)."
            )

    for col in NUMERICAL_FEATURES:
        if col not in df.columns:
            df[col] = 0

    return df


def plot_metric_bar(
    metric: str, df: pd.DataFrame, out_dir: Path, domain: str, log_file: Path
):
    plt.figure(figsize=(8, 5))
    sns.barplot(data=df, x="Model", y=metric, palette="viridis")
    plt.title(f"{metric.replace('_', ' ')} Comparison ({domain.capitalize()})")
    plt.ylabel(metric.replace("_", " "))
    plt.xlabel("Model")

    for i, v in enumerate(df[metric]):
        plt.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    out_path = out_dir / f"{metric.lower()}_comparison_{domain}.png"
    plt.savefig(out_path)
    plt.close()
    log_research(f"[SAVED] {metric} comparison graph -> {out_path}", log_file)


def main():
    args = parse_args()
    domain = args.domain
    master_path = resolve_master_path(domain, args.master)

    domain_model_dir = MODEL_FOLDER / domain
    domain_graph_dir = GRAPH_FOLDER / domain
    domain_model_dir.mkdir(parents=True, exist_ok=True)
    domain_graph_dir.mkdir(parents=True, exist_ok=True)

    log_file = domain_graph_dir / "research_execution_log.txt"
    log_research(f"INIT TRAINING | domain={domain} | model={args.model}", log_file)
    log_research(f"MASTER PATH: {master_path}", log_file)

    header = pd.read_csv(master_path, nrows=0)
    cols = ["raw_text", "semantic_text", "text", "label", *NUMERICAL_FEATURES]
    available = [c for c in cols if c in header.columns]

    if "label" not in available:
        raise RuntimeError("Master dataset missing 'label' column.")

    df = pd.read_csv(master_path, usecols=available, nrows=args.rows).dropna(
        subset=["label"]
    )
    df = ensure_required_columns(df)
    df["semantic_text"] = df["semantic_text"].astype(str)
    df = df[df["semantic_text"].str.len() > 0]

    X = df.drop("label", axis=1)
    y = df["label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=RANDOM_STATE
    )

    del df
    gc.collect()

    comparison_results = []
    plt.figure(figsize=(10, 8))

    models = get_models_to_train(args.model)
    if len(models) == 0:
        raise RuntimeError("No models selected/training set is empty.")

    for name, clf in models.items():
        log_research(f"TRAINING: {name}", log_file)
        start = time.time()

        pipeline = build_custom_hybrid_pipeline(clf)
        pipeline.fit(X_train, y_train)

        mins = (time.time() - start) / 60.0
        y_pred = pipeline.predict(X_test)

        try:
            y_prob = pipeline.predict_proba(X_test)[:, 1]
        except Exception:
            y_prob = None

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred)

        if y_prob is not None:
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.2f})")
        else:
            roc_auc = float("nan")

        comparison_results.append(
            {
                "Model": name,
                "Accuracy": acc,
                "Precision": prec,
                "Recall": rec,
                "F1_Score": f1,
                "AUC": roc_auc,
                "Time_Mins": mins,
            }
        )

        out_name = f"{domain}_{name.lower()}_model.joblib"
        out_path = domain_model_dir / out_name
        joblib.dump(pipeline, out_path)
        log_research(f"[SAVED] Model -> {out_path}", log_file)

    plt.plot([0, 1], [0, 1], "k--")
    plt.title(f"Combined ROC Curve ({domain.capitalize()})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(domain_graph_dir / f"comparison_roc_{domain}.png")
    plt.close()

    comparison_df = pd.DataFrame(comparison_results).sort_values(
        "F1_Score", ascending=False
    )
    out_csv = domain_graph_dir / f"final_research_summary_{domain}.csv"
    comparison_df.to_csv(out_csv, index=False)
    log_research(f"[SAVED] Summary CSV -> {out_csv}", log_file)

    for metric in ["Accuracy", "Precision", "Recall", "F1_Score", "AUC"]:
        plot_metric_bar(metric, comparison_df, domain_graph_dir, domain, log_file)

    log_research(f"BEST MODEL: {comparison_df.iloc[0]['Model']}", log_file)
    log_research("--- WORKFLOW COMPLETE ---", log_file)


if __name__ == "__main__":
    main()
