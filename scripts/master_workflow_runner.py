import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime
import json
import os

# CONFIGURATION
SCRIPTS_ROOT = Path(r"D:\mca_main_projects\scripts")
PROJECT_ROOT = Path(r"D:\mca_main_projects")

RUNNER_ASSETS_DIR = PROJECT_ROOT / "project_details"
LOG_FILE = RUNNER_ASSETS_DIR / "workflow_log.txt"
SUMMARY_JSON = RUNNER_ASSETS_DIR / "workflow_summary.json"
RUNNER_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
# Environment controls
RUN_DOMAIN = os.getenv("RUN_DOMAIN", "all").lower()  # all|frontend|backend
RUN_MODEL = os.getenv("RUN_MODEL", "all").lower()  # all|lr|rf|et|svm|xgb
TRAIN_ROWS = os.getenv("TRAIN_ROWS", "2000000")
TEST_SIZE = os.getenv("TEST_SIZE", "0.2")
# Dataset paths
MASTER_FRONTEND = PROJECT_ROOT / "datasets" / "processed" / "master_frontend.csv"
MASTER_BACKEND = PROJECT_ROOT / "datasets" / "processed" / "master_backend.csv"
# Script paths
CONSOLIDATION_SCRIPT = SCRIPTS_ROOT / "consolidate" / "consolidation.py"
TRAIN_SCRIPT = SCRIPTS_ROOT / "train_consolidated.py"


# HELPERS
def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log_line(msg: str):
    line = f"[{now_str()}] {msg}"
    print(line)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def file_meta(path: Path):
    if not path.exists():
        return {"path": str(path), "exists": False}
    stat = path.stat()
    return {
        "path": str(path),
        "exists": True,
        "size_bytes": int(stat.st_size),
        "modified_time": datetime.fromtimestamp(stat.st_mtime).strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
    }


def run_script(script_path: Path, label: str, args=None, expected_outputs=None):
    args = args or []
    expected_outputs = expected_outputs or []

    report = {
        "label": label,
        "script": str(script_path),
        "args": args,
        "started_at": now_str(),
        "ended_at": None,
        "duration_seconds": None,
        "status": None,
        "return_code": None,
        "expected_outputs": [str(p) for p in expected_outputs],
        "outputs_found": [],
    }

    if not script_path.exists():
        report["status"] = "SKIPPED_MISSING_SCRIPT"
        log_line(f"SKIP: {script_path.name} not found")
        return report

    log_line(f">>> RUNNING: {label}")
    t0 = time.time()

    proc = subprocess.run(
        [sys.executable, str(script_path), *args],
        capture_output=False,
    )

    t1 = time.time()
    report["ended_at"] = now_str()
    report["duration_seconds"] = round(t1 - t0, 3)
    report["return_code"] = int(proc.returncode)

    for out in expected_outputs:
        report["outputs_found"].append(file_meta(out))

    if proc.returncode == 0:
        report["status"] = "SUCCESS"
        log_line(f"<<< DONE: {label} | time={report['duration_seconds']}s")
    else:
        report["status"] = "FAILED"
        log_line(f"ERROR: {label} failed (code={proc.returncode})")

    return report


# Matches the filenames produced by train_consolidated.py
def expected_model_outputs(domain: str):
    d = domain.lower()
    base = PROJECT_ROOT / "saved_models" / d
    return [
        base / f"{d}_logistic_regression_model.joblib",
        base / f"{d}_random_forest_model.joblib",
        base / f"{d}_extra_trees_model.joblib",
        base / f"{d}_linear_svm_model.joblib",
        base / f"{d}_xgboost_model.joblib",
    ]


def finalize(step_reports, pipeline_started, pipeline_t0):
    pipeline_duration = round(time.time() - pipeline_t0, 3)

    summary = {
        "pipeline_started_at": pipeline_started,
        "pipeline_ended_at": now_str(),
        "pipeline_duration_seconds": pipeline_duration,
        "steps_total": len(step_reports),
        "steps_success": len([s for s in step_reports if s["status"] == "SUCCESS"]),
        "steps_failed": len([s for s in step_reports if s["status"] == "FAILED"]),
        "log_file": str(LOG_FILE),
        "summary_json": str(SUMMARY_JSON),
        "run_domain": RUN_DOMAIN,
        "run_model": RUN_MODEL,
        "train_rows": TRAIN_ROWS,
        "test_size": TEST_SIZE,
        "steps": step_reports,
    }

    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    log_line("=" * 70)
    log_line("WORKFLOW SUMMARY")
    log_line("=" * 70)
    log_line(f"Total Steps: {summary['steps_total']}")
    log_line(f"Success:     {summary['steps_success']}")
    log_line(f"Failed:      {summary['steps_failed']}")
    log_line(f"Total Time:  {summary['pipeline_duration_seconds']}s")
    log_line("=" * 70)


# PIPELINE
def execute_pipeline():
    # Reset log
    with open(LOG_FILE, "w", encoding="utf-8"):
        pass

    log_line("=" * 70)
    log_line("##### Vulnerability Scanner Workflow #####")
    log_line(
        f"RUN_DOMAIN={RUN_DOMAIN} | RUN_MODEL={RUN_MODEL} | TRAIN_ROWS={TRAIN_ROWS} | TEST_SIZE={TEST_SIZE}"
    )
    log_line("=" * 70)

    pipeline_started = now_str()
    pipeline_t0 = time.time()
    step_reports = []

    # Consolidation
    step_reports.append(
        run_script(
            CONSOLIDATION_SCRIPT,
            "Consolidation: Build Master Dataset",
            expected_outputs=[MASTER_FRONTEND, MASTER_BACKEND],
        )
    )
    if step_reports[-1]["status"] == "FAILED":
        finalize(step_reports, pipeline_started, pipeline_t0)
        sys.exit(1)

    # Training: FRONTEND
    if RUN_DOMAIN in ("all", "frontend"):
        step_reports.append(
            run_script(
                TRAIN_SCRIPT,
                "Training Models: frontend",
                args=[
                    "--domain",
                    "frontend",
                    "--model",
                    RUN_MODEL,
                    "--rows",
                    TRAIN_ROWS,
                    "--test-size",
                    TEST_SIZE,
                ],
                expected_outputs=expected_model_outputs("frontend"),
            )
        )
        if step_reports[-1]["status"] == "FAILED":
            finalize(step_reports, pipeline_started, pipeline_t0)
            sys.exit(1)
    else:
        step_reports.append(
            {
                "label": "Training Models: frontend",
                "script": str(TRAIN_SCRIPT),
                "args": [],
                "started_at": now_str(),
                "ended_at": now_str(),
                "duration_seconds": 0.0,
                "status": "SKIPPED_BY_RUN_DOMAIN",
                "return_code": None,
                "expected_outputs": [
                    str(p) for p in expected_model_outputs("frontend")
                ],
                "outputs_found": [
                    file_meta(p) for p in expected_model_outputs("frontend")
                ],
            }
        )

    # Training: BACKEND
    if RUN_DOMAIN in ("all", "backend"):
        step_reports.append(
            run_script(
                TRAIN_SCRIPT,
                "Training Models: backend",
                args=[
                    "--domain",
                    "backend",
                    "--model",
                    RUN_MODEL,
                    "--rows",
                    TRAIN_ROWS,
                    "--test-size",
                    TEST_SIZE,
                ],
                expected_outputs=expected_model_outputs("backend"),
            )
        )
        if step_reports[-1]["status"] == "FAILED":
            finalize(step_reports, pipeline_started, pipeline_t0)
            sys.exit(1)
    else:
        step_reports.append(
            {
                "label": "Training Models: backend",
                "script": str(TRAIN_SCRIPT),
                "args": [],
                "started_at": now_str(),
                "ended_at": now_str(),
                "duration_seconds": 0.0,
                "status": "SKIPPED_BY_RUN_DOMAIN",
                "return_code": None,
                "expected_outputs": [str(p) for p in expected_model_outputs("backend")],
                "outputs_found": [
                    file_meta(p) for p in expected_model_outputs("backend")
                ],
            }
        )

    log_line("INFO: Evaluation stage skipped.")
    finalize(step_reports, pipeline_started, pipeline_t0)


if __name__ == "__main__":
    execute_pipeline()
