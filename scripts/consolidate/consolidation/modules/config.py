# consolidation/modules/config.py
from __future__ import annotations
from pathlib import Path
import os


class C:
    ROOT = Path(r"D:\mca_main_projects")
    DATA = Path(r"D:\mca_main_projects\datasets")

    CONSOLIDATED_DIR = DATA / "consolidated"
    OUTPUT = DATA / "processed"
    REPORT = ROOT / "final_report_graphics"

    CONSOLIDATED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)

    LOG_FILE = REPORT / "research_consolidation_log.txt"
    RUN_SUMMARY = REPORT / "consolidation_run_summary.json"

    # Two masters
    FRONTEND_MASTER_FILE = OUTPUT / "master_frontend.csv"
    BACKEND_MASTER_FILE = OUTPUT / "master_backend.csv"

    # Control rows
    FRONTEND_ROWS = int(os.getenv("FRONTEND_ROWS", "2000000"))
    BACKEND_ROWS = int(os.getenv("BACKEND_ROWS", "2000000"))

    # Parallel feature extraction
    N_JOBS = int(os.getenv("N_JOBS", "4"))

    # Pillars
    BENCHMARKJAVA_DIR = DATA / "BenchmarkJava" / "testcode"
    BIGVUL_DIR = DATA / "bigvul"
    CVEFIXES_FILE = DATA / "cvefixes" / "CVEFixes.csv"

    # JuiceShop
    JUICE_REPO = DATA / "juice-shop"
    JUICE_OUT_DIR = DATA / "juice_shop"
    JUICE_OUT_DIR.mkdir(parents=True, exist_ok=True)

    JUICE_VULN = CONSOLIDATED_DIR / "juice_shop_frontend.csv"
    JUICE_SAFE = JUICE_OUT_DIR / "juice_shop_frontend_safe.csv"
    JUICE_HARDNEG = JUICE_OUT_DIR / "juice_shop_frontend_hardneg_safe.csv"
    JUICE_COMBINED = JUICE_OUT_DIR / "juice_shop_frontend_combined.csv"

    # DPO JSONL
    DPO_GLOB = "secure_programming_dpo.json*"
