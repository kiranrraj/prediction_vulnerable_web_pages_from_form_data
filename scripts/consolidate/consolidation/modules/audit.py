# consolidation/modules/audit.py
from __future__ import annotations
import pandas as pd
from consolidation.modules.config import C
from consolidation.modules.logger import log
from consolidation.modules.utils import safe_read_csv


def _count_csv_rows(p):
    try:
        return sum(1 for _ in open(p, encoding="utf-8", errors="ignore")) - 1
    except Exception:
        return None


def run_pre_audit(step: dict):
    audit = []

    # BenchmarkJava
    bj = C.BENCHMARKJAVA_DIR
    if bj.exists():
        audit.append(
            {
                "Pillar": "BenchmarkJava",
                "Split": "-",
                "File": "(all .java)",
                "Rows": "N/A",
                "Cols": 1,
                "Count": len(list(bj.glob("*.java"))),
            }
        )
    else:
        log(f"[WARNING] Missing BenchmarkJava: {bj}")

    # BigVul splits
    if C.BIGVUL_DIR.exists():
        for split in ["train", "test", "val", "valid", "validate"]:
            files = list(C.BIGVUL_DIR.rglob(f"*{split}*.parquet"))
            if files:
                audit.append(
                    {
                        "Pillar": "BigVul",
                        "Split": split,
                        "File": "(parquet)",
                        "Rows": "varies",
                        "Cols": "varies",
                        "Count": len(files),
                    }
                )
    else:
        log(f"[WARNING] Missing BigVul dir: {C.BIGVUL_DIR}")

    # CVEFixes
    if C.CVEFIXES_FILE.exists():
        try:
            dfh = safe_read_csv(C.CVEFIXES_FILE).head(5)
            audit.append(
                {
                    "Pillar": "CVEFixes",
                    "Split": "-",
                    "File": C.CVEFIXES_FILE.name,
                    "Rows": _count_csv_rows(C.CVEFIXES_FILE),
                    "Cols": len(dfh.columns),
                    "Count": 1,
                }
            )
        except Exception as e:
            log(f"[ERROR] CVEFixes audit failed: {e}")
    else:
        log(f"[WARNING] Missing CVEFixes.csv: {C.CVEFIXES_FILE}")

    # Consolidated folder CSV/JSONL
    if C.CONSOLIDATED_DIR.exists():
        for p in sorted(C.CONSOLIDATED_DIR.glob("*")):
            if p.is_dir():
                continue
            if p.suffix.lower() in {".csv", ".jsonl"} or p.name.lower().endswith(
                ".jsonl"
            ):
                audit.append(
                    {
                        "Pillar": "Consolidated",
                        "Split": "-",
                        "File": p.name,
                        "Rows": (
                            _count_csv_rows(p)
                            if p.suffix.lower() == ".csv"
                            else "jsonl"
                        ),
                        "Cols": "varies",
                        "Count": 1,
                    }
                )
    else:
        log(f"[WARNING] Missing consolidated dir: {C.CONSOLIDATED_DIR}")

    out = C.REPORT / "pre_consolidation_audit.csv"
    pd.DataFrame(audit).to_csv(out, index=False)
    step["outputs"].append(str(out))
    step["stats"]["items"] = len(audit)
    log(f"[SAVED] Pre-audit report -> {out}")
