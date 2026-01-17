# consolidation/modules/reporting.py
from __future__ import annotations
import json
import pandas as pd
from consolidation.modules.config import C
from consolidation.modules.logger import log


def save_pillar_stats(raw_counts: dict, step: dict):
    out = C.REPORT / "pillar_counts.csv"
    rows = [
        {"pillar": k, "rows": int(v)}
        for k, v in sorted(raw_counts.items(), key=lambda x: -x[1])
    ]
    pd.DataFrame(rows).to_csv(out, index=False)
    step["outputs"].append(str(out))
    log(f"[SAVED] Pillar counts -> {out}")


def generate_reports(raw_counts: dict, step: dict):
    save_pillar_stats(raw_counts, step)

    out = C.REPORT / "report_manifest.json"
    manifest = {
        "frontend_master": str(C.FRONTEND_MASTER_FILE),
        "backend_master": str(C.BACKEND_MASTER_FILE),
        "reports_dir": str(C.REPORT),
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    step["outputs"].append(str(out))
    log(f"[SAVED] Report manifest -> {out}")
