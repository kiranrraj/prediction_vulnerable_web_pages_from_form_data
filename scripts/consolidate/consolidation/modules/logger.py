# consolidation/modules/logger.py
from __future__ import annotations
import json
import time
from datetime import datetime
from typing import Callable, Any, Dict
from consolidation.modules.config import C


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    try:
        C.LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(C.LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        # never crash on logging
        pass


def run_step(run: dict, name: str, fn: Callable[[dict], Any]):
    step: Dict[str, Any] = {
        "name": name,
        "started": time.time(),
        "stats": {},
        "outputs": [],
    }
    run["steps"].append(step)
    log(f"--- STEP START: {name} ---")
    out = fn(step)
    step["ended"] = time.time()
    step["duration_sec"] = round(step["ended"] - step["started"], 3)
    log(f"--- STEP END: {name} ({step['duration_sec']}s) ---")
    return out


def save_run_summary(run: dict) -> None:
    try:
        with open(C.RUN_SUMMARY, "w", encoding="utf-8") as f:
            json.dump(run, f, indent=2)
        log(f"[SAVED] Run summary -> {C.RUN_SUMMARY}")
    except Exception as e:
        log(f"[WARNING] Could not save run summary: {e}")
