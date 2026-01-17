# consolidation/modules/augment.py
from __future__ import annotations
import gc
import random
from typing import List, Dict, Any, Tuple
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from consolidation.modules.config import C
from consolidation.modules.logger import log
from consolidation.modules.features import process_text_worker  # frontend features


def _batch_indices(total: int, batch_size: int) -> List[Tuple[int, int]]:
    out = []
    start = 0
    while start < total:
        end = min(total, start + batch_size)
        out.append((start, end))
        start = end
    return out


# Backend master is text-only
def _write_backend_master(
    v_list: List[str], s_list: List[str], total_rows: int, out_path
) -> None:

    if out_path.exists():
        out_path.unlink()

    batch_size = int(np.clip(total_rows // 20, 50_000, 300_000))
    header_written = False
    rows_written = 0

    for start, end in _batch_indices(total_rows, batch_size):
        n = end - start
        n_v = n // 2
        n_s = n - n_v

        vuln_samples = random.choices(v_list, k=n_v)
        safe_samples = random.choices(s_list, k=n_s)

        texts = vuln_samples + safe_samples
        labels = [1] * n_v + [0] * n_s

        idx = list(range(n))
        random.shuffle(idx)
        texts = [texts[i] for i in idx]
        labels = [labels[i] for i in idx]

        df = pd.DataFrame(
            {
                "text": texts,
                "raw_text": texts,
                "label": labels,
                "domain": "backend",
            }
        )

        df.to_csv(out_path, mode="a", index=False, header=not header_written)
        header_written = True
        rows_written += len(df)

        if (rows_written % 500_000) == 0 or rows_written == total_rows:
            log(
                f"[BACKEND_MASTER] {rows_written}/{total_rows} ({(rows_written/total_rows)*100:.2f}%)"
            )

        del df, texts, labels
        gc.collect()


# Frontend master feature extraction
def _write_frontend_master(
    v_list: List[str], s_list: List[str], total_rows: int, out_path
) -> None:
    if out_path.exists():
        out_path.unlink()

    batch_size = int(np.clip(total_rows // 20, 25_000, 250_000))
    header_written = False
    rows_written = 0

    for start, end in _batch_indices(total_rows, batch_size):
        n = end - start
        n_v = n // 2
        n_s = n - n_v

        vuln_samples = random.choices(v_list, k=n_v)
        safe_samples = random.choices(s_list, k=n_s)
        texts = vuln_samples + safe_samples
        labels = [1] * n_v + [0] * n_s

        idx = list(range(n))
        random.shuffle(idx)
        texts = [texts[i] for i in idx]
        labels = [labels[i] for i in idx]

        results: List[Dict[str, Any]] = Parallel(n_jobs=C.N_JOBS, prefer="processes")(
            delayed(process_text_worker)(texts[i], labels[i]) for i in range(n)
        )

        df = pd.DataFrame(results)

        # backend trainer expects 'text' column. For Mode A, use semantic_text
        df["text"] = df["semantic_text"].fillna("").astype(str)
        df["raw_text"] = df["raw_text"].fillna("").astype(str)
        df["domain"] = "frontend"

        df.to_csv(out_path, mode="a", index=False, header=not header_written)
        header_written = True
        rows_written += len(df)

        if (rows_written % 250_000) == 0 or rows_written == total_rows:
            log(
                f"[FRONTEND_MASTER] {rows_written}/{total_rows} ({(rows_written/total_rows)*100:.2f}%)"
            )

        del df, results, texts, labels
        gc.collect()


def augment_to_two_masters(
    frontend_v_list: List[str],
    frontend_s_list: List[str],
    backend_v_list: List[str],
    backend_s_list: List[str],
    raw_counts: dict,
    step: dict,
):
    random.seed(42)
    np.random.seed(42)

    if not backend_v_list or not backend_s_list:
        raise RuntimeError("Backend pools empty; cannot build backend master.")
    if not frontend_v_list or not frontend_s_list:
        log(
            "[WARNING] Frontend pool weak/empty; will still attempt master generation with replacement."
        )

    # Build BACKEND master
    log(f"[AUGMENT_BACKEND] rows={C.BACKEND_ROWS} -> {C.BACKEND_MASTER_FILE}")
    _write_backend_master(
        backend_v_list, backend_s_list, C.BACKEND_ROWS, C.BACKEND_MASTER_FILE
    )

    # Build FRONTEND master
    log(f"[AUGMENT_FRONTEND] rows={C.FRONTEND_ROWS} -> {C.FRONTEND_MASTER_FILE}")
    _write_frontend_master(
        frontend_v_list, frontend_s_list, C.FRONTEND_ROWS, C.FRONTEND_MASTER_FILE
    )

    step["outputs"].append(str(C.BACKEND_MASTER_FILE))
    step["outputs"].append(str(C.FRONTEND_MASTER_FILE))
    step["stats"]["backend_master_rows"] = C.BACKEND_ROWS
    step["stats"]["frontend_master_rows"] = C.FRONTEND_ROWS
    log("[SAVED] Two master datasets created.")
