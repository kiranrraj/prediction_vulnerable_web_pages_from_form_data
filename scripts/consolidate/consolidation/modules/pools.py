# consolidation/modules/pools.py
from __future__ import annotations

from typing import Dict, Set
import pandas as pd

from consolidation.modules.config import C
from consolidation.modules.logger import log
from consolidation.modules.ingest import ingest_any


def _add_df(
    df: pd.DataFrame, fv: Set[str], fs: Set[str], bv: Set[str], bs: Set[str]
) -> tuple[int, int, int, int]:
    fv_n = fs_n = bv_n = bs_n = 0
    if df is None or df.empty:
        return 0, 0, 0, 0

    for _, r in df.iterrows():
        t = str(r.get("text", "")).strip()
        if not t:
            continue

        try:
            label = int(r.get("label", 0))
        except Exception:
            continue

        domain = str(r.get("domain", "backend")).strip().lower()
        if domain not in {"frontend", "backend"}:
            domain = "backend"

        if domain == "frontend":
            if label == 1:
                fv.add(t)
                fv_n += 1
            else:
                fs.add(t)
                fs_n += 1
        else:
            if label == 1:
                bv.add(t)
                bv_n += 1
            else:
                bs.add(t)
                bs_n += 1

    return fv_n, fs_n, bv_n, bs_n


def _ingest_consolidated(
    raw_counts: Dict[str, int], fv: Set[str], fs: Set[str], bv: Set[str], bs: Set[str]
):
    if not C.CONSOLIDATED_DIR.exists():
        log(f"[WARNING] Missing consolidated dir: {C.CONSOLIDATED_DIR}")
        return

    added_total = 0

    for p in sorted(C.CONSOLIDATED_DIR.rglob("*")):
        if not p.is_file():
            continue

        if p.suffix.lower() not in {".csv", ".jsonl"} and not p.name.lower().endswith(
            ".jsonl"
        ):
            continue

        if p.name.lower() == "real_world_test_expanded.csv":
            log(f"[SKIP_TEST] {p.name}: excluded from training consolidation")
            continue

        df = ingest_any(p, debug=True)
        if df is None or df.empty:
            continue

        fvn, fsn, bvn, bsn = _add_df(df, fv, fs, bv, bs)
        raw_counts[p.name] = len(df)
        added_total += len(df)

        log(
            f"[INGEST] {p.name}: rows={len(df)} | front v={fvn} s={fsn} | back v={bvn} s={bsn}"
        )

    log(f"[INGEST_SUMMARY] Consolidated ingestion complete. rows_added={added_total}")


def _ingest_cvefixes(
    raw_counts: Dict[str, int], fv: Set[str], fs: Set[str], bv: Set[str], bs: Set[str]
):
    if not C.CVEFIXES_FILE.exists():
        log(f"[WARNING] Missing CVEFixes.csv: {C.CVEFIXES_FILE}")
        return

    df = ingest_any(C.CVEFIXES_FILE, debug=True)
    if df.empty:
        log("[SKIP] CVEFixes.csv: schema not detected / empty / unlabeled")
        return

    fvn, fsn, bvn, bsn = _add_df(df, fv, fs, bv, bs)
    raw_counts["CVEFixes.csv"] = len(df)
    log(
        f"[INGEST] CVEFixes.csv: {len(df)} rows (front v={fvn}, front s={fsn}, back v={bvn}, back s={bsn})"
    )


def _ingest_bigvul(raw_counts: Dict[str, int], bv: Set[str], bs: Set[str]):
    if not C.BIGVUL_DIR.exists():
        log(f"[WARNING] Missing BigVul dir: {C.BIGVUL_DIR}")
        return

    parquet_files = list(C.BIGVUL_DIR.rglob("*.parquet"))
    if not parquet_files:
        log(f"[WARNING] No parquet files found: {C.BIGVUL_DIR}")
        return

    total_rows = 0
    add_v = add_s = 0

    for pf in parquet_files:
        try:
            dfp = pd.read_parquet(pf)
        except Exception as e:
            log(f"[ERROR] BigVul read failed {pf.name}: {e}")
            continue

        vb = sa = 0
        if "func_before" in dfp.columns:
            for t in dfp["func_before"].dropna().astype(str).tolist():
                t = t.strip()
                if t:
                    bv.add(t)
                    vb += 1
        if "func_after" in dfp.columns:
            for t in dfp["func_after"].dropna().astype(str).tolist():
                t = t.strip()
                if t:
                    bs.add(t)
                    sa += 1

        total_rows += len(dfp)
        add_v += vb
        add_s += sa
        log(f"[INGEST] BigVul {pf.name}: rows={len(dfp)} (v={vb}, s={sa})")

    raw_counts["BigVul(parquet_rows)"] = total_rows
    log(f"[INGEST_SUMMARY] BigVul total rows={total_rows}, added v={add_v}, s={add_s}")


def _ingest_benchmarkjava(raw_counts: Dict[str, int], bv: Set[str], bs: Set[str]):
    bj_root = C.DATA / "BenchmarkJava"
    testcode = bj_root / "testcode"
    if not testcode.exists():
        log(f"[WARNING] Missing BenchmarkJava: {testcode}")
        return

    expected_files = list(bj_root.glob("expectedresults*.csv"))
    if not expected_files:
        log(f"[WARNING] Missing expectedresults*.csv in {bj_root}")
        return

    expected = expected_files[0]
    try:
        df = pd.read_csv(expected, comment="#", header=None)
    except Exception as e:
        log(f"[ERROR] BenchmarkJava expectedresults read failed: {e}")
        return

    labels = {}
    for _, r in df.iterrows():
        stem = str(r[0]).strip()
        val = str(r[2]).strip().lower() if len(r) > 2 else ""
        if val in {"true", "1"}:
            labels[stem] = 1
        elif val in {"false", "0"}:
            labels[stem] = 0

    v_n = s_n = 0
    seen = 0
    for f in testcode.glob("*.java"):
        seen += 1
        try:
            text = f.read_text(encoding="utf-8", errors="ignore").strip()
        except Exception:
            continue
        lab = labels.get(f.stem)
        if lab == 1:
            bv.add(text)
            v_n += 1
        elif lab == 0:
            bs.add(text)
            s_n += 1

    raw_counts["BenchmarkJava(java_files)"] = seen
    log(f"[INGEST] BenchmarkJava: java_files={seen} added v={v_n} s={s_n}")


def gather_diverse_pools(step: dict):
    frontend_v: Set[str] = set()
    frontend_s: Set[str] = set()
    backend_v: Set[str] = set()
    backend_s: Set[str] = set()
    raw_counts: Dict[str, int] = {}

    _ingest_consolidated(raw_counts, frontend_v, frontend_s, backend_v, backend_s)
    _ingest_cvefixes(raw_counts, frontend_v, frontend_s, backend_v, backend_s)
    _ingest_bigvul(raw_counts, backend_v, backend_s)
    _ingest_benchmarkjava(raw_counts, backend_v, backend_s)

    step["stats"]["frontend_v"] = len(frontend_v)
    step["stats"]["frontend_s"] = len(frontend_s)
    step["stats"]["backend_v"] = len(backend_v)
    step["stats"]["backend_s"] = len(backend_s)

    log(
        f"[POOL] frontend v={len(frontend_v)} s={len(frontend_s)} | "
        f"backend v={len(backend_v)} s={len(backend_s)}"
    )
    return frontend_v, frontend_s, backend_v, backend_s, raw_counts


def resolve_label_collisions(
    fv: Set[str], fs: Set[str], bv: Set[str], bs: Set[str], step: dict
):
    f_col = fv.intersection(fs)
    if f_col:
        fv.difference_update(f_col)
        fs.difference_update(f_col)

    b_col = bv.intersection(bs)
    if b_col:
        bs.difference_update(b_col)

    step["stats"]["frontend_collisions_dropped"] = len(f_col)
    step["stats"]["backend_collisions_removed_from_safe"] = len(b_col)
    log(
        f"[COLLISIONS] frontend dropped={len(f_col)} | backend removed_from_safe={len(b_col)}"
    )


def validate_pools(fv: Set[str], fs: Set[str], bv: Set[str], bs: Set[str], step: dict):
    def _clean(pool: Set[str]) -> int:
        bad = [t for t in pool if not t or len(t.strip()) < 5]
        for t in bad:
            pool.discard(t)
        return len(pool)

    step["stats"]["frontend_v_clean"] = _clean(fv)
    step["stats"]["frontend_s_clean"] = _clean(fs)
    step["stats"]["backend_v_clean"] = _clean(bv)
    step["stats"]["backend_s_clean"] = _clean(bs)

    if len(fv) == 0 or len(fs) == 0:
        log(
            "[WARNING] Frontend pool is weak (one side empty). Add more SAFE frontend samples."
        )
    if len(bv) == 0 or len(bs) == 0:
        raise RuntimeError("Backend pool empty after validation; check ingestion.")
