# scripts/consolidation.py
import pandas as pd
import numpy as np
import random
import re
import logging
import time
import gc
import scipy.stats
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from joblib import Parallel, delayed


# CONFIGURATION
ROOT_PATH = Path(r"D:\mca_main_projects")
DATA_ROOT = ROOT_PATH / "datasets"
OUTPUT_FOLDER = DATA_ROOT / "processed"
REPORT_FOLDER = ROOT_PATH / "final_report_graphics"
LOG_FILE = REPORT_FOLDER / "research_consolidation_log.txt"
MASTER_FILE = OUTPUT_FOLDER / "master_dataset_5M.csv"
TOTAL_ROWS = 2_000_000
CHUNK_SIZE = 100_000
CPU_CORES = -1  # -1 uses all available cores
CONSOLIDATED_DIR = DATA_ROOT / "consolidated"
CHUNK_READ_SIZE = 200_000

# Optional cap per-file
MAX_SAMPLES_PER_FILE_V = 250_000
MAX_SAMPLES_PER_FILE_S = 250_000

BEFORE_COL_CANDIDATES = {
    "before",
    "func_before",
    "vulnerable_code",
    "vulnerable",
    "vuln",
    "vul",
}
AFTER_COL_CANDIDATES = {
    "after",
    "func_after",
    "fixed_code",
    "fixed",
    "safe",
    "patched_code",
    "fix",
}
CODE_COL_CANDIDATES = {
    "code",
    "raw_text",
    "text",
    "html",
    "snippet",
    "source",
    "content",
    "sentence",
    "insecure_code",
    "code snippet",
    "func_before",
}
LABEL_COL_CANDIDATES = {
    "label",
    "is_vulnerable",
    "safety",
    "target",
    "class",
    "vul_label",
    "vuln_label",
}


# Ensure output folders exist
for folder in [OUTPUT_FOLDER, REPORT_FOLDER]:
    folder.mkdir(parents=True, exist_ok=True)

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(), logging.FileHandler(LOG_FILE, encoding="utf-8")],
)


def log_research(message: str) -> None:
    logging.info(message)


# CLEANING & LABEL NORMALIZATION
def clean_code(code) -> str:
    if not isinstance(code, str):
        code = str(code)
    code = re.sub(r"<!--.*?-->", "", code, flags=re.S)
    code = re.sub(r"<style.*?>.*?</style>", "", code, flags=re.S | re.I)
    return code.strip()


# Map common label formats into {1=vulnerable, 0=secure} else None.
def normalize_label(value):
    if pd.isna(value):
        return None

    v = str(value).strip().lower()

    vulnerable_tokens = {
        "1",
        "true",
        "yes",
        "y",
        "vul",
        "v",
        "vulnerable",
        "buggy",
        "before",
        "unsafe",
    }
    secure_tokens = {
        "0",
        "false",
        "no",
        "n",
        "safe",
        "secure",
        "fixed",
        "after",
        "clean",
        "patched",
    }

    if v in vulnerable_tokens:
        return 1
    if v in secure_tokens:
        return 0

    try:
        num = float(v)
        if num == 1.0:
            return 1
        if num == 0.0:
            return 0
    except Exception:
        pass

    return None


# FEATURE ENGINEERING
# Compute Shannon entropy for a string.
def calculate_entropy(s):
    if not s or len(str(s)) == 0:
        return 0.0
    data = str(s).encode("utf-8", errors="ignore")
    counts = np.bincount(np.frombuffer(data, dtype=np.uint8))
    probs = counts[counts > 0] / len(data)
    return float(scipy.stats.entropy(probs, base=2))


# Extract lightweight structural/semantic features from a code/text sample.
def process_text_worker(text):
    text = str(text)
    lower_text = text.lower()
    words = text.split()

    special_chars = re.findall(r"[^a-zA-Z0-9\s]", text)

    structural = {
        "text_length": len(text),
        "word_count": len(words),
        "special_char_count": len(special_chars),
        "special_char_ratio": len(special_chars) / (len(text) + 1),
        "shannon_entropy": calculate_entropy(text),
        "unique_char_ratio": len(set(text)) / (len(text) + 1),
        "nesting_level": text.count("{") - text.count("}"),
        "logic_complexity": lower_text.count("if")
        + lower_text.count("else")
        + lower_text.count("for")
        + lower_text.count("while"),
        "num_fields": lower_text.count("<input")
        + lower_text.count("<select")
        + lower_text.count("<textarea"),
        "hidden_fields": lower_text.count('type="hidden"')
        + lower_text.count("type='hidden'"),
        "has_https": 1 if "https" in lower_text else 0,
        "is_post_method": (
            1 if ('method="post"' in lower_text or "method='post'" in lower_text) else 0
        ),
        "has_validation": (
            1
            if any(
                attr in lower_text
                for attr in ["required", "pattern", "maxlength", "min"]
            )
            else 0
        ),
        "inline_script_count": len(re.findall(r"<script.*?>", lower_text)),
    }

    found_content = re.findall(
        r'(?:placeholder|label|value|name|id)=["\'](.*?)["\']', text, re.I
    )
    structural["semantic_text"] = " ".join(found_content) if found_content else "none"
    return structural


# PRE-CONSOLIDATION AUDIT
# Profile dataset folders and save row/column counts for reporting.
def run_pre_audit():
    log_research(">>> START: PRE-CONSOLIDATION DATA AUDIT")
    audit_data = []

    paths_to_scan = {
        "OWASP Pillar": DATA_ROOT / "BenchmarkJava" / "testcode",
        "Big-Vul Pillar": DATA_ROOT / "bigvul",
        "Consolidated Pillar": CONSOLIDATED_DIR,
    }

    for pillar, path in paths_to_scan.items():
        if not path.exists():
            log_research(f"    [WARNING] {pillar} path not found: {path}")
            continue

        log_research(f"    Auditing {pillar} at {path} ...")

        if "OWASP" in pillar:
            java_files = list(path.glob("*.java"))
            audit_data.append(
                {
                    "Pillar": pillar,
                    "FileType": ".java",
                    "FileName": "(all)",
                    "Rows": "N/A (Source Code)",
                    "Cols": "1 (Text Content)",
                    "FileCount": len(java_files),
                }
            )

        for p in path.glob("*.parquet"):
            try:
                df_temp = pd.read_parquet(p)
                audit_data.append(
                    {
                        "Pillar": pillar,
                        "FileType": ".parquet",
                        "FileName": p.name,
                        "Rows": len(df_temp),
                        "Cols": len(df_temp.columns),
                        "FileCount": 1,
                    }
                )
            except Exception as e:
                log_research(f"    [ERROR] Failed to audit parquet {p.name}: {e}")

        for c in path.glob("*.csv"):
            try:
                with open(c, "r", encoding="utf-8", errors="ignore") as f:
                    df_temp = pd.read_csv(f, nrows=5)
                row_count = (
                    sum(1 for _ in open(c, encoding="utf-8", errors="ignore")) - 1
                )
                audit_data.append(
                    {
                        "Pillar": pillar,
                        "FileType": ".csv",
                        "FileName": c.name,
                        "Rows": row_count,
                        "Cols": len(df_temp.columns),
                        "FileCount": 1,
                    }
                )
            except Exception as e:
                log_research(f"    [ERROR] Failed to audit csv {c.name}: {e}")

    audit_df = pd.DataFrame(audit_data)
    audit_path = REPORT_FOLDER / "pre_consolidation_audit.csv"
    audit_df.to_csv(audit_path, index=False)
    log_research(f"\n{audit_df.to_string(index=False)}")
    log_research(f"    [SAVED] Pre-audit report -> {audit_path}")
    log_research("<<< END: PRE-CONSOLIDATION DATA AUDIT")
    return audit_df


# Read a CSV with utf-8 fallback ignoring bad bytes.
def _safe_read_csv_full(path: Path) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return pd.read_csv(f)


# Yield CSV chunks to support huge files without RAM exhaustion
def _safe_read_csv_chunks(path: Path, chunksize: int):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for chunk in pd.read_csv(f, chunksize=chunksize):
            yield chunk


# Pick the first matching column by lowercased/stripped name.
def _pick_column(df: pd.DataFrame, want_lower_names: set):
    cols_lower = {c.lower().strip(): c for c in df.columns}
    return next((cols_lower[c] for c in cols_lower if c in want_lower_names), None)


# Ingest to unify.
def ingest_generic_csv(
    path: Path, v_pool: set, s_pool: set, pillar_name: str, ingest_report_rows: list
):
    if not path.exists():
        return 0, 0

    fname = path.name.lower().strip()
    v_added_total = 0
    s_added_total = 0

    # code_vulnerabilities.csv
    if fname == "code_vulnerabilities.csv":
        try:
            df = _safe_read_csv_full(path)
            code_col = _pick_column(df, {"code snippet", "snippet", "code"})
            if not code_col:
                raise ValueError(
                    "Expected a code column like 'Code Snippet' not found."
                )

            for code in df[code_col].dropna().astype(str):
                v_pool.add(clean_code(code))
                v_added_total += 1
                if v_added_total >= MAX_SAMPLES_PER_FILE_V:
                    break

            log_research(
                f"    [INGEST] {pillar_name} (vulnerable-only) from {path.name}: {v_added_total}V / 0S"
            )
            ingest_report_rows.append(
                {
                    "Pillar": pillar_name,
                    "FileName": path.name,
                    "Status": "INGESTED",
                    "Rows": len(df),
                    "Cols": len(df.columns),
                    "Mode": "vulnerable_only",
                    "V_Added": v_added_total,
                    "S_Added": 0,
                    "Notes": f"Used column={code_col}; schema lacks safe samples/labels.",
                }
            )
            return v_added_total, 0
        except Exception as e:
            log_research(
                f"    [ERROR] {pillar_name} special handler failed for {path.name}: {e}"
            )
            ingest_report_rows.append(
                {
                    "Pillar": pillar_name,
                    "FileName": path.name,
                    "Status": "ERROR_SPECIAL_HANDLER",
                    "Rows": None,
                    "Cols": None,
                    "Mode": "vulnerable_only",
                    "V_Added": 0,
                    "S_Added": 0,
                    "Notes": str(e),
                }
            )
            return 0, 0

    # hf_vulnerability_dataset.csv / train.csv
    if fname in {"hf_vulnerability_dataset.csv", "train.csv"}:
        try:
            df = _safe_read_csv_full(path)
            code_col = _pick_column(df, {"insecure_code"}) or _pick_column(
                df, CODE_COL_CANDIDATES
            )
            if not code_col:
                raise ValueError(
                    "Expected 'insecure_code' or a usable code column not found."
                )

            for code in df[code_col].dropna().astype(str):
                v_pool.add(clean_code(code))
                v_added_total += 1
                if v_added_total >= MAX_SAMPLES_PER_FILE_V:
                    break

            log_research(
                f"    [INGEST] {pillar_name} (vulnerable-only) from {path.name}: {v_added_total}V / 0S"
            )
            ingest_report_rows.append(
                {
                    "Pillar": pillar_name,
                    "FileName": path.name,
                    "Status": "INGESTED",
                    "Rows": len(df),
                    "Cols": len(df.columns),
                    "Mode": "vulnerable_only",
                    "V_Added": v_added_total,
                    "S_Added": 0,
                    "Notes": f"Used column={code_col}; dataset lacks explicit secure labels.",
                }
            )
            return v_added_total, 0
        except Exception as e:
            log_research(
                f"    [ERROR] {pillar_name} special handler failed for {path.name}: {e}"
            )
            ingest_report_rows.append(
                {
                    "Pillar": pillar_name,
                    "FileName": path.name,
                    "Status": "ERROR_SPECIAL_HANDLER",
                    "Rows": None,
                    "Cols": None,
                    "Mode": "vulnerable_only",
                    "V_Added": 0,
                    "S_Added": 0,
                    "Notes": str(e),
                }
            )
            return 0, 0

    # Generic ingestion
    use_chunks = (fname == "cvefixes.csv") or (path.stat().st_size > 350 * 1024 * 1024)
    try:
        iterator = (
            _safe_read_csv_chunks(path, CHUNK_READ_SIZE)
            if use_chunks
            else [_safe_read_csv_full(path)]
        )
    except Exception as e:
        log_research(f"    [ERROR] Cannot read {path.name} for {pillar_name}: {e}")
        ingest_report_rows.append(
            {
                "Pillar": pillar_name,
                "FileName": path.name,
                "Status": "ERROR_READ",
                "Rows": None,
                "Cols": None,
                "Mode": None,
                "V_Added": 0,
                "S_Added": 0,
                "Notes": str(e),
            }
        )
        return 0, 0

    total_rows_seen = 0
    cols_seen = None
    mode_used = None
    notes = ""

    for df in iterator:
        total_rows_seen += len(df)
        cols_seen = len(df.columns)

        cols_lower_map = {c.lower().strip(): c for c in df.columns}

        before_col = next(
            (cols_lower_map[c] for c in cols_lower_map if c in BEFORE_COL_CANDIDATES),
            None,
        )
        after_col = next(
            (cols_lower_map[c] for c in cols_lower_map if c in AFTER_COL_CANDIDATES),
            None,
        )

        if before_col or after_col:
            mode_used = mode_used or "before_after"
            if before_col:
                for code in df[before_col].dropna().astype(str):
                    v_pool.add(clean_code(code))
                    v_added_total += 1
                    if v_added_total >= MAX_SAMPLES_PER_FILE_V:
                        break
            if after_col:
                for code in df[after_col].dropna().astype(str):
                    s_pool.add(clean_code(code))
                    s_added_total += 1
                    if s_added_total >= MAX_SAMPLES_PER_FILE_S:
                        break
            notes = f"before={before_col}, after={after_col}"
        else:
            code_col = next(
                (cols_lower_map[c] for c in cols_lower_map if c in CODE_COL_CANDIDATES),
                None,
            )
            label_col = next(
                (
                    cols_lower_map[c]
                    for c in cols_lower_map
                    if c in LABEL_COL_CANDIDATES
                ),
                None,
            )

            if not code_col or not label_col:
                log_research(
                    f"    [SKIP] {pillar_name} file {path.name}: no recognizable schema"
                )
                ingest_report_rows.append(
                    {
                        "Pillar": pillar_name,
                        "FileName": path.name,
                        "Status": "SKIPPED_SCHEMA",
                        "Rows": total_rows_seen,
                        "Cols": cols_seen,
                        "Mode": None,
                        "V_Added": 0,
                        "S_Added": 0,
                        "Notes": f"columns={list(df.columns)[:20]}",
                    }
                )
                return 0, 0

            mode_used = mode_used or "code_label"
            valid_labels = 0

            for _, row in df[[code_col, label_col]].dropna().iterrows():
                label = normalize_label(row[label_col])
                if label is None:
                    continue
                valid_labels += 1
                code = clean_code(row[code_col])
                if label == 1:
                    v_pool.add(code)
                    v_added_total += 1
                else:
                    s_pool.add(code)
                    s_added_total += 1

                if (
                    v_added_total >= MAX_SAMPLES_PER_FILE_V
                    and s_added_total >= MAX_SAMPLES_PER_FILE_S
                ):
                    break

            notes = f"code={code_col}, label={label_col}, valid_labels={valid_labels}"

        if (
            v_added_total >= MAX_SAMPLES_PER_FILE_V
            and s_added_total >= MAX_SAMPLES_PER_FILE_S
        ):
            break

    log_research(
        f"    [INGEST] {pillar_name} ({mode_used}) from {path.name}: {v_added_total}V / {s_added_total}S"
    )
    ingest_report_rows.append(
        {
            "Pillar": pillar_name,
            "FileName": path.name,
            "Status": "INGESTED",
            "Rows": total_rows_seen,
            "Cols": cols_seen,
            "Mode": mode_used,
            "V_Added": v_added_total,
            "S_Added": s_added_total,
            "Notes": notes,
        }
    )
    return v_added_total, s_added_total


# POOL COLLISION HANDLING
# Remove code that appears in both pools to avoid contradictory labels.
def resolve_label_collisions(v_pool: set, s_pool: set):
    collisions = v_pool.intersection(s_pool)
    if collisions:
        log_research(
            f"[WARNING] Label collisions found: {len(collisions):,}. Removing from both pools."
        )
        v_pool.difference_update(collisions)
        s_pool.difference_update(collisions)

    collision_path = REPORT_FOLDER / "label_collision_count.txt"
    with open(collision_path, "w", encoding="utf-8") as f:
        f.write(f"Collisions_removed={len(collisions)}\n")
    log_research(f"[SAVED] Collision report -> {collision_path}")


# MULTIMODAL DATA AUDIT & INGESTION
# Build vulnerable/secure pools from OWASP, Big-Vul, and consolidated CSVs.
def gather_diverse_pools():
    log_research(">>> START: MULTIMODAL DATA AUDIT & INGESTION")

    v_pool, s_pool = set(), set()
    ingest_report_rows = []

    raw_counts = {
        "OWASP": {"v": 0, "s": 0},
        "BigVul": {"v": 0, "s": 0},
        "JuiceShopFrontend": {"v": 0, "s": 0},
        "Consolidated": {"v": 0, "s": 0},
    }

    # Pillar 1: OWASP
    log_research("    Processing Pillar 1: OWASP Benchmark...")
    ow_base = DATA_ROOT / "BenchmarkJava"
    if ow_base.exists():
        try:
            expected_csv = list(ow_base.glob("expectedresults*.csv"))[0]
            df_labels = pd.read_csv(expected_csv, comment="#", header=None)
            labels_map = dict(
                zip(
                    df_labels[0].astype(str),
                    df_labels[2].astype(str).str.lower().map({"true": 1, "false": 0}),
                )
            )
            testcode_dir = ow_base / "testcode"
            v_c = s_c = 0

            for f in testcode_dir.glob("*.java"):
                with open(f, "r", encoding="utf-8", errors="ignore") as src:
                    code = clean_code(src.read())
                label = labels_map.get(f.stem, None)
                if label == 1:
                    v_pool.add(code)
                    v_c += 1
                elif label == 0:
                    s_pool.add(code)
                    s_c += 1

            raw_counts["OWASP"]["v"] += v_c
            raw_counts["OWASP"]["s"] += s_c
            log_research(f"    [COMPLETE] OWASP: {v_c}V / {s_c}S")
        except Exception as e:
            log_research(f"    [ERROR] OWASP ingestion: {e}")
    else:
        log_research("    [WARNING] OWASP base folder not found")

    # Pillar 2: Big-Vul
    log_research("    Processing Pillar 2: Big-Vul (CVE Patches)...")
    bv_dir = DATA_ROOT / "bigvul"
    if bv_dir.exists():
        v_c = s_c = 0
        for p in bv_dir.glob("*.parquet"):
            try:
                df_pq = pd.read_parquet(p)
                if "func_before" in df_pq.columns:
                    for code in df_pq["func_before"].dropna().astype(str):
                        v_pool.add(clean_code(code))
                        v_c += 1
                if "func_after" in df_pq.columns:
                    for code in df_pq["func_after"].dropna().astype(str):
                        s_pool.add(clean_code(code))
                        s_c += 1
            except Exception as e:
                log_research(f"    [ERROR] BigVul file {p.name}: {e}")

        raw_counts["BigVul"]["v"] += v_c
        raw_counts["BigVul"]["s"] += s_c
        log_research(
            f"    [COMPLETE] Big-Vul: {v_c}V / {s_c}S integrated from parquet files"
        )
    else:
        log_research("    [WARNING] Big-Vul directory not found")

    # # Pillar 3: Juice Shop Frontend snippets
    # log_research("    Processing Pillar 3: Juice Shop Frontend Snippets...")
    # if JUICE_SHOP_FRONTEND_FILE.exists():
    #     added_v, added_s = ingest_generic_csv(
    #         JUICE_SHOP_FRONTEND_FILE,
    #         v_pool,
    #         s_pool,
    #         "JuiceShopFrontend",
    #         ingest_report_rows,
    #     )
    #     raw_counts["JuiceShopFrontend"]["v"] += added_v
    #     raw_counts["JuiceShopFrontend"]["s"] += added_s
    #     log_research(
    #         f"    [COMPLETE] JuiceShopFrontend: {added_v}V / {added_s}S samples integrated"
    #     )
    # else:
    #     log_research(
    #         f"    [WARNING] Juice Shop frontend CSV not found: {JUICE_SHOP_FRONTEND_FILE}"
    #     )

    # Pillar 3: Consolidated folder CSVs
    log_research("    Processing Pillar 3: Consolidated CSVs...")
    if CONSOLIDATED_DIR.exists():
        v_c = s_c = 0
        for p in CONSOLIDATED_DIR.glob("*.csv"):
            added_v, added_s = ingest_generic_csv(
                p, v_pool, s_pool, "Consolidated", ingest_report_rows
            )
            v_c += added_v
            s_c += added_s

        raw_counts["Consolidated"]["v"] += v_c
        raw_counts["Consolidated"]["s"] += s_c
        log_research(f"    [COMPLETE] Consolidated: {v_c}V / {s_c}S samples integrated")
    else:
        log_research("    [WARNING] Consolidated directory not found")

    # Save file-level ingestion report
    ingest_report_df = pd.DataFrame(ingest_report_rows)
    ingest_report_path = REPORT_FOLDER / "file_ingestion_report.csv"
    ingest_report_df.to_csv(ingest_report_path, index=False)
    log_research(f"[SAVED] File-level ingestion report -> {ingest_report_path}")

    log_research("<<< END: MULTIMODAL DATA AUDIT & INGESTION")
    return v_pool, s_pool, raw_counts


# VALIDATION & REPORT STATS
# Fail fast if pools are too small to build a meaningful dataset.
def validate_pools(v_pool: set, s_pool: set):
    u_v = len(v_pool)
    u_s = len(s_pool)
    log_research(f"STATISTICS: Unique Pool Ready -> {u_v} Vulnerable / {u_s} Secure")
    if u_v < 100 or u_s < 100:
        msg = "One or both pools are too small (<100). Cannot generate meaningful dataset."
        log_research("[FATAL] " + msg)
        raise RuntimeError(msg)


# Save raw-vs-unique pool sizes and estimate duplicates removed.
def save_pool_quality_report(raw_counts: dict, u_v: int, u_s: int):
    raw_v = sum(p["v"] for p in raw_counts.values())
    raw_s = sum(p["s"] for p in raw_counts.values())

    report = pd.DataFrame(
        [
            {"Metric": "Raw_Vulnerable_Added", "Value": raw_v},
            {"Metric": "Raw_Secure_Added", "Value": raw_s},
            {"Metric": "Unique_Vulnerable_Pool", "Value": u_v},
            {"Metric": "Unique_Secure_Pool", "Value": u_s},
            {"Metric": "Estimated_Duplicates_Removed_V", "Value": max(raw_v - u_v, 0)},
            {"Metric": "Estimated_Duplicates_Removed_S", "Value": max(raw_s - u_s, 0)},
            {"Metric": "Unique_Ratio_V", "Value": (u_v / raw_v) if raw_v else 0},
            {"Metric": "Unique_Ratio_S", "Value": (u_s / raw_s) if raw_s else 0},
        ]
    )

    path = REPORT_FOLDER / "pool_quality_report.csv"
    report.to_csv(path, index=False)
    log_research(f"[SAVED] Pool quality report -> {path}")
    return report


# Save pillar-level raw ingestion totals for reporting.
def save_pillar_stats_from_raw(raw_counts: dict):
    rows = []
    for name, stats in raw_counts.items():
        v = stats.get("v", 0)
        s = stats.get("s", 0)
        total = v + s
        rows.append(
            {
                "Pillar": name,
                "Raw_Vulnerable_Added": v,
                "Raw_Secure_Added": s,
                "Raw_Total_Added": total,
                "Raw_Vul_Percentage": (v / total) * 100 if total else 0.0,
            }
        )
    df = pd.DataFrame(rows)
    path = REPORT_FOLDER / "pillar_stats.csv"
    df.to_csv(path, index=False)
    log_research(f"[SAVED] Pillar statistics -> {path}")
    return df


if __name__ == "__main__":
    np.random.seed(42)
    random.seed(42)

    start_time = time.time()
    log_research("=== RESEARCH WORKFLOW INITIATED ===")

    # STEP 1: PRE-AUDIT
    run_pre_audit()

    # STEP 2: INTEGRATION
    v_pool, s_pool, raw_counts = gather_diverse_pools()
    resolve_label_collisions(v_pool, s_pool)
    validate_pools(v_pool, s_pool)

    # Convert to lists once
    v_list = list(v_pool)
    s_list = list(s_pool)

    u_v, u_s = len(v_list), len(s_list)
    save_pillar_stats_from_raw(raw_counts)
    save_pool_quality_report(raw_counts, u_v, u_s)

    # STEP 3: AUGMENTATION
    log_research(f">>> START: DATA AUGMENTATION ({TOTAL_ROWS} samples)")
    sample_batch = None

    for i in range(0, TOTAL_ROWS, CHUNK_SIZE):
        batch_end = min(i + CHUNK_SIZE, TOTAL_ROWS)
        batch_size = batch_end - i

        labels = np.random.choice([0, 1], size=batch_size)
        texts = [random.choice(v_list if l == 1 else s_list) for l in labels]

        results = Parallel(n_jobs=CPU_CORES)(
            delayed(process_text_worker)(t) for t in texts
        )

        df_batch = pd.DataFrame(results)
        df_batch["raw_text"] = texts
        df_batch["label"] = labels

        df_batch.to_csv(
            MASTER_FILE,
            index=False,
            mode="w" if i == 0 else "a",
            header=(i == 0),
        )

        if i == 0:
            sample_batch = df_batch.copy()

        log_research(
            f"    Augmentation Progress: {batch_end}/{TOTAL_ROWS} ({(batch_end / TOTAL_ROWS) * 100:.2f}%)"
        )

        del df_batch
        gc.collect()

    log_research("<<< END: DATA AUGMENTATION")

    # STEP 4: REPORT GRAPHS & STATS
    log_research(">>> START: REPORT GRAPHICS & STATISTICS GENERATION")

    if sample_batch is None or sample_batch.empty:
        log_research("[WARNING] sample_batch is empty; skipping visualizations.")
    else:
        missing = sample_batch.isna().mean().sort_values(ascending=False)
        miss_df = pd.DataFrame(
            {"Column": missing.index, "Missing_Ratio": missing.values}
        )
        miss_path = REPORT_FOLDER / "sample_quality_report.csv"
        miss_df.to_csv(miss_path, index=False)
        log_research(f"[SAVED] Sample quality report -> {miss_path}")

        # 4.1 Class distribution
        class_counts = sample_batch["label"].value_counts().sort_index()
        class_stats_df = pd.DataFrame(
            {
                "Label": [0, 1],
                "Class_Name": ["Secure (0)", "Vulnerable (1)"],
                "Count": [class_counts.get(0, 0), class_counts.get(1, 0)],
            }
        )
        class_stats_path = REPORT_FOLDER / "class_distribution_sample.csv"
        class_stats_df.to_csv(class_stats_path, index=False)
        log_research(f"[SAVED] Class distribution (sample batch) -> {class_stats_path}")

        plt.figure(figsize=(6, 4))
        sns.barplot(
            x=["Secure (0)", "Vulnerable (1)"],
            y=[class_counts.get(0, 0), class_counts.get(1, 0)],
        )
        plt.title("Class Distribution (Sample Batch)")
        plt.ylabel("Count")
        plt.xlabel("Class")
        plt.tight_layout()
        plt.savefig(REPORT_FOLDER / "class_distribution_sample.png")
        plt.close()

        # 4.2 Entropy KDE
        plt.figure(figsize=(10, 5))
        sns.kdeplot(data=sample_batch, x="shannon_entropy", hue="label", fill=True)
        plt.title("Entropy Distribution: Secure (0) vs Vulnerable (1)")
        plt.xlabel("Shannon Entropy (bits)")
        plt.tight_layout()
        plt.savefig(REPORT_FOLDER / "vulnerability_entropy_proof.png")
        plt.close()

        # 4.3 Text length distribution
        plt.figure(figsize=(10, 5))
        sns.histplot(
            data=sample_batch,
            x="text_length",
            hue="label",
            bins=50,
            element="step",
            stat="density",
            common_norm=False,
        )
        plt.title("Text Length Distribution by Class (Sample Batch)")
        plt.xlabel("Text Length (characters)")
        plt.tight_layout()
        plt.savefig(REPORT_FOLDER / "text_length_distribution.png")
        plt.close()

        # 4.4 Correlation matrix
        numeric_cols = sample_batch.drop(
            columns=["raw_text", "semantic_text"], errors="ignore"
        ).select_dtypes(include=[np.number])
        corr = numeric_cols.corr()
        corr_path = REPORT_FOLDER / "feature_correlation_matrix.csv"
        corr.to_csv(corr_path)
        log_research(f"[SAVED] Correlation matrix -> {corr_path}")

        plt.figure(figsize=(12, 10))
        sns.heatmap(corr, annot=True, cmap="RdYlGn", fmt=".2f")
        plt.title("Multimodal Feature Correlation Matrix (Sample Batch)")
        plt.tight_layout()
        plt.savefig(REPORT_FOLDER / "feature_correlation.png")
        plt.close()

        # 4.5 Descriptive stats by class
        desc_stats = numeric_cols.groupby(sample_batch["label"]).describe().transpose()
        desc_path = REPORT_FOLDER / "numeric_feature_descriptive_stats_by_class.csv"
        desc_stats.to_csv(desc_path)
        log_research(
            f"[SAVED] Numeric feature descriptive stats by class -> {desc_path}"
        )

    log_research("<<< END: REPORT GRAPHICS & STATISTICS GENERATION")

    duration = (time.time() - start_time) / 60
    log_research(f"=== WORKFLOW COMPLETE | TOTAL TIME: {duration:.2f} MINS ===")
