import re
import pandas as pd
from consolidation.modules.config import C
from consolidation.modules.logger import log
from consolidation.modules.utils import safe_read_csv

TARGET_EXT = {".ts", ".js", ".html", ".scss"}
FRONTEND_ROOT = C.JUICE_REPO / "frontend" / "src"

DANGER = [
    r"\binnerHTML\b",
    r"document\.write",
    r"\beval\s*\(",
    r"setTimeout\s*\(\s*['\"]",
    r"setInterval\s*\(\s*['\"]",
    r"bypassSecurityTrust(Html|Style|Script|Url|ResourceUrl)",
    r"\bDomSanitizer\b",
    r"\[\s*innerHTML\s*\]",
    r"on(error|load|click)\s*=",
    r"<\s*script\b",
]
HARD_KEYS = [
    "innerHTML",
    "document.write",
    "eval(",
    "setTimeout(",
    "setInterval(",
    "bypassSecurityTrust",
    "DomSanitizer",
    "[innerHTML]",
    "onerror=",
    "onload=",
    "<script",
]

SNIP = 900
MAX_CLEAN_PER_FILE = 6
MAX_HN_PER_FILE = 6
HN_RATIO = 0.45


def _chunks(text: str):
    return [
        text[i : i + SNIP].strip()
        for i in range(0, len(text), SNIP)
        if len(text[i : i + SNIP].strip()) > 30
    ]


def _has_any(s: str, keys):
    s = s.lower()
    return any(k.lower() in s for k in keys)


def _hardneg_ok(sn: str):
    if not _has_any(sn, HARD_KEYS):
        return False
    red = [
        r"\beval\s*\(",
        r"document\.write",
        r"\.innerHTML\s*=",
        r"<\s*script\b[^>]*>",
    ]
    if any(re.search(p, sn, flags=re.I) for p in red):
        return False
    markers = [
        "//",
        "/*",
        "*/",
        "<!--",
        "-->",
        "#",
        "describe(",
        "it(",
        "test(",
        "expect(",
    ]
    if any(m in sn for m in markers):
        return True
    if any(x in sn for x in ["'innerHTML'", '"innerHTML"', "'<script'", '"<script"']):
        return True
    return False


def ensure_juice_shop_safe(step: dict):
    """
    Builds:
      - JUICE_HARDNEG (safe, hard negatives)
      - JUICE_SAFE (safe, clean)
      - JUICE_COMBINED (vuln + safe) OR vuln-only if repo missing

    IMPORTANT FIX:
      If the JuiceShop repo is missing, we still produce JUICE_COMBINED using the vuln CSV (if present),
      so your juice_shop_frontend.csv still gets ingested into consolidation.
    """
    C.JUICE_OUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- VULN (optional) ---
    df_v = pd.DataFrame(columns=["raw_text", "label"])
    n_v = 0
    vuln_present = False

    if C.JUICE_VULN.exists():
        df_v0 = safe_read_csv(C.JUICE_VULN)
        if df_v0 is None or df_v0.empty:
            log(f"[WARNING] juice_shop_frontend.csv unreadable/empty: {C.JUICE_VULN}")
        elif "raw_text" not in df_v0.columns:
            log(
                "[WARNING] juice_shop_frontend.csv missing raw_text (expected column: raw_text)"
            )
        else:
            df_v = df_v0[["raw_text"]].dropna()
            df_v["label"] = 1
            n_v = len(df_v)
            vuln_present = True
    else:
        log(f"[WARNING] Missing vuln snippets: {C.JUICE_VULN}")

    # --- REPO check (optional now) ---
    if not FRONTEND_ROOT.exists():
        log(f"[WARNING] JuiceShop repo missing: {FRONTEND_ROOT}")

        # If vuln exists, still generate combined (vuln-only) so ingestion can proceed.
        if vuln_present and len(df_v) > 0:
            df_v.to_csv(C.JUICE_COMBINED, index=False)
            step["outputs"].append(str(C.JUICE_COMBINED))
            step["stats"]["combined_total"] = int(len(df_v))
            step["stats"]["vuln_present"] = True
            step["stats"]["vuln_rows"] = int(n_v)
            step["stats"]["safe_target"] = 0
            log(
                f"[SAVED] JuiceShop combined (VULN-ONLY, repo missing) -> {C.JUICE_COMBINED}"
            )
        return

    files = [
        f
        for f in FRONTEND_ROOT.rglob("*")
        if f.is_file() and f.suffix.lower() in TARGET_EXT
    ]

    # If vuln exists, match safe size to vuln count; else produce a default safe-only set
    DEFAULT_SAFE_TARGET = getattr(C, "JUICE_SAFE_TARGET", 20000)
    target_safe = n_v if n_v > 0 else DEFAULT_SAFE_TARGET
    target_hn = int(target_safe * HN_RATIO)
    target_clean = max(0, target_safe - target_hn)

    # --- HARDNEG SAFE ---
    hn_rows, per = [], {}
    for f in files:
        try:
            txt = f.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if not _has_any(txt, HARD_KEYS):
            continue
        rel = str(f.relative_to(C.JUICE_REPO)).replace("\\", "/")
        per.setdefault(rel, 0)
        for sn in _chunks(txt):
            if per[rel] >= MAX_HN_PER_FILE:
                break
            if _hardneg_ok(sn):
                hn_rows.append({"raw_text": sn, "label": 0})
                per[rel] += 1
        if len(hn_rows) >= target_hn * 2:
            break

    df_hn = pd.DataFrame(hn_rows).drop_duplicates(subset=["raw_text"])
    if len(df_hn) > target_hn:
        df_hn = df_hn.sample(n=target_hn, random_state=42)
    df_hn.to_csv(C.JUICE_HARDNEG, index=False)
    step["outputs"].append(str(C.JUICE_HARDNEG))
    step["stats"]["hardneg_safe"] = int(len(df_hn))

    # --- CLEAN SAFE ---
    safe_rows, per2 = [], {}
    for f in files:
        try:
            txt = f.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if any(re.search(p, txt, flags=re.I) for p in DANGER):
            continue
        rel = str(f.relative_to(C.JUICE_REPO)).replace("\\", "/")
        per2.setdefault(rel, 0)
        for sn in _chunks(txt):
            if per2[rel] >= MAX_CLEAN_PER_FILE:
                break
            if _has_any(sn, HARD_KEYS):
                continue
            safe_rows.append({"raw_text": sn, "label": 0})
            per2[rel] += 1
        if len(safe_rows) >= target_clean * 2:
            break

    df_s = pd.DataFrame(safe_rows).drop_duplicates(subset=["raw_text"])
    if len(df_s) > target_clean:
        df_s = df_s.sample(n=target_clean, random_state=42)
    df_s.to_csv(C.JUICE_SAFE, index=False)
    step["outputs"].append(str(C.JUICE_SAFE))
    step["stats"]["clean_safe"] = int(len(df_s))

    # --- SAFE MERGE ---
    df_safe = pd.concat([df_s, df_hn], ignore_index=True).drop_duplicates(
        subset=["raw_text"]
    )
    if len(df_safe) > target_safe:
        df_safe = df_safe.sample(n=target_safe, random_state=42)

    # --- COMBINED ---
    if vuln_present and len(df_v) > 0:
        df_comb = pd.concat([df_v, df_safe], ignore_index=True).drop_duplicates(
            subset=["raw_text"]
        )
    else:
        df_comb = df_safe.copy()

    df_comb.to_csv(C.JUICE_COMBINED, index=False)
    step["outputs"].append(str(C.JUICE_COMBINED))
    step["stats"]["combined_total"] = int(len(df_comb))
    step["stats"]["vuln_present"] = bool(vuln_present)
    step["stats"]["vuln_rows"] = int(n_v)
    step["stats"]["safe_target"] = int(target_safe)

    log(f"[SAVED] JuiceShop safe/hardneg/combined -> {C.JUICE_OUT_DIR}")
