# scripts/webgoat_frontend_dataset_builder.py
from __future__ import annotations

import re
import subprocess
from pathlib import Path
import pandas as pd

ROOT = Path(r"D:\mca_main_projects")
DATASETS = ROOT / "datasets"
OUT_DIR = DATASETS / "consolidated"
OUT_DIR.mkdir(parents=True, exist_ok=True)

REPO_DIR = DATASETS / "webgoat_repo"
REPO_URL = "https://github.com/WebGoat/WebGoat"

OUT_CSV = OUT_DIR / "webgoat_frontend_labeled.csv"

# scan more file types: WebGoat has a lot of templates/resources
FRONT_EXT = {
    ".html",
    ".htm",
    ".jsp",
    ".jspx",
    ".ftl",
    ".mustache",
    ".hbs",
    ".js",
    ".ts",
    ".jsx",
    ".tsx",
    ".css",
    ".scss",
    ".json",
    ".yml",
    ".yaml",
    ".md",
}

MAX_CHARS = 16000

# -----------------------------
# Pattern sets (scored labeling)
# -----------------------------

# VERY strong "unsafe rendering" / XSS-ish signals
STRONG_VULN = [
    r"\bdangerouslySetInnerHTML\b",
    r"\binnerHTML\s*=",
    r"\bouterHTML\s*=",
    r"\bdocument\.write\s*\(",
    r"\beval\s*\(",
    r"\bnew\s+Function\s*\(",
    r"\bjavascript\s*:",
    r"\bon\w+\s*=",  # onclick= onerror= ...
    r"<script\b",
]

# Weak vuln cues (WebGoat often teaches via lesson text/markdown/templates)
WEAK_VULN = [
    r"\bxss\b",
    r"\bcross[-\s]?site\s+scripting\b",
    r"\bpayload\b",
    r"\battack\b",
    r"\bmalicious\b",
    r"\binject\b",
    r"\breflected\b",
    r"\bstored\b",
    r"\bdom\s*xss\b",
    r"\bscript\s*alert\b",
    r"\balert\s*\(",
    r"\blocation\.(hash|search)\b",
    r"\bdocument\.cookie\b",
]

# Strong safe signals
STRONG_SAFE = [
    r"\bDOMPurify\.sanitize\s*\(",
    r"\bencodeURIComponent\s*\(",
    r"\bcreateTextNode\s*\(",
    r"\btextContent\s*=",
    r"\binnerText\s*=",
]

# Weak safe cues (common in Java-based teaching apps)
WEAK_SAFE = [
    r"\besapi\b",
    r"\bencodeforhtml\b",
    r"\bencodeforhtmlattribute\b",
    r"\bhtml-escape\b",
    r"\bescapehtml\b",
    r"\bsanitize\b",
    r"\boutput\s+encoding\b",
    r"\bcsp\b",
    r"\bcontent-security-policy\b",
]

RE_STRONG_VULN = re.compile("|".join(STRONG_VULN), re.IGNORECASE)
RE_WEAK_VULN = re.compile("|".join(WEAK_VULN), re.IGNORECASE)
RE_STRONG_SAFE = re.compile("|".join(STRONG_SAFE), re.IGNORECASE)
RE_WEAK_SAFE = re.compile("|".join(WEAK_SAFE), re.IGNORECASE)


# scan typical WebGoat UI roots (expanded)
def is_frontend_folder(p: Path) -> bool:
    s = str(p).replace("\\", "/").lower()
    return any(
        k in s
        for k in [
            "/src/main/resources/static/",
            "/src/main/resources/templates/",
            "/src/main/webapp/",
            "/webgoat-server/src/main/resources/static/",
            "/webgoat-server/src/main/resources/templates/",
            "/webgoat-lessons/",
            "/src/main/resources/",
        ]
    )


def git_clone_or_update():
    if not REPO_DIR.exists():
        print(f"[CLONE] {REPO_URL} -> {REPO_DIR}")
        subprocess.check_call(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)])
    else:
        print(f"[UPDATE] {REPO_DIR}")
        subprocess.check_call(["git", "-C", str(REPO_DIR), "pull", "--ff-only"])


def read_text_file(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""


def score_text(txt: str) -> tuple[int, int]:
    """
    Return (vuln_score, safe_score)
    """
    v = 0
    s = 0

    # strong signals
    if RE_STRONG_VULN.search(txt):
        v += 3
    if RE_STRONG_SAFE.search(txt):
        s += 3

    # weak signals: add 1 per "category hit" (not per match) to avoid overcounting long docs
    if RE_WEAK_VULN.search(txt):
        v += 1
    if RE_WEAK_SAFE.search(txt):
        s += 1

    return v, s


def label_text(txt: str) -> int | None:
    """
    Relaxed labeling:
    - if vuln_score >= 2 and vuln > safe => label 1
    - if safe_score >= 2 and safe > vuln => label 0
    - if vuln_score >= 3 and safe_score == 0 => label 1
    - if safe_score >= 3 and vuln_score == 0 => label 0
    Otherwise: None (skip)
    """
    if not txt:
        return None

    v, s = score_text(txt)

    if v >= 3 and s == 0:
        return 1
    if s >= 3 and v == 0:
        return 0

    if v >= 2 and v > s:
        return 1
    if s >= 2 and s > v:
        return 0

    return None


def main():
    git_clone_or_update()

    rows = []
    scanned_files = 0
    kept_files = 0

    for p in REPO_DIR.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in FRONT_EXT:
            continue
        if not is_frontend_folder(p):
            continue

        scanned_files += 1
        txt = read_text_file(p)
        if not txt:
            continue

        txt = txt.strip()
        if len(txt) > MAX_CHARS:
            txt = txt[:MAX_CHARS]

        lab = label_text(txt)
        if lab is None:
            continue

        rows.append(
            {
                "text": txt,
                "raw_text": txt,
                "label": int(lab),
                "domain": "frontend",
                "source": f"webgoat::{p.relative_to(REPO_DIR)}",
            }
        )
        kept_files += 1

    df = pd.DataFrame(rows)
    if df.empty:
        print("[ERROR] Still no rows created. Two fixes to try:")
        print("  1) Remove the is_frontend_folder() check and scan whole repo.")
        print("  2) Lower thresholds in label_text(): use v>=1 or s>=1.")
        return

    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    df.to_csv(OUT_CSV, index=False)

    print(
        f"[DONE] scanned_files={scanned_files}, kept_files={kept_files}, rows={len(df)} -> {OUT_CSV}"
    )
    print("[LABELS]", df["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
