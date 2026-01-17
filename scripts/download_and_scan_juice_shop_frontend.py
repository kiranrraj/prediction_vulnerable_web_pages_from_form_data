# scripts/download_and_scan_juice_shop_frontend.py
from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Iterable
import pandas as pd

ROOT = Path(r"D:\mca_main_projects")
DATASETS = ROOT / "datasets"
EXTERNAL = DATASETS / "external"
EXTERNAL.mkdir(parents=True, exist_ok=True)

REPO_URL = "https://github.com/juice-shop/juice-shop.git"
REPO_DIR = EXTERNAL / "JuiceShop"

OUT_DIR = DATASETS / "consolidated"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_CSV = OUT_DIR / "juice_shop_frontend.csv"

FRONT_EXT = {".html", ".htm", ".js", ".ts", ".jsx", ".tsx", ".json", ".css", ".scss"}

MAX_CHARS_PER_FILE = 22000

# strong vuln signals
VULN_PATTERNS = [
    r"\binnerHTML\s*=",
    r"\bouterHTML\s*=",
    r"\bdangerouslySetInnerHTML\b",
    r"\bdocument\.write\s*\(",
    r"\beval\s*\(",
    r"\bnew\s+Function\s*\(",
    r"\bsetTimeout\s*\(\s*['\"]",
    r"\bsetInterval\s*\(\s*['\"]",
    r"\bon\w+\s*=",
    r"<script\b",
    r"javascript\s*:",
    r"\blocation\.(hash|search)\b",
    r"\bdocument\.cookie\b",
]
VULN_RE = re.compile("|".join(VULN_PATTERNS), re.IGNORECASE)

# strong safe signals
SAFE_PATTERNS = [
    r"\bDOMPurify\.sanitize\s*\(",
    r"\bsanitize(Html|HTML)?\s*\(",
    r"\bescape(Html|HTML)?\s*\(",
    r"\bencodeURIComponent\s*\(",
    r"\bencodeURI\s*\(",
    r"\btextContent\s*=",
    r"\binnerText\s*=",
    r"\bcreateTextNode\s*\(",
]
SAFE_RE = re.compile("|".join(SAFE_PATTERNS), re.IGNORECASE)


def git_clone_or_update():
    if not REPO_DIR.exists():
        print(f"[CLONE] {REPO_URL} -> {REPO_DIR}")
        subprocess.check_call(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)])
    else:
        print(f"[UPDATE] {REPO_DIR}")
        subprocess.check_call(["git", "-C", str(REPO_DIR), "pull", "--ff-only"])


def scan_roots() -> list[Path]:
    """
    Juice Shop structure can change; scan common frontend roots.
    """
    candidates = [
        REPO_DIR / "frontend" / "src",
        REPO_DIR / "src",
        REPO_DIR / "client" / "src",
        REPO_DIR / "app" / "src",
    ]
    roots = [p for p in candidates if p.exists()]
    if roots:
        return roots
    return [REPO_DIR]  # fallback


def read_text(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""


def chunk_lines(text: str, *, window: int = 20, stride: int = 10) -> Iterable[str]:
    """
    Split file into overlapping line windows (helps produce multiple samples per file).
    """
    lines = text.splitlines()
    if not lines:
        return
    n = len(lines)
    i = 0
    while i < n:
        block = "\n".join(lines[i : min(n, i + window)]).strip()
        if block:
            yield block
        i += stride


def label_snippet(sn: str) -> int | None:
    """
    Return:
      1 for strong vuln
      0 for strong safe
      None for unsure (skip)
    """
    v = bool(VULN_RE.search(sn))
    s = bool(SAFE_RE.search(sn))

    if v and not s:
        return 1
    if s and not v:
        return 0
    return None


def main():
    git_clone_or_update()

    rows = []
    scanned_files = 0
    kept_rows = 0

    roots = scan_roots()

    for root in roots:
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            if p.suffix.lower() not in FRONT_EXT:
                continue

            scanned_files += 1
            txt = read_text(p)
            if not txt:
                continue

            txt = txt.strip()
            if len(txt) > MAX_CHARS_PER_FILE:
                txt = txt[:MAX_CHARS_PER_FILE]

            rel = str(p.relative_to(REPO_DIR)).replace("\\", "/")

            for sn in chunk_lines(txt, window=24, stride=12):
                lab = label_snippet(sn)
                if lab is None:
                    continue

                rows.append(
                    {
                        "text": sn,
                        "raw_text": sn,
                        "label": int(lab),
                        "domain": "frontend",
                        "source": f"juiceshop::{rel}",
                    }
                )
                kept_rows += 1

    df = pd.DataFrame(rows)
    if df.empty:
        print("[ERROR] No rows produced. Try relaxing SAFE/VULN regex.")
        return

    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    df.to_csv(OUT_CSV, index=False)

    print(f"[SAVED] {OUT_CSV} scanned_files={scanned_files}, rows={len(df):,}")
    print(df["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
