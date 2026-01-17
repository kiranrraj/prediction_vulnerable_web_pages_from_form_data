import os
import re
import subprocess
from pathlib import Path
import pandas as pd

# -------- CONFIG --------
REPO_URL = "https://github.com/WebGoat/WebGoat.git"
ROOT = Path(r"D:\mca_main_projects")  # change if needed
OUT_DIR = ROOT / "datasets" / "external"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLONE_DIR = OUT_DIR / "WebGoat"
OUTPUT_CSV = OUT_DIR / "webgoat_frontend_snippets.csv"

# File types that often contain frontend code/templates
EXTS = {".html", ".js", ".jsp", ".ts", ".tsx", ".ftl", ".vm", ".mustache"}

# Keywords to bias towards client-side / XSS lessons
FRONTEND_KEYWORDS = [
    "xss",
    "cross site scripting",
    "client side",
    "dom",
    "javascript",
    "innerhtml",
    "document.write",
    "onerror",
    "onclick",
    "script",
]


def git_clone_or_pull():
    if not CLONE_DIR.exists():
        print(f"[CLONE] {REPO_URL} -> {CLONE_DIR}")
        subprocess.check_call(["git", "clone", REPO_URL, str(CLONE_DIR)])
    else:
        print(f"[PULL] Updating existing repo at {CLONE_DIR}")
        subprocess.check_call(["git", "-C", str(CLONE_DIR), "pull", "--ff-only"])


def is_frontend_like(text: str) -> bool:
    t = text.lower()
    return any(
        k in t
        for k in [
            "<script",
            "<form",
            "<input",
            "<textarea",
            "<select",
            "onclick",
            "onerror",
            "innerhtml",
            "document.write",
            "eval(",
            "settimeout(",
        ]
    )


def keyword_match(path: Path, text: str) -> bool:
    blob = str(path).lower() + "\n" + text.lower()
    return any(k in blob for k in FRONTEND_KEYWORDS)


def chunk_text(text: str, max_len: int = 1200):
    """Split big files into manageable chunks."""
    text = text.strip()
    if len(text) <= max_len:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + max_len])
        start += max_len
    return chunks


def extract_snippets():
    rows = []
    for p in CLONE_DIR.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in EXTS:
            continue

        try:
            content = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue

        if not keyword_match(p, content):
            continue

        # Keep only frontend-ish content to avoid tons of noise
        if not is_frontend_like(content):
            continue

        # Heuristic label:
        # WebGoat is "intentionally vulnerable", but templates can include both.
        # We'll label as "unknown" and let you decide:
        #  - Use these as vuln pool seeds OR
        #  - Manually split using additional heuristics later
        label = -1

        # Optional: slightly better heuristic labeling:
        lower_path = str(p).lower()
        if "mitigat" in lower_path or "safe" in lower_path or "fix" in lower_path:
            label = 0
        elif (
            "xss" in lower_path or "cross-site" in lower_path or "client" in lower_path
        ):
            label = 1

        for chunk in chunk_text(content):
            rows.append(
                {
                    "source": "webgoat",
                    "file_path": str(p.relative_to(CLONE_DIR)),
                    "raw_text": chunk,
                    "label": label,  # 1=vuln-ish, 0=safe-ish, -1=unknown
                }
            )

    df = pd.DataFrame(rows).drop_duplicates(subset=["file_path", "raw_text"])
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"[SAVED] {OUTPUT_CSV} rows={len(df):,}")
    print(df["label"].value_counts(dropna=False).to_dict())


def main():
    git_clone_or_pull()
    extract_snippets()


if __name__ == "__main__":
    main()
