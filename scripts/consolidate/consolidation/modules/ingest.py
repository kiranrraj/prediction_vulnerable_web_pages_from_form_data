# consolidation/modules/ingest.py
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any
import json
import re
import pandas as pd

from consolidation.modules.utils import safe_read_csv, coerce_label

# broad aliases
TEXT_COLS = {
    "text",
    "raw_text",
    "content",
    "html",
    "code",
    "snippet",
    "body",
    "payload",
    "form",
    "sentence",
    "source",
    "input",
    "prompt",
    "instruction",
    "question",
    "func",
    "function",
    "method",
    "statement",
    "example",
    "data",
    "func_before",
    "func_after",
    "vulnerable_code",
    "safe_code",
    "vuln_code",
    "secure_code",
    "insecure_code",
    "code snippet",
    "code_snippet",
}

LABEL_COLS = {
    "label",
    "is_vulnerable",
    "vulnerable",
    "vuln",
    "target",
    "class",
    "y",
    "risk",
    "severity",
    "ground_truth",
    "gt",
    "is_vuln",
    "is_safe",
    "safety",
}

DOMAIN_COLS = {"domain"}

# --- FRONTEND signals (HTML/templates/JS/SPA) ---
_HTML_TAG_RE = re.compile(
    r"<\s*(form|input|textarea|select|button|html|body|script|div|span|a|img)\b",
    re.IGNORECASE,
)

_TEMPLATE_RE = re.compile(
    r"(\{\{[^}]+\}\})|(<%=?\s*[^%]+%>)|(\{\%\s*[^%]+\%\})",
    re.IGNORECASE,
)

_FRONTEND_JS_RE = re.compile(
    r"""
    (on(click|submit|load|error|change|input)\s*=) |
    (addEventListener\s*\() |
    (document\.(getElementById|querySelector|querySelectorAll|getElementsBy)) |
    (\bwindow\.\w+) |
    (\binnerHTML\b|\bouterHTML\b|dangerouslySetInnerHTML|\bv-html\b|\bng-bind-html\b) |
    (\bReact\b|\bVue\b|\bAngular\b|\bSvelte\b) |
    (\buseState\b|\buseEffect\b) |
    (\bfetch\s*\(|\baxios\.) |
    (\blocalStorage\b|\bsessionStorage\b) |
    (\blocation\.(hash|search)\b)
    """,
    re.IGNORECASE | re.VERBOSE,
)

# --- BACKEND signals (Java/C#/Python/SQL/server frameworks) ---
_BACKEND_RE = re.compile(
    r"""
    (\bpackage\s+[a-z0-9_.]+;) |
    (\bimport\s+(java|javax|org|springframework|jakarta)\.) |
    (\bpublic\s+class\b|\bclass\s+\w+) |
    (\b@RestController\b|\b@Controller\b|\b@RequestMapping\b) |
    (\bdef\s+\w+\s*\(|\bfrom\s+\w+\s+import\b) |
    (\bSELECT\b|\bINSERT\b|\bUPDATE\b|\bDELETE\b)\s+.*\bFROM\b |
    (\bPreparedStatement\b|\bResultSet\b|\bEntityManager\b) |
    (\b@Request\b|\bResponse\b|\bServlet\b|\bFilter\b)
    """,
    re.IGNORECASE | re.VERBOSE | re.DOTALL,
)


def _frontend_score(t: str) -> int:
    score = 0
    if _HTML_TAG_RE.search(t):
        score += 3
    if _TEMPLATE_RE.search(t):
        score += 2
    if _FRONTEND_JS_RE.search(t):
        score += 2
    return score


def _backend_score(t: str) -> int:
    score = 0
    if _BACKEND_RE.search(t):
        score += 3
    # a few extra cheap hints (kept small so we don’t misclassify JS with “select”)
    low = t.lower()
    if "spring" in low or "hibernate" in low or "servlet" in low:
        score += 1
    return score


def detect_domain(text: str) -> str:
    """
    Frontend-vs-backend detection with scoring.
    - Strong HTML => frontend
    - Otherwise compare scores (frontend wins ties if it has any signal)
    """
    if not text:
        return "backend"

    t = str(text)
    fs = _frontend_score(t)
    bs = _backend_score(t)

    if fs >= 3:
        return "frontend"
    if bs > fs:
        return "backend"
    if fs > 0:
        return "frontend"
    return "backend"


def _lower_col_map(df: pd.DataFrame) -> Dict[str, str]:
    return {c.strip().lower(): c for c in df.columns}


def detect_text_label_columns(
    df: pd.DataFrame,
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    cols = _lower_col_map(df)
    text_col = None
    label_col = None
    domain_col = None

    for k in TEXT_COLS:
        if k in cols:
            text_col = cols[k]
            break

    for k in LABEL_COLS:
        if k in cols:
            label_col = cols[k]
            break

    for k in DOMAIN_COLS:
        if k in cols:
            domain_col = cols[k]
            break

    return text_col, label_col, domain_col


def _normalize_domain(v: str) -> Optional[str]:
    if not v:
        return None
    s = str(v).strip().lower()
    if s in {"frontend", "front", "fe", "client"}:
        return "frontend"
    if s in {"backend", "back", "be", "server"}:
        return "backend"
    return None


# CSV ingestion supports text + label, vuln-only datasets
def ingest_csv(path: Path, debug: bool = True) -> pd.DataFrame:
    df = safe_read_csv(path)
    if df is None or df.empty:
        if debug:
            print(f"[SKIP_EMPTY] {path.name}")
        return pd.DataFrame(columns=["text", "label", "domain", "source"])

    cols = _lower_col_map(df)

    # 1) Normal case: text + label (+ optional domain)
    text_col, label_col, domain_col = detect_text_label_columns(df)
    if text_col and label_col:
        out = pd.DataFrame()
        out["text"] = df[text_col].astype(str).fillna("")
        out["label"] = df[label_col].apply(coerce_label)
        out = out.dropna(subset=["label"])
        out["label"] = out["label"].astype(int)
        out = out[out["text"].str.len() > 0]

        # If the dataset already provides a domain column, trust it (very important for WebGoat/JuiceShop builders)
        if domain_col:
            dom = df[domain_col].apply(_normalize_domain)
            out["domain"] = dom
            # fill unknown/invalid domains via detection
            mask = out["domain"].isna()
            if mask.any():
                out.loc[mask, "domain"] = out.loc[mask, "text"].apply(detect_domain)
        else:
            out["domain"] = out["text"].apply(detect_domain)

        out["source"] = path.name
        return out[["text", "label", "domain", "source"]]

    # 2) CVEFixes: code + safety
    if ("code" in cols) and ("safety" in cols):
        code_c = cols["code"]
        safety_c = cols["safety"]
        out = pd.DataFrame()
        out["text"] = df[code_c].astype(str).fillna("")
        out["label"] = df[safety_c].apply(coerce_label)
        out = out.dropna(subset=["label"])
        out["label"] = out["label"].astype(int)
        out = out[out["text"].str.len() > 0]
        out["domain"] = out["text"].apply(detect_domain)
        out["source"] = path.name
        return out[["text", "label", "domain", "source"]]

    # 3) Vulnerable-only datasets
    vuln_only_text = None
    if "insecure_code" in cols:
        vuln_only_text = cols["insecure_code"]
    elif "code snippet" in cols:
        vuln_only_text = cols["code snippet"]
    elif "code_snippet" in cols:
        vuln_only_text = cols["code_snippet"]

    has_vuln_type = any(
        k in cols
        for k in [
            "vulnerability",
            "vulnerability type",
            "vulnerability_type",
            "cwe",
            "cwe_id",
            "cwe id",
        ]
    )

    if vuln_only_text and has_vuln_type:
        out = pd.DataFrame()
        out["text"] = df[vuln_only_text].astype(str).fillna("")
        out = out[out["text"].str.len() > 0]
        out["label"] = 1
        out["domain"] = out["text"].apply(detect_domain)
        out["source"] = path.name
        return out[["text", "label", "domain", "source"]]

    if debug:
        print(f"[SKIP_SCHEMA] {path.name} columns={list(df.columns)[:40]}")
    return pd.DataFrame(columns=["text", "label", "domain", "source"])


# JSONL ingestion
def ingest_jsonl(path: Path, debug: bool = True) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue

            # labeled rows
            text = None
            for k in ["text", "raw_text", "content", "html", "code", "prompt"]:
                if k in obj and obj[k] is not None:
                    s = str(obj[k]).strip()
                    if s:
                        text = s
                        break

            lab = None
            for k in ["label", "is_vulnerable", "vulnerable", "target", "y", "safety"]:
                if k in obj:
                    lab = coerce_label(obj[k])
                    break

            dom = None
            if "domain" in obj:
                dom = _normalize_domain(obj.get("domain"))

            if text and lab is not None:
                rows.append(
                    {
                        "text": text,
                        "label": int(lab),
                        "domain": dom or detect_domain(text),
                        "source": path.name,
                    }
                )
                continue

            # DPO style: chosen/rejected
            chosen = obj.get("chosen")
            rejected = obj.get("rejected")

            if chosen and isinstance(chosen, str) and chosen.strip():
                t = chosen.strip()
                rows.append(
                    {
                        "text": t,
                        "label": 0,
                        "domain": detect_domain(t),
                        "source": path.name,
                    }
                )

            if rejected and isinstance(rejected, str) and rejected.strip():
                t = rejected.strip()
                rows.append(
                    {
                        "text": t,
                        "label": 1,
                        "domain": detect_domain(t),
                        "source": path.name,
                    }
                )

    if not rows:
        if debug:
            print(f"[SKIP_JSONL] {path.name}: no usable rows found")
        return pd.DataFrame(columns=["text", "label", "domain", "source"])

    return pd.DataFrame(rows)[["text", "label", "domain", "source"]]


def ingest_any(path: Path, debug: bool = True) -> pd.DataFrame:
    suf = path.suffix.lower()
    if suf == ".csv":
        return ingest_csv(path, debug=debug)
    if suf == ".jsonl" or path.name.lower().endswith(".jsonl"):
        return ingest_jsonl(path, debug=debug)
    return pd.DataFrame(columns=["text", "label", "domain", "source"])
