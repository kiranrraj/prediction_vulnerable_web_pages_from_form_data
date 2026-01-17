# scripts\test_data_generation.py
import pandas as pd
import json
import re
import random
import numpy as np
import scipy.stats
from pathlib import Path
from hybrid_research_core import NUMERICAL_FEATURES

ROOT_PATH = Path(r"D:\mca_main_projects")
CONSOLIDATED_FOLDER = ROOT_PATH / "datasets" / "consolidated"
TEST_FOLDER = ROOT_PATH / "datasets" / "test"
TEST_FOLDER.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = TEST_FOLDER / "real_world_test_expanded.csv"

RANDOM_STATE = 42
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

N_PER_CLASS_FRONTEND = 800
N_PER_CLASS_BACKEND = 800


def calculate_entropy(s: str) -> float:
    if not s:
        return 0.0
    data = str(s).encode("utf-8", errors="ignore")
    counts = np.bincount(np.frombuffer(data, dtype=np.uint8))
    probs = counts[counts > 0] / len(data)
    return float(scipy.stats.entropy(probs, base=2))


def extract_semantic_text(text: str) -> str:
    found = re.findall(
        r'(?:placeholder|label|value|name|id)=["\'](.*?)["\']', str(text), re.I
    )
    return " ".join(found) if found else "none"


def extract_features(text: str) -> dict:
    text = str(text)
    lower_text = text.lower()
    words = text.split()
    special_chars = re.findall(r"[^a-zA-Z0-9\s]", text)

    feats = {
        "text_length": len(text),
        "word_count": len(words),
        "special_char_count": len(special_chars),
        "shannon_entropy": calculate_entropy(text),
        "unique_char_ratio": len(set(text)) / (len(text) + 1),
        "nesting_level": text.count("{") - text.count("}"),
        "logic_complexity": (
            lower_text.count("if")
            + lower_text.count("else")
            + lower_text.count("for")
            + lower_text.count("while")
        ),
        "num_fields": (
            lower_text.count("<input")
            + lower_text.count("<select")
            + lower_text.count("<textarea")
        ),
        "has_https": 1 if "https" in lower_text else 0,
        "has_validation": (
            1
            if any(
                x in lower_text
                for x in [
                    "required",
                    "pattern",
                    "maxlength",
                    "min",
                    "sanitize",
                    "escape",
                    "bind",
                    "param",
                ]
            )
            else 0
        ),
        "hidden_fields": lower_text.count('type="hidden"')
        + lower_text.count("type='hidden'"),
        "inline_script_count": len(re.findall(r"<script.*?>", lower_text)),
    }

    return {k: feats[k] for k in NUMERICAL_FEATURES}


def is_frontend_like(text: str) -> bool:
    t = str(text).lower()
    return any(
        x in t
        for x in [
            "<form",
            "<input",
            "<textarea",
            "<select",
            "<script",
            "onerror",
            "onclick",
        ]
    )


def load_frontend_sources():
    vuln, safe = [], []

    # XSS dataset (usually Sentence + Label)
    xss_path = CONSOLIDATED_FOLDER / "XSS_dataset.csv"
    if xss_path.exists():
        df_xss = pd.read_csv(xss_path)
        if "Sentence" in df_xss.columns and "Label" in df_xss.columns:
            vuln.extend(df_xss[df_xss["Label"] == 1]["Sentence"].astype(str).tolist())
            safe.extend(df_xss[df_xss["Label"] == 0]["Sentence"].astype(str).tolist())

    # JuiceShop frontend vuln snippets
    js_path = CONSOLIDATED_FOLDER / "juice_shop_frontend.csv"
    if js_path.exists():
        df_js = pd.read_csv(js_path)
        for col in ["raw_text", "text", "html", "content"]:
            if col in df_js.columns:
                vuln.extend(df_js[col].dropna().astype(str).tolist())
                break

    # normalized_all_dataset.csv (can contain HTML-ish)
    norm_path = CONSOLIDATED_FOLDER / "normalized_all_dataset.csv"
    if norm_path.exists():
        df_norm = pd.read_csv(norm_path)
        text_col = None
        for c in ["raw_text", "text", "content", "code", "html"]:
            if c in df_norm.columns:
                text_col = c
                break
        label_col = None
        for c in ["label", "is_vulnerable", "vulnerable", "target"]:
            if c in df_norm.columns:
                label_col = c
                break

        if text_col and label_col:
            tmp = df_norm[[text_col, label_col]].dropna()
            tmp = tmp[tmp[text_col].astype(str).apply(is_frontend_like)]
            vuln.extend(
                tmp[tmp[label_col].astype(int) == 1][text_col].astype(str).tolist()
            )
            safe.extend(
                tmp[tmp[label_col].astype(int) == 0][text_col].astype(str).tolist()
            )

    hard_negatives = [
        '<form action="/login" method="post"><input name="username" required /><input name="password" type="password" required /></form>',
        '<input type="text" name="email" pattern="[^@]+@[^@]+\\.[^@]+" required />',
        '<form><input name="q" value="hello" /></form> <!-- value is escaped -->',
        "const msg = 'All user output is HTML-escaped by default';",
        "<script>/* CSP enabled, inline scripts blocked */</script>",
        "// frontend: sanitize before render",
    ]
    safe.extend(hard_negatives * 40)

    return list(set(vuln)), list(set(safe))


def load_backend_sources():
    vuln, safe = [], []

    vul_path = CONSOLIDATED_FOLDER / "vulnerability_dataset.csv"
    if vul_path.exists():
        df_v = pd.read_csv(vul_path)
        text_col = None
        for c in ["raw_text", "text", "code", "content", "snippet"]:
            if c in df_v.columns:
                text_col = c
                break
        label_col = None
        for c in ["label", "is_vulnerable", "vulnerable", "target", "y"]:
            if c in df_v.columns:
                label_col = c
                break
        if text_col and label_col:
            tmp = df_v[[text_col, label_col]].dropna()
            vuln.extend(
                tmp[tmp[label_col].astype(int) == 1][text_col].astype(str).tolist()
            )
            safe.extend(
                tmp[tmp[label_col].astype(int) == 0][text_col].astype(str).tolist()
            )

    cv_path = CONSOLIDATED_FOLDER / "code_vulnerabilities.csv"
    if cv_path.exists():
        df_cv = pd.read_csv(cv_path)
        if "Code Snippet" in df_cv.columns:
            vuln.extend(df_cv["Code Snippet"].dropna().astype(str).tolist())

    hf_path = CONSOLIDATED_FOLDER / "hf_vulnerability_dataset.csv"
    if hf_path.exists():
        df_hf = pd.read_csv(hf_path)
        if "insecure_code" in df_hf.columns:
            vuln.extend(df_hf["insecure_code"].dropna().astype(str).tolist())

    train_path = CONSOLIDATED_FOLDER / "train.csv"
    if train_path.exists():
        df_tr = pd.read_csv(train_path)
        if "insecure_code" in df_tr.columns:
            vuln.extend(df_tr["insecure_code"].dropna().astype(str).tolist())

    cve_path = CONSOLIDATED_FOLDER / "CVEFixes.csv"
    if cve_path.exists():
        df_cve = pd.read_csv(cve_path)
        if "code" in df_cve.columns and "safety" in df_cve.columns:
            tmp = df_cve[["code", "safety"]].dropna()
            safe_vals = {"safe", "secure", "benign", "clean"}
            vuln_vals = {"unsafe", "vulnerable", "insecure", "bad"}
            for _, r in tmp.iterrows():
                code = str(r["code"])
                s = str(r["safety"]).strip().lower()
                if s in safe_vals:
                    safe.append(code)
                elif s in vuln_vals:
                    vuln.append(code)

    hard_negatives = [
        "cursor.execute('SELECT * FROM users WHERE id = %s', (uid,))",
        "db.execute('SELECT * FROM orders WHERE id = ?', (order_id,));",
        "query = 'SELECT * FROM products WHERE id = ?'; stmt.bind(id);",
        "if (validate(userInput)) { process(userInput); }",
        "String safe = sanitize(userInput);",
        "preparedStatement.setString(1, username);",
        "// backend: parameterized query prevents injection",
    ]
    safe.extend(hard_negatives * 50)

    return list(set(vuln)), list(set(safe))


def sample_records(vuln_list, safe_list, n_per_class, domain):
    records = []
    if len(vuln_list) == 0 or len(safe_list) == 0:
        raise RuntimeError(
            f"{domain} pools empty: vuln={len(vuln_list)} safe={len(safe_list)}"
        )

    for _ in range(n_per_class):
        txt = random.choice(vuln_list)
        row = {
            "raw_text": txt,
            "semantic_text": extract_semantic_text(txt),
            "label": 1,
            "domain": domain,
        }
        row.update(extract_features(txt))
        records.append(row)

    for _ in range(n_per_class):
        txt = random.choice(safe_list)
        row = {
            "raw_text": txt,
            "semantic_text": extract_semantic_text(txt),
            "label": 0,
            "domain": domain,
        }
        row.update(extract_features(txt))
        records.append(row)

    return records


# BUILD DATASET
front_v, front_s = load_frontend_sources()
back_v, back_s = load_backend_sources()

print(f"[FRONTEND] pools: vuln={len(front_v):,} safe={len(front_s):,}")
print(f"[BACKEND ] pools: vuln={len(back_v):,} safe={len(back_s):,}")

records = []
records += sample_records(front_v, front_s, N_PER_CLASS_FRONTEND, "frontend")
records += sample_records(back_v, back_s, N_PER_CLASS_BACKEND, "backend")

df_out = (
    pd.DataFrame(records)
    .sample(frac=1, random_state=RANDOM_STATE)
    .reset_index(drop=True)
)
df_out.to_csv(OUTPUT_FILE, index=False)

print(f"[SAVED] {OUTPUT_FILE}")
print(df_out["domain"].value_counts().to_dict())
print(df_out["label"].value_counts().to_dict())
