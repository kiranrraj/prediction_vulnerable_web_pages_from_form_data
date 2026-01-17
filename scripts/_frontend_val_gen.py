# scripts\frontend_val_gen.py
import pandas as pd
import numpy as np
import random
import re
from pathlib import Path

TOTAL_ROWS = 1000000
CHUNK_SIZE = 100000
ROOT_PATH = Path(r"D:\mca_main_projects")
DATA_FOLDER = ROOT_PATH / "datasets"
OUTPUT_FILE = DATA_FOLDER / "frontend_dataset.csv"

vars_list = [
    "userInput",
    "token",
    "apiKey",
    "sessionID",
    "user_profile",
    "auth_state",
    "pwd_reset",
    "debug_info",
    "cc_num",
    "ssn_raw",
]
sinks_v = [
    "innerHTML",
    "outerHTML",
    "document.write",
    "eval",
    "setTimeout",
    "location.href",
    "insertAdjacentHTML",
    "$.html",
]
sinks_s = [
    "textContent",
    "innerText",
    "DOMPurify.sanitize",
    "validator.escape",
    "encodeURIComponent",
    "JSON.stringify",
]
keys_list = [
    "jwt",
    "access_token",
    "private_key",
    "session_secret",
    "refresh_uuid",
    "apiKey_val",
]


# GENERATORS
def gen_xss_patterns(label):
    v = random.choice(vars_list)
    if label == 1:
        s = random.choice(sinks_v)
        patterns = [
            f"document.getElementById('root').{s} = {v};",
            f"const el = document.querySelector('.main'); el.{s} = 'Welcome ' + {v};",
            f"window.{s}({v});",
            f"$( '#ui' ).html( {v} );",
            f"document.write(`<div>Data: ${{{v}}}</div>`);",
            f"setTimeout('alert(' + {v} + ')', 10);",
            f"location.replace('/error?msg=' + {v});",
        ]
        for i in range(45):
            patterns.append(
                f"const node_{i} = document.createElement('div'); node_{i}.{s} = request.data['{v}_{i}'];"
            )

        raw = random.choice(patterns)
        func = f"Updates the UI element by injecting the {v} variable directly into the DOM."
        sec = f"Extremely Dangerous: Sink '{s}' used without sanitization. Vulnerable to DOM-based XSS attacks."
    else:
        s = random.choice(sinks_s)
        patterns = [
            f"document.getElementById('root').textContent = {v};",
            f"document.getElementById('output').innerHTML = DOMPurify.sanitize({v});",
            f"const safe = encodeURIComponent({v});",
            f"$('#title').text({v});",
            f"element.setAttribute('data-val', {v});",
        ]
        for i in range(45):
            patterns.append(
                f"const clean_{i} = {s}({v} + '_v{i}'); element.innerText = clean_{i};"
            )

        raw = random.choice(patterns)
        func = "Safely renders user data to the page using secure text sinks or sanitizers."
        sec = "Minor: No security risk. Data is correctly escaped before being placed in the DOM."
    return raw, func, sec


def gen_leak_patterns(label):
    k, v = random.choice(keys_list), random.choice(vars_list)
    if label == 1:
        patterns = [
            f"localStorage.setItem('{k}', {v});",
            f"sessionStorage.setItem('{k}', JSON.stringify({v}));",
            f"console.log('TRACE: User Auth State {k}=', {v});",
            f"document.cookie = '{k}=' + {v} + '; path=/;';",
            f"window.name = {v}; // Persisting secret in window.name",
        ]
        for i in range(45):
            patterns.append(
                f"localStorage['{k}_temp_{i}'] = {v}; // Temporary leak pattern"
            )

        raw = random.choice(patterns)
        func = f"Stores the authentication variable {k} in the browser for session persistence."
        sec = f"Moderate: Sensitive key '{k}' stored in client-side storage (Storage Leak). Accessible to XSS."
    else:
        patterns = [
            f"document.cookie = '{k}=...; Secure; HttpOnly; SameSite=Strict';",
            f"const secret = process.env.VITE_APP_SECRET; // Server-side reference",
            f"sessionStorage.removeItem('{k}');",
            f"localStorage.clear();",
        ]
        for i in range(45):
            patterns.append(
                f"// DevNote_{i}: Do not store {k} in localStorage. Use HttpOnly cookies instead."
            )

        raw = random.choice(patterns)
        func = "Manages browser state using secure storage practices and cleanup logic."
        sec = "Minor: Secure implementation. Sensitive tokens are not exposed to client-side JS storage."
    return raw, func, sec


def gen_form_patterns(label):
    v = random.choice(vars_list)
    if label == 1:
        patterns = [
            f"<form action='http://site.com/login' method='GET'>",
            f"<input type='password' name='p' autocomplete='on'>",
            f"<input type='hidden' name='token' value='{random.randint(100, 999)}'>",
            f"window.location.href = '/redirect?url=' + {v}; // Open Redirect",
            f"<button onclick='alert(document.cookie)'>Click</button>",
        ]
        for i in range(45):
            patterns.append(f"<form action='/login_v{i}' method='GET'>")

        raw = random.choice(patterns)
        func = (
            "Captures user credentials or handles navigation via a standard form/URL."
        )
        sec = "Moderate: Insecure protocol (HTTP), open redirect, or password autocomplete enabled."
    else:
        patterns = [
            f"<form action='https://site.com/login' method='POST'>",
            f"<input type='password' name='p' autocomplete='off'>",
            f"<form method='POST'><input type='hidden' name='csrf' value='...'>",
            f"if (isTrusted(url)) {{ window.location.href = url; }}",
        ]
        for i in range(45):
            patterns.append(f"<form action='/secure_v{i}' method='POST'>")

        raw = random.choice(patterns)
        func = "Implements a secure, encrypted form submission with CSRF protection."
        sec = "Minor: Security best practices followed. HTTPS and POST method enforced."
    return raw, func, sec


def get_research_features(df):
    """Adds metrics from Sheneamer (2024) to the dataset."""
    df["text_length"] = df["raw_text"].str.len()
    df["word_count"] = df["raw_text"].str.split().str.len()

    # Nesting Level (NL): Depth of code logic
    df["nesting_level"] = df["raw_text"].str.count("{")

    # Logic Complexity (approx Cyclomatic Complexity): Count logic keywords
    df["logic_complexity"] = (
        df["raw_text"]
        .str.lower()
        .apply(
            lambda x: sum(
                x.count(w) for w in ["if", "else", "case", "for", "while", "&&", "||"]
            )
        )
    )

    # Comment Density: Security notes or lack thereof
    df["comment_density"] = df["raw_text"].str.count(r"//|/\*").astype(float)

    # Halstead Operators Count: Symbols indicating complex logic
    df["operators_count"] = df["raw_text"].str.count(r"[\+\-\*\/=<>!]")

    # Security-specific counts
    df["num_fields"] = (
        df["raw_text"].str.count("=")
        + df["raw_text"].str.count("&")
        + df["raw_text"].str.count(r"\?")
    )
    df["has_https"] = df["raw_text"].str.lower().str.contains("https").astype(int)
    df["has_validation"] = (
        df["raw_text"]
        .str.lower()
        .str.contains(r"sanitize|encode|escape|purify|validate|dompurify")
        .astype(int)
    )

    return df


print(f"Starting generation of {TOTAL_ROWS} Research-Grade rows...")
is_first = True

for i in range(0, TOTAL_ROWS, CHUNK_SIZE):
    batch = []
    for _ in range(CHUNK_SIZE):
        cat = random.choice(["xss", "leak", "form"])
        lbl = 1 if random.random() > 0.5 else 0

        if cat == "xss":
            text, f_intent, s_intent = gen_xss_patterns(lbl)
        elif cat == "leak":
            text, f_intent, s_intent = gen_leak_patterns(lbl)
        else:
            text, f_intent, s_intent = gen_form_patterns(lbl)

        batch.append(
            {
                "raw_text": text,
                "label": lbl,
                "category": cat,
                "func_intent_summary": f_intent,
                "security_intent_summary": s_intent,
            }
        )

    df_chunk = pd.DataFrame(batch)
    df_chunk = get_research_features(df_chunk)

    if is_first:
        df_chunk.to_csv(OUTPUT_FILE, index=False, mode="w")
        is_first = False
    else:
        df_chunk.to_csv(OUTPUT_FILE, index=False, mode="a", header=False)
    print(f"Progress: {i + CHUNK_SIZE}/{TOTAL_ROWS} generated.")

print(f"Success!\n Scientific Dataset saved: {OUTPUT_FILE}")
