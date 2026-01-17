# consolidation/modules/features.py
from __future__ import annotations
import re
from typing import Dict, Any


_FORM_RE = re.compile(r"<form\b.*?>.*?</form>", re.IGNORECASE | re.DOTALL)
_INPUT_RE = re.compile(r"<input\b[^>]*>", re.IGNORECASE)
_TEXTAREA_RE = re.compile(r"<textarea\b[^>]*>", re.IGNORECASE)
_SELECT_RE = re.compile(r"<select\b[^>]*>", re.IGNORECASE)
_SCRIPT_RE = re.compile(r"<script\b[^>]*>.*?</script>", re.IGNORECASE | re.DOTALL)
_ATTR_RE = re.compile(r'(\w+)\s*=\s*(".*?"|\'.*?\'|[^\s>]+)', re.IGNORECASE)


def _attr_dict(tag: str) -> Dict[str, str]:
    d = {}
    for m in _ATTR_RE.finditer(tag):
        k = m.group(1).lower()
        v = m.group(2).strip().strip('"').strip("'")
        d[k] = v
    return d


# Extract frontend form/page features
def extract_mode_a_features(raw_text: str) -> Dict[str, Any]:
    t = raw_text or ""
    lower = t.lower()

    forms = _FORM_RE.findall(t)
    has_form = 1 if forms else 0

    # Count fields across all forms
    scope = "\n".join(forms) if forms else t

    inputs = _INPUT_RE.findall(scope)
    textareas = _TEXTAREA_RE.findall(scope)
    selects = _SELECT_RE.findall(scope)

    num_fields = len(inputs) + len(textareas) + len(selects)

    hidden_fields = 0
    has_validation = 0
    is_post_method = 0
    inline_script_count = 0

    # Detect HTTPS usage
    has_https = 1 if ("https://" in lower) else 0

    # Form attributes
    for f in forms:
        # method
        m = re.search(r"<form\b[^>]*>", f, re.IGNORECASE)
        if m:
            attrs = _attr_dict(m.group(0))
            if attrs.get("method", "").lower() == "post":
                is_post_method = 1
            # treat form action https as signal
            if attrs.get("action", "").lower().startswith("https://"):
                has_https = 1

        # inline scripts inside the form
        inline_script_count += len(_SCRIPT_RE.findall(f))

    # Input attributes
    for tag in inputs:
        attrs = _attr_dict(tag)
        if attrs.get("type", "").lower() == "hidden":
            hidden_fields += 1
        # basic client-side validation signals
        if any(k in attrs for k in ["required", "pattern", "minlength", "maxlength"]):
            has_validation = 1

    # semantic text: labels/placeholders/names/button-ish cues
    semantic_bits = []

    # common fields
    for tag in inputs:
        a = _attr_dict(tag)
        for k in ["name", "id", "placeholder", "type", "value"]:
            if k in a and a[k]:
                semantic_bits.append(a[k])

    for tag in textareas:
        a = _attr_dict(tag)
        for k in ["name", "id", "placeholder"]:
            if k in a and a[k]:
                semantic_bits.append(a[k])

    for tag in selects:
        a = _attr_dict(tag)
        for k in ["name", "id"]:
            if k in a and a[k]:
                semantic_bits.append(a[k])

    # small keyword cues
    for kw in [
        "query",
        "sql",
        "command",
        "exec",
        "shell",
        "script",
        "search",
        "filter",
        "admin",
    ]:
        if kw in lower:
            semantic_bits.append(kw)

    semantic_text = " ".join(semantic_bits)[:5000]

    return {
        "raw_text": t,
        "semantic_text": semantic_text,
        "num_fields": num_fields,
        "hidden_fields": hidden_fields,
        "has_https": has_https,
        "is_post_method": is_post_method,
        "has_validation": has_validation,
        "inline_script_count": inline_script_count,
        "has_form": has_form,
    }


# Returns one row with features + label, used by augment.py
def process_text_worker(text: str, label: int) -> Dict[str, Any]:
    feats = extract_mode_a_features(text)
    feats["label"] = int(label)
    return feats
