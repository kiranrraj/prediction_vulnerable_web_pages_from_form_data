# hybrid_research_core.py
import numpy as np
import re
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.feature_extraction.text import (
    TfidfVectorizer,
    HashingVectorizer,
    TfidfTransformer,
)

# Full structural feature list
NUMERICAL_FEATURES = [
    "text_length",
    "word_count",
    "special_char_count",
    "shannon_entropy",
    "unique_char_ratio",
    "nesting_level",
    "logic_complexity",
    "num_fields",
    "has_https",
    "has_validation",
    "hidden_fields",
    "inline_script_count",
]


def build_custom_hybrid_pipeline(
    classifier_model=None,
    use_hashing: bool = False,
    hashing_features: int = 2**18,  # 262,144 features (good default)
):
    """
    use_hashing=True fixes MemoryError for very large backend datasets.
    """
    if classifier_model is None:
        classifier_model = LogisticRegression(max_iter=1000)

    # TEXT TRANSFORMER
    if use_hashing:
        # No vocabulary stored -> avoids MemoryError
        text_transformer = Pipeline(
            steps=[
                (
                    "hash",
                    HashingVectorizer(
                        n_features=hashing_features,
                        ngram_range=(1, 2),
                        alternate_sign=False,
                        token_pattern=r"(?u)\b\w\w+\b|(?<=\W)\W+(?=\W)",
                        lowercase=True,
                    ),
                ),
                ("tfidf", TfidfTransformer()),
            ]
        )
    else:
        # OK for smaller datasets (frontend)
        text_transformer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=10000,
            token_pattern=r"(?u)\b\w\w+\b|(?<=\W)\W+(?=\W)",
        )

    struct_transformer = StandardScaler()

    preprocessor = ColumnTransformer(
        transformers=[
            ("text_nlp", text_transformer, "semantic_text"),
            ("struct_stats", struct_transformer, NUMERICAL_FEATURES),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier_model),
        ]
    )


def extract_risk_triggers(model, text_input):
    """
    NOTE: Explainability works best with TFIDF (not hashing).
    If use_hashing=True, token attribution is not meaningful (hash collisions).
    """
    try:
        clf = model.named_steps["classifier"]
        preprocessor = model.named_steps["preprocessor"]

        # If hashing pipeline used, we can't recover stable token names.
        text_nlp = preprocessor.named_transformers_["text_nlp"]
        if hasattr(text_nlp, "named_steps") and "hash" in text_nlp.named_steps:
            # Return only structural impact
            weights = clf.coef_[0]
            # can't know text feature length reliably -> just return struct weights as "unknown"
            return {
                "top_text_tokens": [],
                "structural_impact": "HashingVectorizer used (token-level triggers not available).",
            }

        tfidf = text_nlp
        text_features = tfidf.get_feature_names_out()
        all_features = np.concatenate([text_features, NUMERICAL_FEATURES])

        weights = clf.coef_[0]

        tokens = re.findall(r"\b\w+\b", text_input.lower())
        text_results = []
        for t in tokens:
            if t in text_features:
                idx = np.where(text_features == t)[0][0]
                text_results.append((t, weights[idx]))

        struct_weights = weights[len(text_features) :]
        struct_results = list(zip(NUMERICAL_FEATURES, struct_weights))

        return {
            "top_text_tokens": sorted(text_results, key=lambda x: x[1], reverse=True)[
                :3
            ],
            "structural_impact": sorted(
                struct_results, key=lambda x: x[1], reverse=True
            )[:3],
        }
    except Exception as e:
        return {"error": str(e)}
