# scripts/extract_sample.py
import pandas as pd
from pathlib import Path

# --- CONFIGURATION ---
ROOT_PATH = Path(r"D:\mca_main_projects")
MASTER_FILE = ROOT_PATH / "datasets" / "processed" / "master_dataset_5M.csv"
SAMPLE_OUTPUT = ROOT_PATH / "datasets" / "processed" / "dataset_sample_100.csv"


def extract_header_and_sample():
    print(f"--- Dataset Inspector ---")

    if not MASTER_FILE.exists():
        print(f"ERROR: Master file not found at {MASTER_FILE}")
        return

    try:
        # 1. Read only the first 100 rows
        print(f"Reading first 100 rows from {MASTER_FILE.name}...")
        df_sample = pd.read_csv(MASTER_FILE, nrows=100)

        # 2. Identify and display headers
        headers = df_sample.columns.tolist()
        print(f"\nDETECTED HEADERS ({len(headers)} total):")
        for i, h in enumerate(headers, 1):
            print(f"  {i}. {h}")

        # 3. Save to a separate small CSV
        df_sample.to_csv(SAMPLE_OUTPUT, index=False)
        print(f"\n{'='*60}")
        print(f"SUCCESS: Sample file written to:")
        print(f"{SAMPLE_OUTPUT}")
        print(f"{'='*60}")

        # 4. Check against your expected list
        expected = [
            "raw_text",
            "label",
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
        ]

        missing = [col for col in expected if col not in headers]
        if missing:
            print(f"\n!!! ALERT: The following expected columns are MISSING:")
            print(f"    {missing}")
            print("\nSuggestion: Update consolidation.py to include these names.")
        else:
            print("\nVALIDATION: All expected columns are present.")

    except Exception as e:
        print(f"An error occurred: {e}")


if __name__ == "__main__":
    extract_header_and_sample()
