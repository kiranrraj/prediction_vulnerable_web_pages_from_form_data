import pandas as pd
import json
from pathlib import Path

# Configuration
DATA_FOLDER = Path(r"D:\mca_main_projects\datasets\processed")
ROWS_TO_DISPLAY = 100


def preview_datasets():
    if not DATA_FOLDER.exists():
        print(f"Error: Folder not found at {DATA_FOLDER}")
        return

    print(f"--- Dataset Preview Tool ---")
    print(f"Scanning: {DATA_FOLDER}\n")

    for file_path in DATA_FOLDER.iterdir():
        if not file_path.is_file():
            continue

        ext = file_path.suffix.lower()
        print(f"{'='*60}")
        print(f"FILE: {file_path.name}")
        print(f"{'='*60}")

        try:
            # Handle CSV files
            if ext == ".csv":
                df = pd.read_csv(file_path, nrows=ROWS_TO_DISPLAY)
                print(df.head(ROWS_TO_DISPLAY))

            # Handle JSON files
            elif ext == ".json":
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    # Handle both list of dicts and single dict structures
                    preview = data[:ROWS_TO_DISPLAY] if isinstance(data, list) else data
                    print(
                        json.dumps(preview, indent=2)[:2000]
                    )  # Limit string length for safety

            # Handle JSONL / NDJSON files
            elif ext in [".jsonl", ".ndjson"]:
                with open(file_path, "r", encoding="utf-8") as f:
                    for i, line in enumerate(f):
                        if i >= ROWS_TO_DISPLAY:
                            break
                        print(f"Line {i+1}: {line.strip()}")

            else:
                print(f"Skipping unsupported file type: {ext}")

        except Exception as e:
            print(f"Error reading {file_path.name}: {e}")

        print("\n")


if __name__ == "__main__":
    preview_datasets()
