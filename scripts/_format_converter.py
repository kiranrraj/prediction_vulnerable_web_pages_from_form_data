import pandas as pd
import json
from pathlib import Path

DATA_FOLDER = Path(r"D:\mca_main_projects\datasets\consolidated")


def convert_to_csv():
    print("Step 1: Converting JSON/JSONL to unified CSV pool...")

    # 1. Convert SQLiV5.json (Standard JSON Array)
    try:
        with open(DATA_FOLDER / "SQLiV5.json", "r", encoding="utf-8") as f:
            data = json.load(f)
            df = pd.DataFrame(data)
            df["label"] = df["type"].map({"sqli": 1, "valid": 0}).fillna(1)
            df = df[["pattern", "label"]].rename(columns={"pattern": "raw_text"})
            df.dropna().to_csv(DATA_FOLDER / "SQLiV5_unified.csv", index=False)
            print(f" [OK] Converted SQLiV5.json: {len(df)} rows")
    except Exception as e:
        print(f" [ERROR] SQLiV5 failed: {e}")

    # 2. Convert WEB_APPLICATION_PAYLOADS.jsonl (Robust Line-by-Line Loading)
    web_rows = []
    print(" [INFO] Processing Web_Payloads line-by-line to fix delimiter error...")
    try:
        with open(
            DATA_FOLDER / "WEB_APPLICATION_PAYLOADS.jsonl", "r", encoding="utf-8"
        ) as f:
            # First try reading as full JSON list
            try:
                data = json.load(f)
                for item in data:
                    if "payload" in item:
                        web_rows.append({"raw_text": item["payload"], "label": 1})
            except json.JSONDecodeError:
                # Fallback: Read line by line if it's not a valid list
                f.seek(0)
                for i, line in enumerate(f, 1):
                    line = line.strip().rstrip(",")  # Clean up trailing commas
                    if not line or line in ["[", "]"]:
                        continue
                    try:
                        obj = json.loads(line)
                        if "payload" in obj:
                            web_rows.append({"raw_text": obj["payload"], "label": 1})
                    except:
                        continue  # Skip specific corrupted lines like line 181

        df_web = pd.DataFrame(web_rows)
        df_web.to_csv(DATA_FOLDER / "Web_Payloads_unified.csv", index=False)
        print(f" [OK] Converted Web_Payloads: {len(df_web)} rows")
    except Exception as e:
        print(f" [ERROR] Web_Payloads failed: {e}")

    # 3. Convert secure_programming_dpo.json (JSONL)
    dpo_rows = []
    try:
        with open(
            DATA_FOLDER / "secure_programming_dpo.json", "r", encoding="utf-8"
        ) as f:
            for line in f:
                if line.strip():
                    try:
                        obj = json.loads(line)
                        dpo_rows.append({"raw_text": obj["chosen"], "label": 0})
                        dpo_rows.append({"raw_text": obj["rejected"], "label": 1})
                    except:
                        continue
        df_dpo = pd.DataFrame(dpo_rows)
        df_dpo.to_csv(DATA_FOLDER / "DPO_unified.csv", index=False)
        print(f" [OK] Converted DPO_Dataset: {len(df_dpo)} rows")
    except Exception as e:
        print(f" [ERROR] DPO failed: {e}")


if __name__ == "__main__":
    convert_to_csv()
