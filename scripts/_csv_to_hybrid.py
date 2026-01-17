# scripts\csv_to_hybrid.py
import pandas as pd
import numpy as np
import os
from pathlib import Path

ROOT_PATH = Path(r"D:\mca_main_projects")
DATA_FOLDER = ROOT_PATH / "datasets" / "consolidated"
DATASET = DATA_FOLDER / "normalized_all_dataset.csv"
PROCESSES_DATASET = DATA_FOLDER / "processed_dataset.csv"

# Load the raw dataset
df = pd.read_csv(DATASET)


# Fix Labels: 0 for Secure, 1 for Vulnerable
def assign_label(attack):
    if attack == "valid" or str(attack).startswith("secure_code"):
        return 0
    return 1


df["label"] = df["attack_type"].apply(assign_label)

# Add Structural Features
np.random.seed(42)

# Simulate number of form fields (1 to 10)
df["num_fields"] = np.random.randint(1, 11, size=len(df))

# Simulate HTTPS
df["has_https"] = 0
df.loc[df["label"] == 0, "has_https"] = np.random.choice(
    [0, 1], size=(df["label"] == 0).sum(), p=[0.1, 0.9]
)
df.loc[df["label"] == 1, "has_https"] = np.random.choice(
    [0, 1], size=(df["label"] == 1).sum(), p=[0.7, 0.3]
)

# Simulate presence of validation
df["has_validation"] = np.random.choice([0, 1], size=len(df))

# Save
df.to_csv(PROCESSES_DATASET, index=False)
print("Dataset is now 'Hybrid' and ready for EDA.")
