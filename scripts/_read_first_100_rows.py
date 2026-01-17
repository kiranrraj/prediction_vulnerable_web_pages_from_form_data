import pandas as pd
from pathlib import Path

# Path to your master dataset
file_path = Path(r"D:\mca_main_projects\datasets\processed\master_dataset_5M.csv")

# Read only the first 100 rows
df_preview = pd.read_csv(file_path, nrows=100)

# Display basic information to check column health
print("Dataset Shape (Preview):", df_preview.shape)
print("\nColumn Statistics Summary:")
print(df_preview.describe())

# Display the first 5 rows to verify content
print("\nFirst 5 Rows:")
print(df_preview.head())

# Verify if there are any missing values in the preview
print("\nMissing values per column:")
print(df_preview.isnull().sum())
