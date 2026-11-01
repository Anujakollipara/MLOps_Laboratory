
import sys
sys.path.append("src")

import pandas as pd
import numpy as np

from common import load_dataset

df, target = load_dataset()

print("Original Dataset Shape:", df.shape)

# Identify numerical columns except target
numeric_columns = df.drop(
    columns=[target]
).select_dtypes(
    include="number"
).columns.tolist()

# Create engineered features
if len(numeric_columns) >= 2:

    df["feature_row_sum"] = df[numeric_columns].sum(axis=1)

    df["feature_row_mean"] = df[numeric_columns].mean(axis=1)

    df["feature_row_max"] = df[numeric_columns].max(axis=1)

    df["feature_row_min"] = df[numeric_columns].min(axis=1)

    df["feature_row_std"] = df[numeric_columns].std(
        axis=1
    ).fillna(0)

# Create missing-value count feature
df["feature_missing_count"] = df.drop(
    columns=[target]
).isnull().sum(axis=1)

# Save engineered dataset
df.to_csv(
    "data/feature_engineered/engineered_dataset.csv",
    index=False
)

print("\nEngineered Features:")
print(df.head())

print("\nNew Dataset Shape:", df.shape)

print("\nFeature engineering completed.")
