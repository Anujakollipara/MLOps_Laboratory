
import sys
sys.path.append("src")

import pandas as pd

from sklearn.preprocessing import LabelEncoder, StandardScaler

from common import load_dataset

df, target = load_dataset()

print("Original Dataset:")
print(df.head())

# Handle missing numerical values
numeric_columns = df.select_dtypes(
    include="number"
).columns

for col in numeric_columns:
    df[col] = df[col].fillna(df[col].median())

# Handle missing categorical values
categorical_columns = df.select_dtypes(
    include=["object", "category", "bool"]
).columns

for col in categorical_columns:
    if col == target:
        continue

    if df[col].isnull().any():
        df[col] = df[col].fillna(
            df[col].mode()[0]
        )

# Encode categorical input columns
df = pd.get_dummies(
    df,
    columns=[
        col for col in categorical_columns
        if col != target
    ],
    dtype=int
)

# Scale numerical input columns
scaler = StandardScaler()

numeric_features = [
    col for col in numeric_columns
    if col != target
]

if numeric_features:
    df[numeric_features] = scaler.fit_transform(
        df[numeric_features]
    )

df.to_csv(
    "data/processed/manual_preprocessed.csv",
    index=False
)

print("\nPreprocessing completed.")
print(df.head())
print("\nSaved manual_preprocessed.csv")
