
import pandas as pd
from pathlib import Path

FEATURE_PATH = Path(
    "data/feature_engineered/engineered_dataset.csv"
)

STORE_PATH = Path(
    "data/feature_engineered/feature_store.csv"
)

# STORE FEATURES
def store_features():

    df = pd.read_csv(FEATURE_PATH)

    df.to_csv(STORE_PATH, index=False)

    print("Features stored successfully.")

    print("Stored records:", len(df))


# RETRIEVE FEATURES
def retrieve_features():

    if not STORE_PATH.exists():
        raise FileNotFoundError(
            "Feature store not found."
        )

    df = pd.read_csv(STORE_PATH)

    print("\nRetrieved Features:")
    print(df.head())

    return df


# REUSE FEATURES
def reuse_features():

    df = retrieve_features()

    print("\nReusing stored features.")

    print("Feature columns:")
    print(df.columns.tolist())

    print("Total records:", len(df))


if __name__ == "__main__":

    store_features()

    reuse_features()
