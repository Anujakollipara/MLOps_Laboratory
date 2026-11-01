
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import pandas as pd

from common import load_dataset, load_config


ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "trained_pipeline.pkl"


def predict_data(input_data):

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run training_pipeline.py first."
        )

    model = joblib.load(MODEL_PATH)

    predictions = model.predict(input_data)

    return predictions


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Path to a CSV containing input features"
    )

    args = parser.parse_args()

    config = load_config()
    target = config["dataset"]["target"]

    if args.file:

        input_data = pd.read_csv(args.file)

        # Allow a dataset CSV containing the target column too
        if target in input_data.columns:
            input_data = input_data.drop(columns=[target])

    else:

        # Demonstration: predict first 5 records
        df, target = load_dataset()

        input_data = df.drop(
            columns=[target]
        ).head(5)

    predictions = predict_data(input_data)

    print("\n========== PREDICTION RESULTS ==========")

    for index, prediction in enumerate(predictions):
        print(f"Record {index + 1}: {prediction}")

    print("\nPrediction completed successfully.")
