
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import load_dataset

MODEL_PATH = ROOT / "models" / "trained_pipeline.pkl"

app = FastAPI(
    title="MLOps Laboratory ML API",
    description="Machine Learning Prediction API using FastAPI",
    version="1.0"
)


class PredictionRequest(BaseModel):
    records: list[dict[str, Any]]


@app.get("/")
def home():
    return {
        "message": "MLOps Machine Learning API is running",
        "status": "success"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_exists": MODEL_PATH.exists()
    }


@app.post("/predict")
def predict(request: PredictionRequest):

    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=500,
            detail="Trained model not found. Run Experiment 5 first."
        )

    if not request.records:
        raise HTTPException(
            status_code=400,
            detail="Please provide at least one record."
        )

    try:
        # Get expected feature columns from original dataset
        df, target = load_dataset()
        expected_columns = [
            column for column in df.columns
            if column != target
        ]

        input_df = pd.DataFrame(request.records)

        # Remove target if accidentally included
        if target in input_df.columns:
            input_df = input_df.drop(columns=[target])

        missing_columns = [
            column for column in expected_columns
            if column not in input_df.columns
        ]

        if missing_columns:
            raise HTTPException(
                status_code=400,
                detail=f"Missing input columns: {missing_columns}"
            )

        # Keep columns in the original training order
        input_df = input_df[expected_columns]

        model = joblib.load(MODEL_PATH)
        predictions = model.predict(input_df)

        return {
            "predictions": [
                str(prediction) for prediction in predictions
            ],
            "total_records": len(predictions)
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
