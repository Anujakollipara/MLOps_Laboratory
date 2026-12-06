
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from prometheus_client import (
    Counter,
    Histogram,
    make_asgi_app
)

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import load_dataset
from logger_config import logger

MODEL_PATH = ROOT / "models" / "trained_pipeline.pkl"

# Create FastAPI application
app = FastAPI(
    title="MLOps Laboratory ML API",
    description="Machine Learning Prediction API with Logging and Monitoring",
    version="1.0"
)

# --------------------------------
# PROMETHEUS METRICS
# --------------------------------

REQUEST_COUNT = Counter(
    "ml_api_requests_total",
    "Total number of API requests",
    ["method", "endpoint", "status"]
)

PREDICTION_COUNT = Counter(
    "ml_predictions_total",
    "Total number of successful predictions"
)

ERROR_COUNT = Counter(
    "ml_api_errors_total",
    "Total number of API errors"
)

REQUEST_LATENCY = Histogram(
    "ml_api_request_duration_seconds",
    "API request processing time"
)

# Prometheus metrics endpoint
app.mount("/metrics", make_asgi_app())


# --------------------------------
# REQUEST LOGGING AND MONITORING
# --------------------------------

@app.middleware("http")
async def monitor_requests(request: Request, call_next):

    start_time = time.time()
    endpoint = request.url.path
    status = "500"

    try:
        response = await call_next(request)

        status = str(response.status_code)

        REQUEST_COUNT.labels(
            method=request.method,
            endpoint=endpoint,
            status=status
        ).inc()

        if response.status_code >= 400:
            ERROR_COUNT.inc()

        logger.info(
            "Request: %s %s | Status: %s",
            request.method,
            endpoint,
            status
        )

        return response

    except Exception:
        ERROR_COUNT.inc()

        logger.exception(
            "Unhandled API request error"
        )

        raise

    finally:
        REQUEST_LATENCY.observe(
            time.time() - start_time
        )


# --------------------------------
# REQUEST MODEL
# --------------------------------

class PredictionRequest(BaseModel):
    records: list[dict[str, Any]]


# --------------------------------
# HOME ENDPOINT
# --------------------------------

@app.get("/")
def home():

    return {
        "message": "MLOps Machine Learning API is running",
        "status": "success"
    }


# --------------------------------
# HEALTH ENDPOINT
# --------------------------------

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_exists": MODEL_PATH.exists()
    }


# --------------------------------
# PREDICTION ENDPOINT
# --------------------------------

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

        # Load dataset configuration
        df, target = load_dataset()

        # Load trained model
        model = joblib.load(MODEL_PATH)

        # Get the exact feature columns expected by the model
        if hasattr(model, "feature_names_in_"):
            expected_columns = list(model.feature_names_in_)
        else:
            expected_columns = [
                column for column in df.columns
                if column != target
            ]

        # Convert JSON records into DataFrame
        input_df = pd.DataFrame(request.records)

        # Remove target column if supplied
        if target in input_df.columns:
            input_df = input_df.drop(columns=[target])

        # Find missing columns
        missing_columns = [
            column for column in expected_columns
            if column not in input_df.columns
        ]

        if missing_columns:

            raise HTTPException(
                status_code=400,
                detail=f"Missing input columns: {missing_columns}"
            )

        # Keep only model-required columns in correct order
        input_df = input_df[expected_columns]

        # Generate predictions
        predictions = model.predict(input_df)

        # Update Prometheus prediction counter
        PREDICTION_COUNT.inc(len(predictions))

        # Record successful prediction in log
        logger.info(
            "Prediction completed successfully for %d records",
            len(predictions)
        )

        return {
            "predictions": [
                str(prediction)
                for prediction in predictions
            ],
            "total_records": len(predictions)
        }

    except HTTPException:
        raise

    except Exception as error:

        logger.exception(
            "Prediction failed"
        )

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
