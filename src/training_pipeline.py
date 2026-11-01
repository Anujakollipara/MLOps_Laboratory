
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    mean_squared_error,
    r2_score
)

from common import load_dataset, load_config


# ------------------------------------------------
# STEP 1: LOAD CONFIGURATION AND DATASET
# ------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

print("\n========== END-TO-END ML PIPELINE ==========")

df, target = load_dataset()
config = load_config()

task = config["dataset"]["task"]

print("\nDataset loaded successfully.")
print("Dataset shape:", df.shape)
print("Target column:", target)
print("Task:", task)


# ------------------------------------------------
# STEP 2: DATA CLEANING
# ------------------------------------------------

# Remove rows with missing target values
df = df.dropna(subset=[target]).copy()

X = df.drop(columns=[target])
y = df[target]

if X.empty:
    raise ValueError("Dataset has no input features.")

if y.nunique() < 2 and task == "classification":
    raise ValueError("Classification requires at least 2 target classes.")

print("\nData cleaning completed.")
print("Input features:", X.shape[1])


# ------------------------------------------------
# STEP 3: IDENTIFY FEATURE TYPES
# ------------------------------------------------

numeric_columns = X.select_dtypes(
    include="number"
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

print("\nNumerical columns:", numeric_columns)
print("Categorical columns:", categorical_columns)


# ------------------------------------------------
# STEP 4: CREATE PREPROCESSING PIPELINE
# ------------------------------------------------

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

transformers = []

if numeric_columns:
    transformers.append(
        ("numeric", numeric_pipeline, numeric_columns)
    )

if categorical_columns:
    transformers.append(
        ("categorical", categorical_pipeline, categorical_columns)
    )

preprocessor = ColumnTransformer(
    transformers=transformers,
    remainder="drop"
)


# ------------------------------------------------
# STEP 5: TRAIN-TEST SPLIT
# ------------------------------------------------

test_size = config["model"]["test_size"]
random_state = config["model"]["random_state"]

stratify = None

if task == "classification":
    if y.value_counts().min() >= 2:
        stratify = y

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=test_size,
    random_state=random_state,
    stratify=stratify
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# ------------------------------------------------
# STEP 6: SELECT MACHINE LEARNING MODEL
# ------------------------------------------------

algorithm = config["model"]["algorithm"]

if task == "classification":

    if algorithm == "RandomForest":
        model = RandomForestClassifier(
            n_estimators=100,
            random_state=random_state,
            class_weight="balanced",
            n_jobs=-1
        )
    else:
        raise ValueError(
            f"Unsupported classification algorithm: {algorithm}"
        )

elif task == "regression":

    if algorithm == "RandomForest":
        model = RandomForestRegressor(
            n_estimators=100,
            random_state=random_state,
            n_jobs=-1
        )
    else:
        raise ValueError(
            f"Unsupported regression algorithm: {algorithm}"
        )

else:
    raise ValueError("Task must be classification or regression.")


# ------------------------------------------------
# STEP 7: CREATE COMPLETE ML PIPELINE
# ------------------------------------------------

ml_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])


# ------------------------------------------------
# STEP 8: TRAIN MODEL
# ------------------------------------------------

print("\nTraining model...")

ml_pipeline.fit(X_train, y_train)

print("Model training completed.")


# ------------------------------------------------
# STEP 9: MODEL EVALUATION
# ------------------------------------------------

predictions = ml_pipeline.predict(X_test)

if task == "classification":

    metrics = {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "precision_macro": float(
            precision_score(
                y_test, predictions,
                average="macro",
                zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                y_test, predictions,
                average="macro",
                zero_division=0
            )
        ),
        "f1_macro": float(
            f1_score(
                y_test, predictions,
                average="macro",
                zero_division=0
            )
        )
    }

else:

    metrics = {
        "rmse": float(
            mean_squared_error(
                y_test, predictions
            ) ** 0.5
        ),
        "r2_score": float(
            r2_score(y_test, predictions)
        )
    }

print("\nModel Evaluation Results:")

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")


# ------------------------------------------------
# STEP 10: SAVE TRAINED PIPELINE
# ------------------------------------------------

models_dir = ROOT / "models"
reports_dir = ROOT / "reports"

models_dir.mkdir(exist_ok=True)
reports_dir.mkdir(exist_ok=True)

model_path = models_dir / "trained_pipeline.pkl"

joblib.dump(ml_pipeline, model_path)

print("\nComplete ML pipeline saved:", model_path)


# ------------------------------------------------
# STEP 11: SAVE EVALUATION METRICS
# ------------------------------------------------

report = {
    "dataset": config["dataset"]["path"],
    "target": target,
    "task": task,
    "algorithm": algorithm,
    "training_records": len(X_train),
    "testing_records": len(X_test),
    "metrics": metrics
}

metrics_path = reports_dir / "pipeline_metrics.json"

with open(metrics_path, "w") as file:
    json.dump(report, file, indent=4)

print("Evaluation metrics saved:", metrics_path)


# ------------------------------------------------
# STEP 12: VERIFY SAVED MODEL
# ------------------------------------------------

loaded_pipeline = joblib.load(model_path)

sample_predictions = loaded_pipeline.predict(
    X_test.head(5)
)

print("\nPredictions using saved model:")

print(sample_predictions)

print("\nActual values:")

print(y_test.head(5).values)


print("\n==========================================")
print("END-TO-END ML PIPELINE COMPLETED SUCCESSFULLY")
print("==========================================")
