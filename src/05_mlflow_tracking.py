
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import mlflow
import mlflow.sklearn
import optuna
import matplotlib.pyplot as plt

from mlflow.tracking import MlflowClient

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_squared_error,
    r2_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from common import load_dataset, load_config

# Load configuration and dataset
df, target = load_dataset()
config = load_config()

ROOT = Path(__file__).resolve().parent.parent

X = df.drop(columns=[target])
y = df[target]

task = config["dataset"]["task"]

# Identify column types
numeric_columns = X.select_dtypes(
    include="number"
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

# Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])

# Split training and testing data
stratify = (
    y if task == "classification"
    and y.value_counts().min() >= 2 else None
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=config["model"]["test_size"],
    random_state=config["model"]["random_state"],
    stratify=stratify
)

# Split training data for hyperparameter validation
stratify_train = (
    y_train if task == "classification"
    and y_train.value_counts().min() >= 2 else None
)

X_fit, X_valid, y_fit, y_valid = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=stratify_train
)

# Select model and optimization metric
if task == "classification":
    Model = RandomForestClassifier
else:
    Model = RandomForestRegressor


def objective(trial):

    params = {
        "n_estimators": trial.suggest_int(
            "n_estimators", 50, 200
        ),
        "max_depth": trial.suggest_int(
            "max_depth", 3, 20
        ),
        "min_samples_split": trial.suggest_int(
            "min_samples_split", 2, 10
        ),
        "min_samples_leaf": trial.suggest_int(
            "min_samples_leaf", 1, 5
        ),
        "random_state": 42,
        "n_jobs": -1
    }

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", Model(**params))
    ])

    pipeline.fit(X_fit, y_fit)

    predictions = pipeline.predict(X_valid)

    if task == "classification":
        return f1_score(
            y_valid,
            predictions,
            average="macro",
            zero_division=0
        )

    return -mean_squared_error(
        y_valid,
        predictions
    ) ** 0.5


# Hyperparameter optimization
study = optuna.create_study(
    direction="maximize"
)

study.optimize(objective, n_trials=10)

best_params = study.best_params

print("\nBest Hyperparameters:")
print(best_params)

# Train final model using best parameters
best_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", Model(
        **best_params,
        random_state=42,
        n_jobs=-1
    ))
])

best_model.fit(X_train, y_train)

predictions = best_model.predict(X_test)

# Calculate evaluation metrics
if task == "classification":

    accuracy = accuracy_score(y_test, predictions)

    f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    metrics = {
        "accuracy": accuracy,
        "f1_macro": f1
    }

else:

    rmse = mean_squared_error(
        y_test, predictions
    ) ** 0.5

    r2 = r2_score(y_test, predictions)

    metrics = {
        "rmse": rmse,
        "r2_score": r2
    }

print("\nModel Evaluation:")
print(metrics)

# Configure MLflow
mlflow.set_tracking_uri(
    config["mlflow"]["tracking_uri"]
)

mlflow.set_experiment(
    config["mlflow"]["experiment_name"]
)

# Log experiment
with mlflow.start_run(
    run_name="RandomForest_Hyperparameter_Tuning"
) as run:

    mlflow.log_param("algorithm", "RandomForest")
    mlflow.log_param("task", task)
    mlflow.log_param("dataset", config["dataset"]["path"])
    mlflow.log_param("target", target)
    mlflow.log_param("training_records", len(X_train))
    mlflow.log_param("testing_records", len(X_test))

    mlflow.log_params(best_params)

    mlflow.log_metrics(metrics)

    # Save model locally
    model_path = ROOT / "models" / "best_model.pkl"

    joblib.dump(best_model, model_path)

    mlflow.log_artifact(str(model_path))

    # Save confusion matrix for classification
    if task == "classification":

        cm = confusion_matrix(y_test, predictions)

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm
        )

        display.plot()

        ROOT.joinpath("reports").mkdir(
            parents=True, exist_ok=True
        )

        image_path = ROOT / "reports" / "confusion_matrix.png"

        plt.savefig(image_path)
        plt.close()

        mlflow.log_artifact(str(image_path))

    # Log model
    mlflow.sklearn.log_model(
    best_model,
    artifact_path="model",
    skops_trusted_types=[
        "numpy.dtype",
        "sklearn.tree._tree.Tree"
    ]
)

    run_id = run.info.run_id

print("\nExperiment logged successfully.")
print("Run ID:", run_id)

# Register model
model_name = "MLOps_Laboratory_Model"

model_uri = f"runs:/{run_id}/model"

registered_model = mlflow.register_model(
    model_uri=model_uri,
    name=model_name
)

print("\nModel registered successfully.")
print("Model Name:", model_name)
print("Model Version:", registered_model.version)

# Assign champion alias
client = MlflowClient(
    tracking_uri=config["mlflow"]["tracking_uri"]
)

client.set_registered_model_alias(
    model_name,
    "champion",
    registered_model.version
)

print("Champion alias assigned.")

print("\nExperiment 4 completed successfully.")
