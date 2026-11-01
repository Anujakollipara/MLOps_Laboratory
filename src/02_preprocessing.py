
import sys
sys.path.append("src")

import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split

from common import load_dataset, load_config

df, target = load_dataset()
config = load_config()

X = df.drop(columns=[target])
y = df[target]

numeric_columns = X.select_dtypes(
    include="number"
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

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

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=config["model"]["test_size"],
    random_state=config["model"]["random_state"],
    stratify=y if config["dataset"]["task"] == "classification"
    and y.value_counts().min() >= 2 else None
)

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

joblib.dump(
    preprocessor,
    "models/preprocessor.pkl"
)

joblib.dump(
    {
        "X_train": X_train_processed,
        "X_test": X_test_processed,
        "y_train": y_train,
        "y_test": y_test
    },
    "data/processed/processed_data.pkl"
)

print("Automated preprocessing completed.")

print("Training records:", X_train.shape[0])
print("Testing records:", X_test.shape[0])

print("Training feature shape:", X_train_processed.shape)
print("Testing feature shape:", X_test_processed.shape)

print("Preprocessor saved successfully.")
