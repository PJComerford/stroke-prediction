import time
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression


ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data/processed/train.csv"
DEV_PATH = ROOT / "data/processed/development.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "logistic_regression_v2.joblib"

# Combine original training data with development data
train = pd.read_csv(TRAIN_PATH)
development = pd.read_csv(DEV_PATH)

expanded_train = pd.concat(
    [train, development],
    ignore_index=True
)

X_train = expanded_train.drop(columns="stroke")
y_train = expanded_train["stroke"]

numerical_features = [
    "age",
    "avg_glucose_level",
    "bmi"
]

categorical_features = [
    "gender",
    "hypertension",
    "heart_disease",
    "ever_married",
    "work_type",
    "Residence_type",
    "smoking_status"
]

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        C=100,
        class_weight=None,
        max_iter=2000,
        random_state=28
    ))
])

start_time = time.time()
model.fit(X_train, y_train)
training_time = time.time() - start_time

MODEL_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_PATH)

print("Retrained model saved successfully.")
print(f"Original training records: {len(train)}")
print(f"Development records added: {len(development)}")
print(f"Expanded training records: {len(expanded_train)}")
print(f"Stroke cases: {int(y_train.sum())}")
print(f"Training time: {training_time:.4f} seconds")
print(f"Model saved to: {MODEL_PATH}")
