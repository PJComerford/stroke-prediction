
import time
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# --------------------------------------------------
# 1. Load training and development data
# --------------------------------------------------

train = pd.read_csv("data/processed/train.csv")
dev = pd.read_csv("data/processed/development.csv")

X_train = train.drop(columns="stroke")
y_train = train["stroke"]

X_dev = dev.drop(columns="stroke")
y_dev = dev["stroke"]


# --------------------------------------------------
# 2. Identify numerical and categorical columns
# --------------------------------------------------

numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    exclude=["number"]
).columns.tolist()


# --------------------------------------------------
# 3. Build preprocessing pipeline
# --------------------------------------------------

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])


# --------------------------------------------------
# 4. Build Logistic Regression model
# --------------------------------------------------

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=2000,
        random_state=28
    ))
])


# --------------------------------------------------
# 5. Run experiment and track with MLflow
# --------------------------------------------------

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Stroke Prediction - Milestone 3")

with mlflow.start_run(run_name="baseline_logistic_regression"):

    start_time = time.time()

    model.fit(X_train, y_train)

    training_time = time.time() - start_time

    probabilities = model.predict_proba(X_dev)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    metrics = {
        "roc_auc": roc_auc_score(y_dev, probabilities),
        "average_precision": average_precision_score(
            y_dev, probabilities
        ),
        "precision_0.50": precision_score(
            y_dev, predictions, zero_division=0
        ),
        "recall_0.50": recall_score(
            y_dev, predictions, zero_division=0
        ),
        "f1_0.50": f1_score(
            y_dev, predictions, zero_division=0
        ),
        "training_time_seconds": training_time
    }

    mlflow.log_param("model_type", "Logistic Regression")
    mlflow.log_param("max_iter", 2000)
    mlflow.log_param("random_state", 28)
    mlflow.log_param("training_records", len(X_train))
    mlflow.log_param("validation_records", len(X_dev))

    mlflow.log_metrics(metrics)

    mlflow.sklearn.log_model(
        model,
        name="baseline_logistic_regression",
        skops_trusted_types=["numpy.dtype"]
    )

    print("\nBaseline experiment completed")
    print("--------------------------------")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nExperiment successfully recorded in MLflow.")
