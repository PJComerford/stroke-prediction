import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# 1. Load datasets
train = pd.read_csv("data/processed/train.csv")
dev = pd.read_csv("data/processed/development.csv")

X_train = train.drop(columns="stroke")
y_train = train["stroke"]

X_dev = dev.drop(columns="stroke")
y_dev = dev["stroke"]

# 2. Identify feature types
numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    exclude=["number"]
).columns.tolist()

# 3. Recreate the preprocessing pipeline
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

# 4. Recreate the selected Logistic Regression model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        C=100,
        class_weight=None,
        max_iter=2000,
        random_state=28
    ))
])

# 5. Fit on training data only
print("Training Logistic Regression...")
model.fit(X_train, y_train)

# 6. Predict probabilities on development data
probabilities = model.predict_proba(X_dev)[:, 1]

# 7. Compare classification thresholds
thresholds = [0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.50]

results = []

for threshold in thresholds:
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_dev, predictions, labels=[0, 1]
    ).ravel()

    results.append({
        "threshold": threshold,
        "predicted_strokes": int(predictions.sum()),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
        "precision": precision_score(
            y_dev, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_dev, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_dev, predictions, zero_division=0
        )
    })

results_df = pd.DataFrame(results)

# 8. Display and save results
print("\nThreshold comparison:")
print(results_df.round(3).to_string(index=False))

results_df.to_csv(
    "reports/logistic_regression_threshold_analysis.csv",
    index=False
)

print("\nSaved to reports/logistic_regression_threshold_analysis.csv")
print("\nActual stroke cases in development data:", int(y_dev.sum()))
