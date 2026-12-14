import time
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]
TEST_PATH = ROOT / "data/processed/test.csv"
REPORT_PATH = ROOT / "reports/model_version_comparison.csv"

MODELS = {
    "logistic_regression_v1": ROOT / "models/logistic_regression_v1.joblib",
    "logistic_regression_v2": ROOT / "models/logistic_regression_v2.joblib"
}

THRESHOLD = 0.15

test = pd.read_csv(TEST_PATH)
X_test = test.drop(columns="stroke")
y_test = test["stroke"]

results = []

for version, model_path in MODELS.items():
    model = joblib.load(model_path)

    start_time = time.time()
    probabilities = model.predict_proba(X_test)[:, 1]
    inference_time = time.time() - start_time

    predictions = (probabilities >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    results.append({
        "model_version": version,
        "test_records": len(test),
        "threshold": THRESHOLD,
        "roc_auc": roc_auc_score(y_test, probabilities),
        "average_precision": average_precision_score(
            y_test, probabilities
        ),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "inference_time_seconds": inference_time
    })

comparison = pd.DataFrame(results)

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
comparison.to_csv(REPORT_PATH, index=False)

print("\nMODEL VERSION COMPARISON")
print("------------------------")
print(comparison.to_string(index=False))
print(f"\nResults saved to: {REPORT_PATH}")
print("\nBoth models were evaluated on the same unchanged test set.")
