
import time
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# --------------------------------------------------
# 1. Load the training and test datasets
# --------------------------------------------------

train = pd.read_csv("data/processed/train.csv")
test = pd.read_csv("data/processed/test.csv")

X_train = train.drop(columns="stroke")
y_train = train["stroke"]

X_test = test.drop(columns="stroke")
y_test = test["stroke"]

# --------------------------------------------------
# 2. Define numerical and categorical features
# --------------------------------------------------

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

# --------------------------------------------------
# 3. Create the preprocessing pipeline
# --------------------------------------------------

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

# --------------------------------------------------
# 4. Create the selected Logistic Regression model
# --------------------------------------------------

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        C=100,
        class_weight=None,
        max_iter=2000,
        random_state=28
    ))
])

# --------------------------------------------------
# 5. Train the model
# --------------------------------------------------

start_time = time.time()

model.fit(X_train, y_train)

training_time = time.time() - start_time

# --------------------------------------------------
# 6. Generate predictions on the test dataset
# --------------------------------------------------

test_probabilities = model.predict_proba(X_test)[:, 1]

# Use the threshold explored during development analysis
threshold = 0.15

test_predictions = (
    test_probabilities >= threshold
).astype(int)

# --------------------------------------------------
# 7. Calculate evaluation metrics
# --------------------------------------------------

roc_auc = roc_auc_score(y_test, test_probabilities)

average_precision = average_precision_score(
    y_test, test_probabilities
)

precision = precision_score(
    y_test, test_predictions, zero_division=0
)

recall = recall_score(
    y_test, test_predictions, zero_division=0
)

f1 = f1_score(
    y_test, test_predictions, zero_division=0
)

tn, fp, fn, tp = confusion_matrix(
    y_test, test_predictions, labels=[0, 1]
).ravel()

# --------------------------------------------------
# 8. Display the results
# --------------------------------------------------

print("\nFINAL TEST SET EVALUATION")
print("-------------------------")

print(f"Training time: {training_time:.2f} seconds")
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"Average Precision: {average_precision:.4f}")
print(f"Precision at threshold {threshold}: {precision:.4f}")
print(f"Recall at threshold {threshold}: {recall:.4f}")
print(f"F1 Score at threshold {threshold}: {f1:.4f}")

print("\nCONFUSION MATRIX")
print("----------------")
print(f"True Negatives: {tn}")
print(f"False Positives: {fp}")
print(f"False Negatives: {fn}")
print(f"True Positives: {tp}")

print("\nCLASSIFICATION REPORT")
print("---------------------")
print(classification_report(
    y_test,
    test_predictions,
    zero_division=0
))

# --------------------------------------------------
# 9. Save the results
# --------------------------------------------------

results = pd.DataFrame([{
    "model": "Logistic Regression",
    "threshold": threshold,
    "training_time_seconds": training_time,
    "roc_auc": roc_auc,
    "average_precision": average_precision,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "true_negatives": tn,
    "false_positives": fp,
    "false_negatives": fn,
    "true_positives": tp
}])

results.to_csv(
    "reports/final_test_evaluation.csv",
    index=False
)

print("\nResults saved to reports/final_test_evaluation.csv")
