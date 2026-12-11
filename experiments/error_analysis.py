import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

# Load data
train = pd.read_csv("data/processed/train.csv")
dev = pd.read_csv("data/processed/development.csv")

X_train = train.drop(columns="stroke")
y_train = train["stroke"]

X_dev = dev.drop(columns="stroke")
y_dev = dev["stroke"]

# Preprocessing
numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    exclude=["number"]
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
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# Recreate selected model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        C=100,
        class_weight=None,
        max_iter=2000,
        random_state=28
    ))
])

model.fit(X_train, y_train)

# Predict at the selected development threshold
probabilities = model.predict_proba(X_dev)[:, 1]
threshold = 0.15
predictions = (probabilities >= threshold).astype(int)

# Create error analysis dataset
analysis = X_dev.copy()
analysis["actual_stroke"] = y_dev.values
analysis["predicted_probability"] = probabilities
analysis["predicted_stroke"] = predictions

analysis["outcome"] = np.select(
    [
        (analysis["actual_stroke"] == 1) & (analysis["predicted_stroke"] == 1),
        (analysis["actual_stroke"] == 0) & (analysis["predicted_stroke"] == 0),
        (analysis["actual_stroke"] == 0) & (analysis["predicted_stroke"] == 1),
        (analysis["actual_stroke"] == 1) & (analysis["predicted_stroke"] == 0)
    ],
    ["True Positive", "True Negative", "False Positive", "False Negative"],
    default="Unknown"
)

# Summarise all four outcomes
print("\\nPrediction outcome counts:")
print(analysis["outcome"].value_counts())

print("\\nAverage characteristics by outcome:")
print(
    analysis.groupby("outcome")[
        ["age", "avg_glucose_level", "bmi",
         "hypertension", "heart_disease"]
    ].mean().round(2)
)

# Save detailed results
analysis.to_csv(
    "reports/logistic_regression_error_analysis.csv",
    index=False
)

print("\nSaved to reports/logistic_regression_error_analysis.csv")
