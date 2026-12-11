# 1. Import required libraries

import time
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold
)

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score
)

# 2. Load training and development datasets

train = pd.read_csv("data/processed/train.csv")
dev = pd.read_csv("data/processed/development.csv")

X_train = train.drop(columns="stroke")
y_train = train["stroke"]

X_dev = dev.drop(columns="stroke")
y_dev = dev["stroke"]

# 3. Display dataset information

print("Training dataset:", X_train.shape)
print("Development dataset:", X_dev.shape)

print("\nStroke distribution in training data:")
print(y_train.value_counts())

# 4. Set up cross-validation

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=28
)

print("\n5-fold stratified cross-validation configured.")

# 5. Identify numerical and categorical features

numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    exclude=["number"]
).columns.tolist()

print("\nNumerical features:", numeric_features)
print("Categorical features:", categorical_features)


# 6. Create preprocessing pipelines

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Numerical preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# Combine preprocessing
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

print("\nPreprocessing pipelines successfully configured.")

# 7. Define the five models and their hyperparameter search spaces

models = {

    "Logistic Regression": {
        "pipeline": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(
                max_iter=2000,
                random_state=28
            ))
        ]),
        "parameters": {
            "classifier__C": [0.01, 0.1, 1, 10, 100],
            "classifier__class_weight": [None, "balanced"]
        }
    },

    "Random Forest": {
        "pipeline": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(
                random_state=28
            ))
        ]),
        "parameters": {
            "classifier__n_estimators": [100, 200, 300],
            "classifier__max_depth": [None, 5, 10, 20],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__class_weight": [None, "balanced"]
        }
    },

    "Gradient Boosting": {
        "pipeline": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", GradientBoostingClassifier(
                random_state=28
            ))
        ]),
        "parameters": {
            "classifier__n_estimators": [50, 100, 200],
            "classifier__learning_rate": [0.01, 0.05, 0.1],
            "classifier__max_depth": [1, 2, 3],
            "classifier__min_samples_split": [2, 5, 10]
        }
    },

    "SVM": {
        "pipeline": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", SVC(
                probability=True,
                random_state=28
            ))
        ]),
        "parameters": {
            "classifier__C": [0.1, 1, 10, 100],
            "classifier__kernel": ["linear", "rbf"],
            "classifier__class_weight": [None, "balanced"]
        }
    },

    "Neural Network": {
        "pipeline": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", MLPClassifier(
                max_iter=500,
                early_stopping=True,
                random_state=28
            ))
        ]),
        "parameters": {
            "classifier__hidden_layer_sizes": [
                (32,),
                (64,),
                (64, 32),
                (100, 50)
            ],
            "classifier__alpha": [0.0001, 0.001, 0.01],
            "classifier__learning_rate_init": [0.001, 0.01]
        }
    }

}

print("\nFive model configurations successfully created.")

for model_name in models:
    print("-", model_name)

    # 8. Configure randomised hyperparameter search

search_settings = {
    "n_iter": 15,
    "scoring": "average_precision",
    "cv": cv,
    "random_state": 28,
    "n_jobs": 1,
    "verbose": 1
}

print("\nRandomised hyperparameter search configured.")
print("Combinations per model:", search_settings["n_iter"])
print("Cross-validation folds:", cv.get_n_splits())
print("Primary scoring metric: Average Precision")

# 9. Configure MLflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Stroke Prediction - Milestone 3")


# 10. Train and evaluate all five models

results = []

for model_name, config in models.items():

    print("\n" + "=" * 60)
    print(f"Training: {model_name}")
    print("=" * 60)

    with mlflow.start_run(run_name=model_name):

        # Start training timer
        start_time = time.time()

        # Configure randomised search
        search = RandomizedSearchCV(
            estimator=config["pipeline"],
            param_distributions=config["parameters"],
            **search_settings
        )

        # Fit using training data only
        search.fit(X_train, y_train)

        training_time = time.time() - start_time

        # Retrieve best model
        best_model = search.best_estimator_

        # Predict probabilities on development data
        probabilities = best_model.predict_proba(X_dev)[:, 1]

        # Use 0.50 threshold for initial comparison
        predictions = (probabilities >= 0.50).astype(int)

        # Calculate development metrics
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
            "best_cv_average_precision": search.best_score_,
            "training_time_seconds": training_time
        }

        # Record experiment parameters
        mlflow.log_param("model_type", model_name)
        mlflow.log_param("random_state", 28)
        mlflow.log_param("search_iterations", 15)
        mlflow.log_param("cv_folds", 5)
        mlflow.log_param("scoring_metric", "average_precision")
        mlflow.log_param("training_records", len(X_train))
        mlflow.log_param("development_records", len(X_dev))
        mlflow.log_params({
            key: str(value)
            for key, value in search.best_params_.items()
        })

        # Record performance metrics
        mlflow.log_metrics(metrics)

        # Save best model
        mlflow.sklearn.log_model(
            best_model,
            name="best_model",
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.tree._tree.Tree",
                "sklearn.neural_network._stochastic_optimizers.AdamOptimizer"
            ]
        )
        # Save results for comparison
        results.append({
            "model": model_name,
            **metrics,
            "best_parameters": str(search.best_params_)
        })

        print("\nBest parameters:", search.best_params_)

        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")


# 11. Save comparison results

results_df = pd.DataFrame(results)

results_df.to_csv(
    "reports/milestone3_model_comparison.csv",
    index=False
)

print("\n" + "=" * 60)
print("ALL MODEL EXPERIMENTS COMPLETED")
print("=" * 60)

print(
    results_df[
        ["model", "roc_auc", "average_precision",
         "best_cv_average_precision", "training_time_seconds"]
    ].to_string(index=False)
)

print("\nResults saved to reports/milestone3_model_comparison.csv")