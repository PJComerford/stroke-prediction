import mlflow
import pandas as pd

# Connect to the existing MLflow database
mlflow.set_tracking_uri("sqlite:///mlflow.db")

experiment = mlflow.get_experiment_by_name(
    "Stroke Prediction - Milestone 3"
)

runs = mlflow.search_runs([experiment.experiment_id])

# Keep only the five successful, tuned model experiments
model_names = [
    "Logistic Regression",
    "Random Forest",
    "Gradient Boosting",
    "SVM",
    "Neural Network",
]

results = runs[
    (runs["status"] == "FINISHED")
    & (runs["params.model_type"].isin(model_names))
    & (runs["metrics.best_cv_average_precision"].notna())
].copy()

# Keep the most recent run for each model
results = results.sort_values("start_time", ascending=False)
results = results.drop_duplicates(
    subset="params.model_type",
    keep="first"
)

# Select the useful comparison fields
columns = [
    "run_id",
    "tags.mlflow.runName",
    "params.model_type",
    "metrics.best_cv_average_precision",
    "metrics.average_precision",
    "metrics.roc_auc",
    "metrics.precision_0.50",
    "metrics.recall_0.50",
    "metrics.f1_0.50",
    "metrics.training_time_seconds",
]

# Include the tuned hyperparameters
columns += [
    col for col in results.columns
    if col.startswith("params.classifier__")
]

comparison = results[columns].copy()

# Give the columns clearer names
comparison.columns = [
    col.replace("tags.mlflow.runName", "run_name")
       .replace("params.model_type", "model")
       .replace("metrics.", "")
       .replace("training_time_seconds", "tuning_time_seconds")
       .replace("best_cv_average_precision", "cv_average_precision")
       .replace("average_precision", "development_average_precision")
       .replace("roc_auc", "development_roc_auc")
       .replace("precision_0.50", "precision_at_0.50")
       .replace("recall_0.50", "recall_at_0.50")
       .replace("f1_0.50", "f1_at_0.50")
       .replace("params.classifier__", "best_")
    for col in comparison.columns
]

comparison = comparison.sort_values(
    "development_average_precision",
    ascending=False
)

comparison.to_csv(
    "reports/milestone3_model_comparison.csv",
    index=False
)

print(comparison.to_string(index=False))
print("\nSaved to reports/milestone3_model_comparison.csv")
