# Model Lifecycle and Deployment Decision

## Model Versions

- Model v1: Original Logistic Regression model trained on 3,575 records.
- Model v2: Retrained Logistic Regression model trained on 4,342 records, combining the original training and development datasets.

## Evaluation Method

Both models were evaluated on the same unchanged test dataset containing 767 records.

The classification threshold was kept at 0.15 for both models to ensure a consistent comparison. This model-version experiment was separate from the subsequent threshold analysis, which selected 0.05 for the inference API. Model v1 remains active; only its API classification threshold has changed.

## Results

| Metric | Model v1 | Model v2 |
|---|---:|---:|
| ROC-AUC | 0.858941 | 0.858164 |
| Average Precision | 0.181936 | 0.177981 |
| Precision | 0.216216 | 0.191781 |
| Recall | 0.432432 | 0.378378 |
| F1 Score | 0.288288 | 0.254545 |

## Deployment Decision

Model v2 was successfully retrained using the expanded training dataset.

However, its performance was slightly lower than model v1 across all five evaluation metrics.

Therefore, model v1 remains the active production model.

Model v2 is retained as an experimental candidate and is not promoted.

This demonstrates a validation-based model promotion process rather than automatically deploying every newly trained model.

## Limitations

The expanded dataset was created by combining the original training and development datasets. It represents a retrospective retraining simulation, not newly collected patient data.

The test dataset remained unchanged throughout the experiment.
