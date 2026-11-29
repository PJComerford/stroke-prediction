# Model Card – Stroke Prediction

## 1. Model Overview

**Project:** Stroke Prediction  
**Milestone:** 3 – Model Development and MLOps  
**Model:** Logistic Regression  
**Task:** Binary classification  
**Target variable:** `stroke` (0 = no recorded stroke, 1 = recorded stroke)

This model was developed to investigate whether demographic, health and lifestyle characteristics can be used to classify whether a stroke outcome is recorded in an individual's data.

The selected model is intended for educational machine-learning experimentation. It is not a clinical prediction system and must not be used to diagnose patients or guide medical decisions.

## 2. Intended Use

The intended use is to:
- Demonstrate the development and evaluation of a binary classification model.
- Explore the effect of class imbalance on model performance.
- Compare different model families and hyperparameter configurations.
- Investigate the trade-off between precision and recall when identifying stroke cases.

The model is intended for educational and research purposes only.

## 3. Training Data

The model uses the Stroke Prediction Dataset published on Kaggle by fedesoriano.

**Dataset:** [Stroke Prediction Dataset – Kaggle](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset)

The original dataset contained 5,110 records and 12 columns. One record labelled `gender = Other` was excluded from the modelling dataset, leaving 5,109 records and all 249 recorded stroke cases.

The data was divided using a stratified 70/15/15 split:

| Dataset | Records | Stroke cases |
|---|---:|---:|
| Training | 3,575 | 175 |
| Development | 767 | 37 |
| Test | 767 | 37 |

The model uses the following predictor variables:

- Gender
- Age
- Hypertension
- Heart disease
- Ever married
- Work type
- Residence type
- Average glucose level
- BMI
- Smoking status

The `id` column is excluded because it is an identifier rather than a meaningful predictor.

## 4. Model Architecture and Training

Logistic Regression was selected as the final model because it provides a relatively simple and interpretable baseline for a binary classification problem. It also performed competitively against the alternative model families tested.

The final tuned configuration was:

| Parameter | Value |
|---|---|
| Model | Logistic Regression |
| C | 100 |
| Class weight | None |
| Maximum iterations | 2,000 |
| Random state | 28 |

Preprocessing was included within a scikit-learn pipeline:

- Numerical features: missing values imputed using the median, followed by standardisation.
- Categorical features: missing values imputed using the most frequent value, followed by one-hot encoding.
- The preprocessing pipeline was fitted using training data to avoid data leakage.

Hyperparameter optimisation used RandomizedSearchCV with stratified five-fold cross-validation. Average precision was used as the primary optimisation metric because the dataset contains a relatively small proportion of positive stroke cases.

### 5. Performance

The selected Logistic Regression model achieved the following results:

| Metric | Cross-validation / Development |
|---|---:|
| Cross-validation average precision | 0.2224 |
| Development average precision | 0.2315 |
| Development ROC-AUC | 0.8280 |

The default classification threshold of 0.50 did not identify any positive stroke cases on the development dataset. An exploratory threshold analysis identified 0.15 as the threshold with the highest F1 score among those tested.

The final evaluation on the previously untouched test dataset produced:

| Metric | Test result |
|---|---:|
| ROC-AUC | 0.8589 |
| Average precision | 0.1819 |
| Precision | 0.2162 |
| Recall | 0.4324 |
| F1 score | 0.2883 |
| Training time | 0.07 seconds |

At the selected threshold of 0.15, the test confusion matrix was:

| Outcome | Count |
|---|---:|
| True positives | 16 |
| False positives | 58 |
| True negatives | 672 |
| False negatives | 21 |

The model identified 16 of the 37 stroke cases in the test dataset. However, it also produced 58 false positive predictions.

The test ROC-AUC was higher than the development ROC-AUC, while average precision was lower. This highlights the importance of considering multiple evaluation metrics, particularly when working with an imbalanced dataset.

The test results are based on only 37 positive cases and should therefore be interpreted cautiously. The model is not suitable for clinical use.

## 6. Limitations

There are several important limitations:

- The dataset is imbalanced, with only approximately 4.9% of records labelled as stroke cases.
- The development dataset contains only 37 positive cases, meaning performance estimates may be sensitive to individual predictions.
- The original dataset's collection methods, population coverage and representativeness are not fully documented.
- The model predicts whether a stroke outcome is recorded in the supplied dataset; this does not establish that it can predict future strokes.
- The model may produce false positives and false negatives.
- The selected threshold was explored using the development data and requires further validation.
- Calibration and subgroup fairness have not yet been fully evaluated.

## 7. Ethical Considerations

The dataset contains health-related and demographic information. Although the identifier column is excluded from model features, this does not independently guarantee anonymity.

The exclusion of the single record labelled `gender = Other` may also affect representation. This decision should be considered when interpreting the model's results.

The model must not be used for clinical decisions, patient screening or medical diagnosis. Further validation using appropriate clinical data and oversight would be required before any real-world medical application could be considered.

## 8. Reproducibility

The project uses Python and scikit-learn, with dependencies recorded in `requirements.txt`.

Reproducibility is supported through:
- A fixed random state of 28 for relevant experiments.
- Stratified training, development and test partitions.
- Preprocessing pipelines.
- Recorded hyperparameters and evaluation metrics using MLflow.
- Experiment scripts and generated results stored in the project repository.

The final model experiments and their parameters can be reviewed through the MLflow tracking database generated locally.

## 9. Future Improvements

Potential future improvements include:

- Completing final evaluation on the untouched test dataset.
- Selecting the classification threshold using training cross-validation predictions rather than the development results.
- Investigating probability calibration.
- Conducting subgroup performance and fairness analysis.
- Evaluating the model on a more representative external dataset.
- Investigating whether additional features or alternative modelling approaches improve performance.
