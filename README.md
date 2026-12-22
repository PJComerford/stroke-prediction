# stroke-prediction
1. Project Overview
   In this project I will aim to use Machine Learning to predict stroke occurence from health related and demographic data. The project uses a dataset found of kaggle. I will investigate the quality of the data, process it, and build the model using the dataset. The target variable is whether a stroke was recordedmor not.

2. Dataset
   The source dataset can be found at: https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset?resource=download
   The dataset contains 5,110 records and 12 columns, including demographic characteristics, health indicators, lifestyle information and the binary stroke target. The dataset has some missing BMI values and a pretty big class imbalance as only 4.9% of the results had a stroke.

3. Repository Structure


The project is organised into the following directories and files:

```text
stroke-prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── reports/
│   └── figures/
│
├── src/
│   ├── explore_data.py
│   ├── prepare_data.py
│   ├── train_model.py
│   ├── cross_validate_models.py
│   └── compare_class_weighting.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

data/raw/: Original dataset downloaded from Kaggle.

data/processed/: Generated training, development and test datasets.

reports/: Generated evaluation results and prediction outputs.

reports/figures/: Visualisations produced during exploratory data analysis.

src/explore_data.py: Performs exploratory data analysis and generates visualisations.

src/prepare_data.py: Validates the dataset, handles the excluded record and creates the stratified data splits.

src/train_model.py: Trains the SMOTENC logistic regression model and evaluates it on the development dataset.

src/cross_validate_models.py: Compares baseline logistic regression and SMOTENC using five-fold cross-validation.

src/compare_class_weighting.py: Compares baseline, class-weighted and SMOTENC approaches using five-fold cross-validation.

4. Environment Setup
   Python and a virtual environment are used to isolate project dependencies.

From the project root, create and activate a virtual environment:

python3 -m venv .venv
source .venv/bin/activate

Install the project dependencies:

python -m pip install -r requirements.txt

Ensure the downloaded dataset is in the expected location before running scripts that require it.

5. Running The Project:
   All commands should be executed from the project root with the virtual environment activated.


7. Data Handling and Preparation

The original dataset is validated before modelling.

Validation checks include:

- Expected columns and data types.
- Missing values.
- Duplicate records and identifiers.
- Numerical ranges and binary variables.
- Valid categorical values.

The single record with `gender = Other` is excluded from the modelling dataset. The original raw dataset is retained unchanged.

The remaining 5,109 records are divided using stratified sampling:

| Dataset | Records | Stroke cases | Percentage |
|---|---:|---:|---:|
| Training | 3,575 | 175 | 70% |
| Development | 767 | 37 | 15% |
| Test | 767 | 37 | 15% |
| **Total** | **5,109** | **249** | **100% |

A random seed of 28 is used to ensure reproducibility.

Missing BMI values are retained during data preparation and imputed using the median, fitted on the relevant training data. Categorical missing values are handled using the most frequent category.

The development and test datasets are kept separate from the cross-validation experiments.


7. Model Evaluation

The project investigates different approaches to handling the imbalance between stroke and non-stroke records.

Three approaches are compared:

1. **Baseline logistic regression:** Uses the original training class distribution.
2. **Class-weighted logistic regression:** Applies balanced class weights to give greater importance to the minority class.
3. **SMOTENC:** Generates synthetic minority-class records while accounting for categorical features.

Stratified five-fold cross-validation is performed using the training dataset.

The main evaluation metrics are:

- **ROC-AUC:** Measures the model's ability to distinguish between the two classes across classification thresholds.
- **Average Precision:** Summarises precision and recall performance, this is very useful in my case as the positive class is rare.
- **Precision:** Measures how many predicted stroke cases were actually stroke cases.
- **Recall:** Measures how many recorded stroke cases were identified.
- **F1-score:** Combines precision and recall into a single measure.

Different classification thresholds are also investigated to understand the trade-off between identifying stroke cases and generating false positives.

### Cross-validation results

The following table shows the mean results across five folds:

| Metric | Baseline | Class-weighted | SMOTENC |
|---|---:|---:|---:|
| ROC-AUC | 0.836 | 0.835 | 0.792 |
| Average Precision | 0.221 | 0.202 | 0.181 |
| Recall (0.50 threshold) | 0.011 | 0.794 | 0.600 |
| Recall (0.10 threshold) | 0.571 | 0.994 | 0.966 |
| Recall (0.05 threshold) | 0.777 | 0.994 | 0.989 |

The baseline model achieves the highest ROC-AUC and Average Precision. Class weighting substantially increases recall, although this comes at the cost of lower precision.

These results demonstrate the trade-offs involved in modelling an imbalanced classification dataset.

The test dataset has not been used for model selection or cross-validation, it has been reserved for the final evaluation.

8. Limitations and next steps
The dataset has several limitations:
    - The positive stroke class is quite small
    - Missing BMI values must be imputed
    - Recorded associations do not necessarily mean relationships are causal.
Future work could include external validation using additional patient data, further investigation of classification thresholds, and evaluation of the model's performance across different populations.

9. Reproducibility
Fixed random seeds and saved data splits were used to support reproducibility

All Python dependencies are listed in requirements.txt

The raw dataset must be downloaded separately from Kaggle. Processed datasets, figures and evaluation outputs are generated by running the scripts in the order described above.

---

# Milestone 3 – Model Development and MLOps

## Milestone 3 Repository Tree

The project structure has been extended to include the new model experiments, MLflow tracking and evaluation outputs developed during Milestone 3.

```text
stroke-prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── train.csv
│       ├── development.csv
│       └── test.csv
│
├── experiments/
│   ├── baseline_experiment.py
│   ├── model_comparison.py
│   ├── recover_comparison.py
│   ├── threshold_analysis.py
│   ├── error_analysis.py
│   └── final_test_evaluation.py
│
├── reports/
│   ├── figures/
│   ├── environment_freeze.txt
│   ├── milestone3_model_comparison.csv
│   ├── logistic_regression_threshold_analysis.csv
│   ├── logistic_regression_error_analysis.csv
│   ├── final_test_evaluation.csv
│   └── model_card.md
│
├── src/
│   ├── explore_data.py
│   ├── prepare_data.py
│   ├── train_model.py
│   ├── cross_validate_models.py
│   └── compare_class_weighting.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

The `experiments/` directory contains the scripts used for model comparison, hyperparameter optimisation, threshold analysis, error analysis and final test evaluation.

The `reports/` directory contains the generated experiment results, environment information, evaluation outputs and model card.

MLflow tracking data is stored locally in `mlflow.db` and is excluded from Git using `.gitignore`.

## 10. Model Selection

Milestone 3 extends the initial logistic regression experiments by investigating five different model families:

1. Logistic Regression
2. Random Forest
3. Gradient Boosting
4. Support Vector Machine (SVM)
5. Neural Network (MLP)

These models were selected to compare different approaches to binary classification using a relatively small, tabular dataset.

Logistic Regression was retained as the selected model. Although the SVM achieved the highest development average precision, Logistic Regression provided competitive performance, substantially faster training and a simpler, more interpretable approach.

Average Precision was selected as the primary optimisation metric because the dataset is highly imbalanced, with approximately 4.9% positive stroke cases.

## 11. Hyperparameter Optimisation

RandomizedSearchCV was used to investigate different hyperparameter configurations for each model.

The search used:
- Stratified five-fold cross-validation.
- The training dataset only.
- Average Precision as the scoring metric.
- A fixed random state of 28.
- Up to 15 randomly selected configurations per model.

The best configurations were selected based on their cross-validation Average Precision scores. The development dataset was subsequently used to compare model performance.

The Logistic Regression search examined all 10 available parameter combinations, while the other model searches sampled 15 configurations.

## 12. Model Comparison Results

The following table summarises the results of the five model experiments.

| Model | CV Average Precision | Development Average Precision | Development ROC-AUC | Tuning Time (seconds) |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.2224 | 0.2315 | 0.8280 | 0.91 |
| Random Forest | 0.2032 | 0.2253 | 0.8251 | 18.78 |
| Gradient Boosting | 0.1945 | 0.1939 | 0.8318 | 14.91 |
| SVM | 0.2027 | 0.2467 | 0.8399 | 695.09 |
| Neural Network | 0.1763 | 0.1727 | 0.8173 | 5.01 |

The SVM achieved the highest development Average Precision and ROC-AUC. However, its tuning process took approximately 695 seconds, considerably longer than the other models.

Logistic Regression achieved the highest cross-validation Average Precision and performed competitively on the development dataset, while requiring less than one second for its hyperparameter search.

Based on the combination of cross-validation performance, development performance, training efficiency and simplicity, Logistic Regression was selected for the final evaluation.

The tuning times represent the time taken to complete each hyperparameter search, rather than the time required to train a single final model.

## 13. MLflow Experiment Tracking

MLflow was introduced to record and compare the experiments conducted during Milestone 3.

The tracking system records information including:
- Model type.
- Hyperparameters.
- Cross-validation Average Precision.
- Development ROC-AUC and Average Precision.
- Precision, recall and F1-score.
- Hyperparameter search duration.
- Model artefacts where successfully logged.

Experiments were stored locally using an SQLite tracking database. The MLflow user interface can be started from the project root using:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

The interface allows the experiments to be reviewed and compared without relying solely on manually recorded results.

## 14. Compute Architecture

All experiments were conducted locally on an Apple Silicon MacBook Air.

The environment used:
- Operating system: macOS 26.6.2.
- Architecture: ARM64.
- Logical CPU cores: 8.
- Python version: 3.14.7.

A local CPU environment was considered appropriate because the dataset contains only 5,109 records and the selected models are relatively lightweight.

The experiments did not require distributed computing or GPU acceleration. The SVM search was considerably slower than the other searches, but the workload did not justify introducing a separate GPU or HPC environment.

This demonstrates that compute architecture should be selected based on the size and requirements of the workload rather than assuming that more powerful hardware is always necessary.

## 15. Final Test Evaluation

After model selection and hyperparameter optimisation were completed, the selected Logistic Regression model was evaluated using the previously reserved test dataset.

The final model used:
- C = 100.
- Class weight = None.
- Maximum iterations = 2,000.
- Random state = 28.
- Classification threshold = 0.15.

The final test results were:

| Metric | Test Result |
|---|---:|
| ROC-AUC | 0.8589 |
| Average Precision | 0.1819 |
| Precision | 0.2162 |
| Recall | 0.4324 |
| F1-score | 0.2883 |
| Training time | 0.07 seconds |

The confusion matrix was:

| Outcome | Count |
|---|---:|
| True positives | 16 |
| False positives | 58 |
| True negatives | 672 |
| False negatives | 21 |

The model identified 16 of the 37 recorded stroke cases in the test dataset. However, it also produced 58 false positive predictions.

The results demonstrate that the model can distinguish between the two classes to some extent, but its ability to identify positive cases while maintaining precision remains limited.

The test dataset was kept separate from hyperparameter optimisation and model selection. Its results are reported as the final evaluation rather than being used to make further model changes.

## 16. Threshold and Error Analysis

Additional analysis was conducted to investigate the effect of changing the classification threshold.

The default threshold of 0.50 resulted in no positive predictions on the development dataset. Lower thresholds increased recall but also produced more false positives.

A threshold of 0.15 achieved the highest F1-score among the thresholds investigated on the development dataset.

At this threshold, the development results were:

| Metric | Development Result |
|---|---:|
| Precision | 0.232 |
| Recall | 0.432 |
| F1-score | 0.302 |
| True positives | 16 |
| False positives | 53 |
| True negatives | 677 |
| False negatives | 21 |

Error analysis also investigated differences between false positive and false negative predictions.

False negative cases had a mean age of approximately 59 years, while false positive cases had a mean age of approximately 76 years. These are descriptive observations from the development dataset and do not establish causal relationships.

The analysis highlights the importance of investigating individual prediction errors rather than relying solely on overall performance metrics.

The selected threshold remains exploratory and would require further validation before any practical application.

### Additional High-Recall Threshold Experiment

Following feedback that false negatives may be particularly important in a medical prediction context, further threshold analysis was conducted.

A threshold of 0.05 was selected using the development dataset, where recall increased to 81.1%, compared with 43.2% at the original threshold of 0.15.

The selected threshold was subsequently evaluated on the unchanged test dataset. The results were:

| Metric | Threshold 0.15 | Threshold 0.05 |
|---|---:|---:|
| Precision | 0.2162 | 0.1392 |
| Recall | 0.4324 | 0.8919 |
| F1-score | 0.2883 | 0.2409 |
| True positives | 16 | 33 |
| False positives | 58 | 204 |
| True negatives | 672 | 526 |
| False negatives | 21 | 4 |

The lower threshold identified 33 of the 37 actual stroke cases, reducing false negatives from 21 to four. However, false positives increased from 58 to 204, while precision and F1-score decreased.

This demonstrates the trade-off between sensitivity and precision when selecting a classification threshold. The 0.05 threshold was adopted by the inference API as an experimental high-recall operating point. It is not a clinically validated threshold, and the model is intended for educational purposes only.

## 17. Model Card and Limitations

A model card has been created at:

`reports/model_card.md`

It documents the selected model, intended use, training data, architecture, performance, limitations, ethical considerations and reproducibility information.

The project remains an educational machine-learning investigation and is not suitable for clinical decision-making.

Important limitations include:
- The relatively small number of positive stroke cases.
- Potential bias and limited representativeness of the original dataset.
- False positive and false negative predictions.
- The need for further probability calibration and subgroup fairness analysis.
- The lack of external validation.

The model's results should not be interpreted as evidence that it can reliably predict future strokes in a real-world population.

## 18. Milestone 3 Conclusion

Milestone 3 extended the original project from preliminary logistic regression experiments into a broader model-development and evaluation workflow.

Five model families were compared, hyperparameters were optimised using cross-validation, and MLflow was introduced to support experiment tracking.

Logistic Regression was selected based on its combination of performance, efficiency and simplicity. The final evaluation achieved a ROC-AUC of 0.8589 and Average Precision of 0.1819 on the held-out test dataset.

The work demonstrates the importance of model selection, appropriate evaluation metrics, threshold analysis, experiment tracking and reproducibility when developing machine-learning systems for imbalanced datasets.
---

# Milestone 4 – Scalable Inference and Continuous Training

## 19. Inference API

A REST inference service was developed using FastAPI to make the trained stroke prediction model accessible through HTTP requests.

The API is implemented in `api/main.py` and loads the saved scikit-learn pipeline using Joblib.

Two endpoints are provided:

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Checks API availability and reports the active model version. |
| `/predict` | POST | Accepts patient information and returns a predicted stroke probability and classification. |

The prediction endpoint accepts demographic and health-related features, including age, gender, hypertension, heart disease, glucose level, BMI and smoking status.

The API applies a classification threshold of 0.05, selected through additional analysis of the development dataset to prioritise recall. It returns the predicted probability, risk percentage, classification and model version. The threshold is configurable in the API implementation and is separate from the original model-version comparison, which used 0.15 for both models.

Input validation is implemented using Pydantic. The service also includes a disclaimer explaining that predictions are for educational purposes and are not medical diagnoses.

## 20. Model Versioning and Registry

A model registry was introduced in `config/model_registry.json`.

The registry identifies the active model version and stores the corresponding model file path and status.

Two model versions are recorded:

- `logistic_regression_v1`: Original selected model.
- `logistic_regression_v2`: Retrained model evaluated but not promoted.

The API reads the registry when it starts and loads the model identified as active. This separates model selection from the API implementation and makes it easier to change or roll back the deployed model version.

Version 1 remains active because the retrained model did not demonstrate improved performance.

## 21. Load Testing and Inference Performance

Locust was used to perform practical load testing against the FastAPI inference service.

The load test simulated concurrent users sending POST requests to the `/predict` endpoint.

A test with 50 concurrent users was successfully demonstrated.

The recorded performance results included:

| Metric | Result |
|---|---:|
| Concurrent users | 50 |
| Requests recorded | 4,526 |
| Failed requests | 0 |
| Average response time | 7.57 ms |
| Median response time | 5 ms |
| 95th percentile response time | 14 ms |
| 99th percentile response time | 48 ms |
| Observed throughput | Approximately 25 requests/second |

The service handled the tested workload without recorded request failures. The response-time percentiles indicate that most requests were processed quickly under the tested conditions.

These results were obtained on a local Apple Silicon MacBook Air. They should not be interpreted as production infrastructure capacity or as evidence of performance under substantially larger workloads.

Locust can be started from the project root using:

```bash
locust -f tests/locustfile.py --host http://127.0.0.1:8000
```

The Locust dashboard is available at `http://localhost:8089`.

The API must be running separately:

```bash
uvicorn api.main:app --reload
```

## 22. Continuous Training and Model Retraining

A retraining workflow was implemented in `experiments/retrain_model.py`.

The original model was trained using 3,575 training records. The retraining experiment extended the training dataset by combining the original training and development datasets.

This produced an expanded dataset containing:

| Dataset | Records |
|---|---:|
| Original training dataset | 3,575 |
| Development records added | 767 |
| Expanded training dataset | 4,342 |

The retrained model was saved as `models/logistic_regression_v2.joblib`.

The original model and retrained model were then evaluated using `experiments/compare_model_versions.py`.

Both models were evaluated on the same unchanged test dataset of 767 records, using the same classification threshold of 0.15.

## 23. Comparison of Model Versions

The following table summarises the comparison between the original and retrained models.

| Metric | Version 1 | Version 2 |
|---|---:|---:|
| ROC-AUC | 0.8589 | 0.8582 |
| Average Precision | 0.1819 | 0.1780 |
| Precision | 0.2162 | 0.1918 |
| Recall | 0.4324 | 0.3784 |
| F1-score | 0.2883 | 0.2545 |
| True positives | 16 | 14 |
| False positives | 58 | 59 |
| True negatives | 672 | 671 |
| False negatives | 21 | 23 |

Version 2 did not improve performance across the reported evaluation metrics. It achieved lower ROC-AUC, Average Precision, precision, recall and F1-score than version 1.

Consequently, version 2 was not promoted. Version 1 remains the active model in the registry.

This demonstrates that retraining does not automatically guarantee improved performance and that model promotion should depend on evaluation results rather than simply the availability of a newer model.

The retraining experiment is a retrospective simulation using the existing development dataset as additional training data. It does not represent newly collected patient data. The original test dataset remained unchanged and was not used for training or model selection.

## 24. Model Lifecycle Management

The project demonstrates a basic model lifecycle:

1. Train and save the original model.
2. Serve the model through the FastAPI inference service.
3. Extend the training data and retrain the model.
4. Save the retrained model as a separate version.
5. Evaluate both versions on the same held-out test dataset.
6. Retain the better-performing model as the active version.

The registry provides a central location for selecting the active model. Keeping previous model artefacts available also supports rollback if a future version is found to perform poorly.

## 25. Milestone 4 Conclusion

Milestone 4 extended the project from offline model development to an operational inference workflow.

FastAPI provided an HTTP interface for predictions, while Locust was used to measure performance under concurrent requests. A model registry was introduced to support version selection, and a retraining experiment demonstrated how additional training records can be incorporated into a new model version.

The retrained model did not outperform the original model, so it was not promoted. This was an important engineering decision because it demonstrated the need for objective evaluation before deployment.

The work remains an educational prototype. Further development would be required to support production deployment, including authentication, monitoring, automated drift detection, deployment infrastructure and retraining using genuinely new data.
