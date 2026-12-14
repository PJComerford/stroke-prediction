import json
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = PROJECT_ROOT / "config" / "model_registry.json"

THRESHOLD = 0.15

# Read the model registry
if not REGISTRY_PATH.exists():
    raise FileNotFoundError(f"Model registry not found: {REGISTRY_PATH}")

with open(REGISTRY_PATH, "r") as file:
    registry = json.load(file)

MODEL_VERSION = registry["active_model_version"]

if MODEL_VERSION not in registry["models"]:
    raise ValueError(f"Model version not found in registry: {MODEL_VERSION}")

MODEL_PATH = PROJECT_ROOT / registry["models"][MODEL_VERSION]["path"]

# Load the active model once when the API starts
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="Stroke Prediction API",
    description="Educational machine-learning inference service.",
    version="1.0.0"
)


# Expected patient input
class PatientData(BaseModel):
    gender: str
    age: float = Field(ge=0, le=120)
    hypertension: int = Field(ge=0, le=1)
    heart_disease: int = Field(ge=0, le=1)
    ever_married: str
    work_type: str
    Residence_type: str
    avg_glucose_level: float = Field(gt=0)
    bmi: float | None = Field(default=None, ge=0, le=100)
    smoking_status: str


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_version": MODEL_VERSION
    }


@app.post("/predict")
def predict(patient: PatientData):
    try:
        patient_data = pd.DataFrame([patient.model_dump()])

        probability = float(model.predict_proba(patient_data)[0, 1])

        prediction = int(probability >= THRESHOLD)

        return {
            "model_version": MODEL_VERSION,
            "stroke_probability": round(probability, 4),
            "stroke_risk_percentage": round(probability * 100, 2),
            "threshold": THRESHOLD,
            "prediction": prediction,
            "prediction_label": (
                "Higher predicted risk"
                if prediction == 1
                else "Lower predicted risk"
            ),
            "disclaimer": (
                "Educational model only. This prediction is not a "
                "medical diagnosis or a substitute for professional advice."
            )
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )
