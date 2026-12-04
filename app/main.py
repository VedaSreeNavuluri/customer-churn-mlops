from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = "models/best_churn_model.joblib"
model = joblib.load(MODEL_PATH)
FEATURE_COLUMNS = list(model.feature_names_in_)

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict customer churn using the trained classification pipeline.",
    version="1.0.0",
)
@app.get("/")
def home():
    return {
        "application": "Customer Churn Prediction",
        "version": "1.1.0",
        "message": "Welcome to Customer Churn ML API",
        "status": "running"
    }

class CustomerInput(BaseModel):
    tenure_months: Optional[float] = Field(default=None, ge=0, le=72)
    monthly_charges_inr: Optional[float] = Field(default=None, ge=0)
    total_charges_inr: Optional[float] = Field(default=None, ge=0)
    contract_type: Optional[str] = None
    internet_service: Optional[str] = None
    phone_service: Optional[str] = None
    tech_support: Optional[str] = None
    streaming_service: Optional[str] = None
    payment_method: Optional[str] = None
    support_calls_last_90_days: Optional[float] = Field(default=None, ge=0)
    late_payments_last_6_months: Optional[float] = Field(default=None, ge=0)

def build_features(payload: dict) -> pd.DataFrame:
    frame = pd.DataFrame([payload])

    for col in frame.select_dtypes(include="object").columns:
        frame[col] = frame[col].apply(
            lambda value: value.strip() if isinstance(value, str) else value
        )

    frame["tenure_category"] = pd.cut(
        frame["tenure_months"],
        bins=[-np.inf, 12, 24, 48, np.inf],
        labels=[
            "New Customer",
            "Short-term Customer",
            "Medium-term Customer",
            "Long-term Customer",
        ],
    )

    frame["avg_monthly_spending"] = (
        frame["total_charges_inr"] /
        frame["tenure_months"].replace(0, np.nan)
    ).replace([np.inf, -np.inf], np.nan)

    frame["phone_service_indicator"] = (
        frame["phone_service"].str.lower().map({"yes": 1, "no": 0})
    )
    frame["internet_service_indicator"] = (
        frame["internet_service"].str.lower().map(
            {"dsl": 1, "fiber": 1, "no": 0}
        )
    )
    frame["tech_support_indicator"] = (
        frame["tech_support"].str.lower().map({"yes": 1, "no": 0})
    )
    frame["streaming_service_indicator"] = (
        frame["streaming_service"].str.lower().map({"yes": 1, "no": 0})
    )

    service_cols = [
        "phone_service_indicator",
        "internet_service_indicator",
        "tech_support_indicator",
        "streaming_service_indicator",
    ]
    frame["total_services_used"] = frame[service_cols].sum(axis=1)
    return frame.reindex(columns=FEATURE_COLUMNS)

@app.get("/")
def root():
    return {
        "message": "Customer Churn Prediction API",
        "docs": "/docs",
        "health": "/health",
        "predict": "POST /predict",
    }

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": model is not None}

@app.post("/predict")
def predict(customer: CustomerInput):
    try:
        features = build_features(customer.model_dump())
        prediction = int(model.predict(features)[0])
        churn_probability = None
        if hasattr(model, "predict_proba"):
            churn_probability = float(model.predict_proba(features)[0][1])
        return {
            "prediction": "Churn" if prediction == 1 else "Not Churn",
            "churn_probability": churn_probability,
            "message": "Prediction generated successfully",
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
