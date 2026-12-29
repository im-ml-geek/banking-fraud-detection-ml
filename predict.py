import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal


# 1. Load trained model
BASE_DIR = Path(__file__).resolve().parent

artifact = joblib.load(
    BASE_DIR / "models/fraud_detection_retrained.joblib"
)

model = artifact["model"]
threshold = artifact["threshold"]
features = artifact["features"]


# 2. Create FastAPI application
app = FastAPI(
    title="Banking Fraud Detection API",
    version="1.0.0"
)


# 3. Define request schema
class Transaction(BaseModel):

    step: int = Field(ge=1)

    type: Literal[
        "PAYMENT",
        "TRANSFER",
        "CASH_OUT",
        "DEBIT",
        "CASH_IN"
    ]

    amount: float = Field(
        ge=0,
        allow_inf_nan=False
    )


# 4. Health check endpoint
@app.get("/health")
def health():

    return {"status": "healthy"}


# 5. Prediction endpoint
@app.post("/predict")
def predict(transaction: Transaction):

    hour = (transaction.step - 1) % 24

    data = pd.DataFrame([{
        "type": transaction.type,
        "log_amount": np.log1p(transaction.amount),
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24)
    }])

    fraud_score = float(
        model.predict_proba(data[features])[0, 1]
    )

    return {
        "fraud_score": fraud_score,
        "threshold": threshold,
        "flagged_for_review": fraud_score >= threshold
    }