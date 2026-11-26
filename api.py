from pathlib import Path

import joblib
import logging
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)

# Create FastAPI application
app = FastAPI(title="Customer Purchase Prediction API")

# Load our trained pipeline
MODEL_PATH = Path(__file__).resolve().parent / "customer_purchase_model.joblib"
model = joblib.load(MODEL_PATH)

# Define the expected request data
class Customer(BaseModel):
    age: int = Field(ge=18, le=100)
    salary: float = Field(gt=0,le=10000000)
    city: str = Field(min_length=1)

    @field_validator("city")
    @classmethod
    def validate_city(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("City cannot be empty")

        return value

@app.get("/")
def home():
    return {"message": "Customer Purchase Prediction API is running"}

@app.post("/predict")
def predict(customer: Customer):
    try:
        # Convert request into a DataFrame
        data = pd.DataFrame([customer.model_dump()])

        # Run our trained pipeline
        prediction = model.predict(data)[0]
        probability = model.predict_proba(data)[0][1]

        return {
            "prediction": int(prediction),
            "purchase_probability": round(float(probability), 3)
        }
    except Exception:
        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Prediction service encountered an internal error"
        )

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }