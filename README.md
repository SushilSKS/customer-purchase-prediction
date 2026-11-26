# Customer Purchase Prediction

An end-to-end machine learning project using
scikit-learn and FastAPI.

## Features

- Synthetic customer dataset
- Missing value imputation
- Feature scaling and one-hot encoding
- Logistic Regression classification
- REST API for predictions
- Pydantic input validation
- Automated API tests

## Model Performance

- Accuracy: 73%
- Precision (buyers): 76%
- Recall (buyers): 82%
- F1-score (buyers): 0.79

## Dataset

500 synthetically generated customer records.

This model is for educational demonstration
and is not validated for real purchasing decisions.

## Run API

python3 -m uvicorn api:app --reload

## Run Tests

python3 -m pytest test_api.py -v

## Getting Started

### 1. Install dependencies

```bash
python3 -m pip install -r requirements.txt
```

### 2. Train the model

```bash
python3 train.py
```

This generates `customer_purchase_model.joblib`.

### 3. Start the API

```bash
python3 -m uvicorn api:app --reload
```

API documentation: http://127.0.0.1:8000/docs

### 4. Run automated tests

```bash
python3 -m pytest test_api.py -v
```