from fastapi.testclient import TestClient
from api import app
from unittest.mock import patch

client = TestClient(app)

def test_home():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["message"] == (
        "Customer Purchase Prediction API is running"
    )

def test_valid_prediction():
    customer = {
        "age": 40,
        "salary": 75000,
        "city": "Mumbai"
    }

    response = client.post("/predict", json=customer)

    assert response.status_code == 200

    data = response.json()

    assert data["prediction"] in [0, 1]
    assert 0 <= data["purchase_probability"] <= 1

def test_negative_age():
    customer = {
        "age": -5,
        "salary": 50000,
        "city": "Delhi"
    }

    response = client.post("/predict", json=customer)

    assert response.status_code == 422


def test_missing_salary():
    customer = {
        "age": 30,
        "city": "Mumbai"
    }

    response = client.post("/predict", json=customer)

    assert response.status_code == 422

def test_health():
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["model_loaded"] is True

def test_invalid_age():
    response = client.post(
        "/predict",
        json={
            "age": 15,
            "salary": 50000,
            "city": "Delhi"
        }
    )

    assert response.status_code == 422

def test_zero_salary():
    response = client.post(
        "/predict",
        json={
            "age": 30,
            "salary": 0,
            "city": "Delhi"
        }
    )

def test_zero_salary():
    response = client.post(
        "/predict",
        json={
            "age": 30,
            "salary": 0,
            "city": "Delhi"
        }
    )

    assert response.status_code == 422

def test_whitespace_city():
    response = client.post(
        "/predict",
        json={
            "age": 30,
            "salary": 50000,
            "city": "  "
        }
    )

    assert response.status_code == 422

def test_prediction_failure():
    with patch(
        "api.model.predict",
        side_effect=RuntimeError("Simulated prediction failure")
    ):
        response = client.post(
            "/predict",
            json={
                "age": 30,
                "salary": 50000,
                "city": "Delhi"
            }
        )

    assert response.status_code == 500
    assert response.json() == {
        "detail": "Prediction service encountered an internal error"
    }