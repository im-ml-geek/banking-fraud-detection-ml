import json
import pytest

from pathlib import Path
from fastapi.testclient import TestClient
from predict import app, features, threshold

client = TestClient(app)


# TC01 - Health check
def test_health():

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


# TC02 - Valid transaction
def test_valid_transaction():

    payload = {
        "step": 400,
        "type": "TRANSFER",
        "amount": 1000000
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    result = response.json()

    assert result["fraud_score"] == pytest.approx(
        0.6499803066253662,
        abs=1e-6
    )

    assert result["flagged_for_review"] is False


# TC03 - Golden dataset prediction consistency
def test_golden_transaction():

    path = Path(__file__).with_name("golden_case.json")

    with open(path) as f:
        case = json.load(f)

    response = client.post(
        "/predict",
        json=case["request"]
    )

    assert response.status_code == 200

    result = response.json()

    assert result["fraud_score"] == pytest.approx(
        case["expected_score"],
        abs=1e-6
    )

    assert result["flagged_for_review"] == case["expected_flag"]


# TC04 - Model configuration and threshold
def test_model_configuration():

    assert features == [
        "type",
        "log_amount",
        "hour_sin",
        "hour_cos"
    ]

    assert threshold == pytest.approx(
        0.9870356917381287,
        abs=1e-8
    )


# TC05 - Invalid inputs
@pytest.mark.parametrize("payload", [
    {"step": 1, "type": "TRANSFER", "amount": -100},
    {"step": 1, "type": "UNKNOWN", "amount": 100},
    {"step": 0, "type": "PAYMENT", "amount": 100},
    {"step": 1, "type": "PAYMENT"}
])
def test_invalid_transaction(payload):

    response = client.post("/predict", json=payload)

    assert response.status_code == 422