import importlib
import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
import train
from conftest import NUM_FEATURES, CAT_FEATURES

MODEL_DIR = Path("/app/artifacts")

VALID_PAYLOAD = {
    "latitude": 51.51, "longitude": -0.13,
    "accommodates": 2, "bathrooms": 1.0, "bedrooms": 1,
    "beds": 1, "minimum_nights": 3,
    "neighbourhood_cleansed": "Wandsworth",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"}

@pytest.fixture
def client(small_df):
    """тест POST /predict через FastAPI TestClient"""
    X, y = train.prepare_data(small_df)
    pipe = train.build_pipeline(NUM_FEATURES, CAT_FEATURES)
    pipe.fit(X, y)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    train.save_model(pipe, MODEL_DIR / "model.pkl")
    sys.modules.pop("predict", None)
    predict = importlib.import_module("predict")
    return TestClient(predict.app)

def test_predict_returns_price(client):
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    data = response.json()
    assert "predicted_price" in data
    assert isinstance(data["predicted_price"], float)
    assert data["predicted_price"] > 0

def test_predict_missing_field_rejected(client):
    payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "bedrooms"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422

def test_predict_wrong_type_rejected(client):
    payload = {**VALID_PAYLOAD, "accommodates": "two"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
