import os
from pathlib import Path
import pandas as pd
import numpy as np
import pickle
from fastapi import FastAPI
from pydantic import BaseModel

# Папка с моделью: переопределяется переменной окружения MODEL_DIR, путь внутри контейнера - по умолчанию
MODEL_DIR = Path(os.getenv("MODEL_DIR", "/app/artifacts"))
MODEL_PATH = MODEL_DIR / "model.pkl"

# Загрузка модели
with MODEL_PATH.open("rb") as f:
    model = pickle.load(f)

app = FastAPI(title="Airbnb Rent Prediction API")

class ListingFeatures(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float
    bedrooms: int
    beds: int
    minimum_nights: int
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@app.post("/predict")
def predict(features: ListingFeatures):
    # Превращаем JSON в DataFrame с теми же колонками, что и при обучении
    X = pd.DataFrame([features.model_dump()])

    pred = model.predict(X)
    return {"predicted_price": round(float(np.ravel(pred)[0]), 2)}
