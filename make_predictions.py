"""Локальный инференс: читает CSV с данными и сохраняет предсказания модели"""
import argparse
import os
import pickle
from pathlib import Path

import pandas as pd

# папка с моделью (как в predict.py, но локальный artifacts)
MODEL_DIR = Path(os.getenv("MODEL_DIR", "./artifacts"))
MODEL_PATH = MODEL_DIR / "model.pkl"

# признаки, на которых обучена модель
FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights",
    "neighbourhood_cleansed",
    "property_type",
    "room_type"]

def main():
    parser = argparse.ArgumentParser(description="Предсказание цен аренды")
    parser.add_argument("--input", default="train.csv", help="Входной CSV с признаками")
    parser.add_argument("--output", default="predictions.csv", help="Куда сохранить предсказания")
    args = parser.parse_args()

    with MODEL_PATH.open("rb") as f:
        model = pickle.load(f)
    print(f"Модель загружена: {MODEL_PATH}")

    df = pd.read_csv(args.input)
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"В файле нет колонок: {', '.join(missing)}")

    X = df[FEATURES]
    df["predicted_price"] = pd.Series(
        model.predict(X), index=df.index).round(2)

    # идентификатор + предсказание
    out_cols = ["listing_id", "predicted_price"]
    if "price" in df.columns:
        out_cols.append("price")
    df[out_cols].to_csv(args.output, index=False)
    print(f"Готово: {len(df)} предсказаний сохранено в {args.output}")
    print(df[out_cols].head())

if __name__ == "__main__":
    main()