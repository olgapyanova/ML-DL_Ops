"""Обучение модели: чтение из S3, подготовка данных, Pipeline (заменяем на функции)."""

import io
import os
import pickle
from dotenv import load_dotenv
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

load_dotenv()

# alpha=1.0 подобран через GridSearchCV в 02_training.ipynb
RIDGE_ALPHA = 1.0

ARTIFACT_PATH = Path(os.environ.get("ARTIFACT_PATH", "/app/artifacts/model.pkl"))


def load_data():
    """читаем данные из S3"""
    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        region_name="ru-central1",
    )
    response = s3.get_object(Bucket=os.environ["S3_BUCKET"], Key=os.environ["S3_FILE"])
    df = pd.read_csv(io.BytesIO(response["Body"].read()))
    print(f"Данные загружены: {df.shape[0]} строк, {df.shape[1]} колонок")
    return df


def prepare_data(df):
    """фильтруем аномальные цены и удаляем технические колонки"""
    price_cap = df["price"].quantile(0.99)
    print(f"Порог цены: {price_cap:.1f}, удаляется строк: {(df['price'] > price_cap).sum()}")
    df = df[df["price"] <= price_cap].copy()
    df = df.drop(columns=["listing_id", "snapshot_date"])
    print(f"После фильтрации: {len(df)} строк, {len(df.columns)} колонок")
    X = df.drop(columns=["price"])
    y = df["price"]
    return X, y


def split_data(X, y):
    """разделяем на train / validation / test"""
    price_bins = pd.qcut(y, q=5, labels=False)
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.4, stratify=price_bins, random_state=42,
    )
    price_bins_rest = pd.qcut(y_rest, q=5, labels=False)
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=price_bins_rest, random_state=42,
    )
    print(f"train / validation / test: {len(X_train)} / {len(X_val)} / {len(X_test)}")
    assert set(X_train.index).isdisjoint(X_val.index)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert set(X_val.index).isdisjoint(X_test.index)
    assert len(X_train) + len(X_val) + len(X_test) == len(X)
    print("Части не пересекаются, строки не потерялись.")
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_pipeline(num_features, cat_features, alpha=RIDGE_ALPHA):
    """Единый Pipeline"""
    preprocessor = ColumnTransformer([
        ("numbers", Pipeline([
            ("fill", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), num_features),
        ("category", Pipeline([
            ("fill", SimpleImputer(strategy="constant", fill_value="missing")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat_features),
    ])
    base_model = Pipeline([
        ("prepare", preprocessor),
        ("model", Ridge(alpha=alpha)),
    ])
    return TransformedTargetRegressor(
        regressor=base_model,
        func=np.log1p,
        inverse_func=np.expm1,
    )


def calculate_metrics(y_true, y_pred):
    """метрики"""
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "r2": r2_score(y_true, y_pred),
    }


def save_model(pipeline, path=ARTIFACT_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(pipeline, f)


def load_model(path=ARTIFACT_PATH):
    with Path(path).open("rb") as f:
        return pickle.load(f)


def main():
    df = load_data()
    X, y = prepare_data(df)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    num_features = X_train.select_dtypes(include="number").columns.tolist()
    cat_features = X_train.select_dtypes(exclude="number").columns.tolist()
    print(f"Числовые признаки ({len(num_features)}): {num_features}")
    print(f"Категориальные признаки ({len(cat_features)}): {cat_features}")

    pipeline = build_pipeline(num_features, cat_features)
    pipeline.fit(X_train, y_train)
    pred_val = pipeline.predict(X_val)
    print(f"MAE на validation: {mean_absolute_error(y_val, pred_val):.2f}")

    X_final = pd.concat([X_train, X_val])
    y_final = pd.concat([y_train, y_val])
    pipeline.fit(X_final, y_final)
    print(f"Финально обучено на {len(X_final)} строках (train + validation)")

    pred_test = pipeline.predict(X_test)
    metrics = calculate_metrics(y_test, pred_test)
    print(f"MAE на test:  {metrics['mae']:.2f}")
    print(f"RMSE на test: {metrics['rmse']:.2f}")
    print(f"R² на test:   {metrics['r2']:.3f}")

    save_model(pipeline)
    size_kb = Path(ARTIFACT_PATH).stat().st_size / 1024
    print(f"Модель сохранена: {ARTIFACT_PATH} ({size_kb:.1f} КБ)")
    return pipeline, metrics


if __name__ == "__main__":
    main()