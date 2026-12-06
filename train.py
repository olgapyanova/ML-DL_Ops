"""Часть 4: перенос обучения из ноутбука в Python-скрипт"""

import os
import pickle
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

# Параметры S3 из переменных окружения
S3_ENDPOINT_URL = os.environ["S3_ENDPOINT_URL"]
S3_BUCKET = os.environ["S3_BUCKET"]
S3_KEY = os.environ["S3_FILE"]
AWS_ACCESS_KEY_ID = os.environ["AWS_ACCESS_KEY_ID"]
AWS_SECRET_ACCESS_KEY = os.environ["AWS_SECRET_ACCESS_KEY"]

# alpha=1.0 подобран через GridSearchCV в 02_training.ipynb
RIDGE_ALPHA = 1.0

ARTIFACT_PATH = Path("/app/artifacts/model.pkl")

# 1. Чтение данных из S3
s3 = boto3.client(
    "s3",
    endpoint_url=S3_ENDPOINT_URL,
    aws_access_key_id=AWS_ACCESS_KEY_ID,
    aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
    region_name="ru-central1",
)

response = s3.get_object(Bucket=S3_BUCKET, Key=S3_KEY)
df = pd.read_csv(response["Body"])
print(f"Данные загружены: {df.shape[0]} строк, {df.shape[1]} колонок")

# 2. Фильтрация аномальных цен и удаление технических колонок
price_cap = df["price"].quantile(0.99)
print(f"Порог цены: {price_cap:.1f}, удаляется строк: {(df['price'] > price_cap).sum()}")
df = df[df["price"] <= price_cap].copy()
df = df.drop(columns=["listing_id", "snapshot_date"])
print(f"После фильтрации: {len(df)} строк, {len(df.columns)} колонок")

#3. Разделение на train/ validation/ test
X = df.drop(columns=["price"])
y = df["price"]

price_bins = pd.qcut(y, q=5, labels=False)
X_train, X_rest, y_train, y_rest = train_test_split(
    X, y, test_size=0.4, stratify=price_bins, random_state=42)

price_bins_rest = pd.qcut(y_rest, q=5, labels=False)
X_val, X_test, y_val, y_test = train_test_split(
    X_rest, y_rest, test_size=0.5, stratify=price_bins_rest, random_state=42)

print(f"train / validation / test: {len(X_train)} / {len(X_val)} / {len(X_test)}")
assert set(X_train.index).isdisjoint(X_val.index)
assert set(X_train.index).isdisjoint(X_test.index)
assert set(X_val.index).isdisjoint(X_test.index)
assert len(X_train) + len(X_val) + len(X_test) == len(X)
print("Части не пересекаются, строки не потерялись.")

num_features = X_train.select_dtypes(include="number").columns.tolist()
cat_features = X_train.select_dtypes(exclude="number").columns.tolist()
print(f"Числовые признаки ({len(num_features)}): {num_features}")
print(f"Категориальные признаки ({len(cat_features)}): {cat_features}")

# 4. Единый Pipeline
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
    ("model", Ridge(alpha=RIDGE_ALPHA)),
])

pipeline = TransformedTargetRegressor(
    regressor=base_model,
    func=np.log1p,
    inverse_func=np.expm1,
)

# 5. Обучение
pipeline.fit(X_train, y_train)

pred_val = pipeline.predict(X_val)
print(f"MAE на validation: {mean_absolute_error(y_val, pred_val):.2f}")

X_final = pd.concat([X_train, X_val])
y_final = pd.concat([y_train, y_val])
pipeline.fit(X_final, y_final)
print(f"Финально обучено на {len(X_final)} строках (train + validation)")

# 6. Оценка на независимом test
pred_test = pipeline.predict(X_test)
print(f"MAE на test:  {mean_absolute_error(y_test, pred_test):.2f}")
print(f"RMSE на test: {np.sqrt(mean_squared_error(y_test, pred_test)):.2f}")
print(f"R² на test:   {r2_score(y_test, pred_test):.3f}")

# 7. Сохранение модели в volume
ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
with ARTIFACT_PATH.open("wb") as f:
    pickle.dump(pipeline, f)
size_kb = ARTIFACT_PATH.stat().st_size / 1024
print(f"Модель сохранена: {ARTIFACT_PATH} ({size_kb:.1f} КБ)")
