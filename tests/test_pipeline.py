import numpy as np
from sklearn.linear_model import Ridge
import train
from conftest import NUM_FEATURES, CAT_FEATURES

def test_split_data_disjoint_and_complete(small_df):
    """корректность разбиения выборки"""
    X, y = train.prepare_data(small_df)
    X_train, X_val, X_test, y_train, y_val, y_test = train.split_data(X, y)

    # части не пересекаются и вместе дают все строки
    assert set(X_train.index).isdisjoint(X_val.index)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert set(X_val.index).isdisjoint(X_test.index)
    assert len(X_train) + len(X_val) + len(X_test) == len(X)

def test_build_pipeline_predicts(small_df):
    """проверяем, что пайплайн предсказывает корректно"""
    X, y = train.prepare_data(small_df)
    pipe = train.build_pipeline(NUM_FEATURES, CAT_FEATURES)
    pipe.fit(X, y)

    pred = pipe.predict(X.head(5))
    assert len(pred) == 5
    assert np.isfinite(pred).all()
    assert (pred > 0).all()

def test_build_pipeline_uses_ridge(small_df):
    """проверка внутри пайплайна"""
    pipe = train.build_pipeline(NUM_FEATURES, CAT_FEATURES, alpha=5.0)
    ridge = pipe.regressor.named_steps["model"]

    assert isinstance(ridge, Ridge)
    assert ridge.alpha == 5.0


def test_calculate_metrics():
    """корректность расчета метрик"""
    y_true = np.array([100.0, 200.0, 300.0])
    y_pred = np.array([110.0, 190.0, 310.0])

    metrics = train.calculate_metrics(y_true, y_pred)

    assert set(metrics) == {"mae", "rmse", "r2"}
    assert abs(metrics["mae"] - 10.0) < 1e-9
