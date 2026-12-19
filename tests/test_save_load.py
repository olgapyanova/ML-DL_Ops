import numpy as np
import train
from conftest import NUM_FEATURES, CAT_FEATURES

def test_save_and_load_model(tmp_path, small_df):
    """тест сохранения/загрузки Pipeline с совпадением предсказаний"""
    X, y = train.prepare_data(small_df)
    pipe = train.build_pipeline(NUM_FEATURES, CAT_FEATURES)
    pipe.fit(X, y)

    path = tmp_path / "model.pkl"
    train.save_model(pipe, path)
    loaded = train.load_model(path)

    pred_before = pipe.predict(X.head(3))
    pred_after = loaded.predict(X.head(3))
    assert np.allclose(pred_before, pred_after)
