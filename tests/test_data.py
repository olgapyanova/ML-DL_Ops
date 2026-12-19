import io
import types
import pandas as pd
import train

def test_prepare_data_filters_outliers(small_df):
    """удаление аномальной стоимости"""
    outlier = {col: small_df[col].iloc[0] for col in small_df.columns}
    outlier["listing_id"] = 999
    outlier["price"] = 1e9
    df = pd.concat([small_df, pd.DataFrame([outlier])], ignore_index=True)

    X, y = train.prepare_data(df)

    assert len(X) < len(df)
    assert y.max() <= df["price"].quantile(0.99)
    assert y.max() < 1e6
    assert len(X) == len(y)

def test_prepare_data_drops_technical_columns(small_df):
    """убралили служебные колонки"""
    X, y = train.prepare_data(small_df)

    assert "listing_id" not in X.columns
    assert "snapshot_date" not in X.columns
    assert "price" not in X.columns
    assert len(X) == len(y)

def test_load_data_reads_csv_from_s3(monkeypatch, small_df):
    """проверяем, что CSV из S3"""
    buf = io.StringIO()
    small_df.to_csv(buf, index=False)

    class FakeBody:
        def read(self):
            return buf.getvalue().encode()

    fake_s3 = types.SimpleNamespace(
        get_object=lambda **kw: {"Body": FakeBody()})
    monkeypatch.setattr(train.boto3, "client", lambda *a, **kw: fake_s3)
    for name, value in [("S3_ENDPOINT_URL", "https://s3.example"),
                        ("AWS_ACCESS_KEY_ID", "test"),
                        ("AWS_SECRET_ACCESS_KEY", "test"),
                        ("S3_BUCKET", "bucket"),
                        ("S3_FILE", "data.csv")]:
        monkeypatch.setenv(name, value)

    df = train.load_data()

    assert len(df) == len(small_df)
    assert list(df.columns) == list(small_df.columns)
