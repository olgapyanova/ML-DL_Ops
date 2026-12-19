import numpy as np
import pandas as pd
import pytest

NUM_FEATURES = [
    "latitude", "longitude", "accommodates",
    "bathrooms", "bedrooms", "beds", "minimum_nights",
]
CAT_FEATURES = ["neighbourhood_cleansed", "property_type", "room_type"]

@pytest.fixture
def small_df():
    """формируем небольшой набор данных в формате исходного"""
    rng = np.random.default_rng(42)
    n = 200
    df = pd.DataFrame({
        "listing_id": range(n),
        "snapshot_date": "2026-03-21",
        "latitude": rng.uniform(51.3, 51.7, n),
        "longitude": rng.uniform(-0.5, 0.3, n),
        "accommodates": rng.choice([1, 2, 3, 4, 5, 6], n),
        "bathrooms": rng.choice([1.0, 2.0], n),
        "bedrooms": rng.choice([1.0, 2.0, 3.0], n),
        "beds": rng.choice([1.0, 2.0, 3.0], n),
        "minimum_nights": rng.choice([1.0, 2.0, 3.0], n),
        "neighbourhood_cleansed": rng.choice(
            ["Wandsworth", "Westminster", "Barking and Dagenham", "Croydon"], n),
        "property_type": rng.choice(
            ["Entire rental unit", "Entire serviced apartment",
             "Entire condo", "Entire place", "Private room in home"], n),
        "room_type": rng.choice(
            ["Entire home/apt", "Private room", "Shared room"], n),
        "price": rng.uniform(30, 300, n)})
    return df
