"""Общие фикстуры: маленький игрушечный датасет и крошечная модель для тестов API.

Синтетические данные здесь — только чтобы проверить, что код работает (CI без скачивания
датасета). Никакие метрики на них не считаются.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostRegressor

from src.features import CAT_FEATURES, FEATURES, MetroIndex, build_features

# Несколько реальных станций (координаты из hh.ru)
METRO = pd.DataFrame(
    {
        "station": ["Охотный Ряд", "Новокосино", "Юго-Западная"],
        "line": ["Сокольническая", "Калининская", "Сокольническая"],
        "lat": [55.757667, 55.745113, 55.663146],
        "lon": [37.615603, 37.864052, 37.482852],
    }
)


@pytest.fixture
def metro_index() -> MetroIndex:
    return MetroIndex(METRO)


def make_raw_listings(n: int = 200, seed: int = 0) -> pd.DataFrame:
    """Случайные объявления в «сыром» формате датасета."""
    rng = np.random.default_rng(seed)
    levels = rng.integers(5, 25, n)
    area = rng.uniform(25, 120, n)
    return pd.DataFrame(
        {
            "geo_lat": rng.uniform(55.6, 55.9, n),
            "geo_lon": rng.uniform(37.4, 37.8, n),
            "area": area,
            "kitchen_area": area * 0.15,
            "rooms": rng.integers(-1, 4, n),
            "level": np.minimum(rng.integers(1, 25, n), levels),
            "levels": levels,
            "building_type": rng.integers(0, 6, n),
            "object_type": rng.choice([1, 11], n),
            "date": pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 365, n), "D"),
            "price": area * rng.uniform(150_000, 300_000, n),
        }
    )


@pytest.fixture(scope="session")
def tiny_model_path(tmp_path_factory) -> str:
    """Обучить крошечный CatBoost (20 деревьев) и сохранить в формате train.py."""
    raw = make_raw_listings()
    X = build_features(raw, MetroIndex(METRO))
    model = CatBoostRegressor(
        iterations=20, depth=3, cat_features=CAT_FEATURES, verbose=0, allow_writing_files=False
    )
    model.fit(X, np.log(raw["price"]))
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    joblib.dump(
        {
            "model": model,
            "features": FEATURES,
            "cat_features": CAT_FEATURES,
            "metro_stations": METRO,
            "target": "log(price)",
            "level_shift": 0.0,
        },
        path,
    )
    return str(path)
