import numpy as np
import pandas as pd
import pytest

from src.features import CENTER_LAT, CENTER_LON, FEATURES, build_features, haversine_km
from tests.conftest import make_raw_listings


def test_haversine_zero_distance():
    assert haversine_km(55.75, 37.62, 55.75, 37.62) == pytest.approx(0.0)


def test_haversine_one_degree_latitude():
    # 1 градус широты ≈ 111.2 км на любой долготе
    assert haversine_km(55.0, 37.0, 56.0, 37.0) == pytest.approx(111.19, abs=0.1)


def test_haversine_known_distance_moscow_spb():
    # Москва (Кремль) — Санкт-Петербург (Дворцовая пл.) ≈ 634 км по прямой
    assert haversine_km(CENTER_LAT, CENTER_LON, 59.9390, 30.3158) == pytest.approx(634, abs=5)


def test_nearest_metro_matches_brute_force(metro_index):
    lat = np.array([55.76, 55.70, 55.66])
    lon = np.array([37.62, 37.80, 37.49])
    got = metro_index.nearest_km(lat, lon)
    st = metro_index.stations
    brute = np.array(
        [haversine_km(la, lo, st["lat"], st["lon"]).min() for la, lo in zip(lat, lon, strict=True)]
    )
    np.testing.assert_allclose(got, brute, rtol=1e-6)


def test_point_on_station_has_zero_distance(metro_index):
    st = metro_index.stations.iloc[0]
    assert metro_index.nearest_km(np.array([st.lat]), np.array([st.lon]))[0] == pytest.approx(0.0)


def test_build_features_columns_and_no_target_leak(metro_index):
    raw = make_raw_listings(50)
    X = build_features(raw, metro_index)
    assert list(X.columns) == FEATURES
    assert len(X) == 50
    assert "price" not in X.columns
    assert not any("price" in c for c in X.columns)


def test_build_features_floor_flags_and_studio(metro_index):
    raw = make_raw_listings(3)
    raw["rooms"] = [-1, 2, 3]
    raw["level"] = [1, 5, 9]
    raw["levels"] = [9, 9, 9]
    X = build_features(raw, metro_index)
    assert X["is_studio"].tolist() == [1, 0, 0]
    assert X["rooms"].tolist() == [0, 2, 3]
    assert X["is_first_floor"].tolist() == [1, 0, 0]
    assert X["is_last_floor"].tolist() == [0, 0, 1]
    assert X["floor_ratio"].iloc[2] == pytest.approx(1.0)
    assert set(X["object_type"]) <= {"secondary", "new"}
    assert pd.api.types.is_string_dtype(X["month"])
