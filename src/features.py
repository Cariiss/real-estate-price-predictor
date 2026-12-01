"""Признаки для модели цены квартиры.

Все признаки считаются построчно из характеристик самого объявления и внешних справочников
(координаты центра, станции метро). Ничего не «обучается» на данных объявлений, поэтому
признаки можно посчитать до сплита без утечки. Цену и цену за м² как признаки НЕ используем —
это прямая утечка таргета.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

EARTH_RADIUS_KM = 6371.0
# Центр Москвы — Красная площадь / Кремль
CENTER_LAT, CENTER_LON = 55.7520, 37.6175

# Коды из описания датасета
BUILDING_TYPES = {0: "other", 1: "panel", 2: "monolithic", 3: "brick", 4: "blocky", 5: "wooden"}
OBJECT_TYPES = {1: "secondary", 2: "new", 11: "new"}  # в Москве новостройки закодированы как 11

NUM_FEATURES = [
    "area",
    "kitchen_area",
    "rooms",
    "is_studio",
    "level",
    "levels",
    "floor_ratio",
    "is_first_floor",
    "is_last_floor",
    "geo_lat",
    "geo_lon",
    "dist_center_km",
    "dist_metro_km",
]
CAT_FEATURES = ["building_type", "object_type", "month"]
FEATURES = NUM_FEATURES + CAT_FEATURES


def haversine_km(
    lat1: np.ndarray | float,
    lon1: np.ndarray | float,
    lat2: np.ndarray | float,
    lon2: np.ndarray | float,
) -> np.ndarray:
    """Расстояние по дуге большого круга (км) между точками в градусах. Векторизовано."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


class MetroIndex:
    """Поиск ближайшей станции метро через BallTree с гаверсинус-метрикой.

    BallTree(metric="haversine") ожидает координаты в радианах в порядке (lat, lon)
    и возвращает расстояния в радианах — умножаем на радиус Земли, чтобы получить км.
    Запрос для N точек стоит ~O(N log M) вместо O(N * M) при полном переборе.
    """

    def __init__(self, stations: pd.DataFrame) -> None:
        self.stations = stations.reset_index(drop=True)
        coords = np.radians(self.stations[["lat", "lon"]].to_numpy())
        self.tree = BallTree(coords, metric="haversine")

    def nearest_km(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        """Расстояние (км) от каждой точки до ближайшей станции."""
        query = np.radians(np.column_stack([lat, lon]))
        dist, _ = self.tree.query(query, k=1)
        return dist[:, 0] * EARTH_RADIUS_KM

    @classmethod
    def from_csv(cls, path: str | Path) -> MetroIndex:
        return cls(pd.read_csv(path))


def build_features(df: pd.DataFrame, metro: MetroIndex) -> pd.DataFrame:
    """Собрать таблицу признаков FEATURES из «сырых» колонок объявления.

    Ожидаемые колонки: geo_lat, geo_lon, area, kitchen_area, rooms, level, levels,
    building_type, object_type, date.
    """
    X = pd.DataFrame(index=df.index)
    X["area"] = df["area"].astype(float)
    X["kitchen_area"] = df["kitchen_area"].astype(float)
    # rooms = -1 означает студию: делаем 0 комнат + отдельный флаг
    X["is_studio"] = (df["rooms"] == -1).astype(int)
    X["rooms"] = df["rooms"].clip(lower=0).astype(int)
    X["level"] = df["level"].astype(int)
    X["levels"] = df["levels"].astype(int)
    X["floor_ratio"] = df["level"] / df["levels"]
    X["is_first_floor"] = (df["level"] == 1).astype(int)
    X["is_last_floor"] = ((df["level"] == df["levels"]) & (df["levels"] > 1)).astype(int)
    X["geo_lat"] = df["geo_lat"].astype(float)
    X["geo_lon"] = df["geo_lon"].astype(float)
    X["dist_center_km"] = haversine_km(df["geo_lat"], df["geo_lon"], CENTER_LAT, CENTER_LON)
    X["dist_metro_km"] = metro.nearest_km(df["geo_lat"].to_numpy(), df["geo_lon"].to_numpy())
    # Категориальные — строками: так их одинаково понимают и OneHotEncoder, и CatBoost
    X["building_type"] = df["building_type"].map(BUILDING_TYPES).fillna("other")
    X["object_type"] = df["object_type"].map(OBJECT_TYPES).fillna("secondary")
    X["month"] = pd.to_datetime(df["date"]).dt.month.astype(str)
    return X[FEATURES]
