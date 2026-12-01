"""FastAPI-сервис предсказания цены квартиры.

Запуск: `uvicorn src.api.main:app --reload`
Путь к модели можно переопределить переменной окружения MODEL_PATH.
"""

from __future__ import annotations

import datetime as dt
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException

from src.api.schemas import ApartmentIn, HealthOut, PredictionOut
from src.features import BUILDING_TYPES, MetroIndex, build_features

DEFAULT_MODEL_PATH = "models/model.joblib"
# Обратные словари: имя категории -> код из датасета (build_features ждёт коды)
BUILDING_CODES = {name: code for code, name in BUILDING_TYPES.items()}
OBJECT_CODES = {"secondary": 1, "new": 2}

state: dict = {}


def load_bundle(path: str | Path) -> None:
    """Загрузить модель и построить индекс метро. Вызывается один раз при старте."""
    bundle = joblib.load(path)
    state["bundle"] = bundle
    state["metro"] = MetroIndex(bundle["metro_stations"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH))
    if path.exists():
        load_bundle(path)
    else:
        # Сервис поднимается, но /predict вернёт 503 — так проще диагностировать
        print(f"[warn] модель не найдена: {path}. Сначала запустите `python -m src.train`.")
    yield
    state.clear()


app = FastAPI(title="Moscow Real Estate Price Predictor", version="0.1.0", lifespan=lifespan)


@app.get("/health", response_model=HealthOut)
def health() -> HealthOut:
    return HealthOut(status="ok", model_loaded="bundle" in state)


@app.post("/predict", response_model=PredictionOut)
def predict(apartment: ApartmentIn) -> PredictionOut:
    if "bundle" not in state:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    bundle = state["bundle"]

    raw = pd.DataFrame(
        [
            {
                "geo_lat": apartment.lat,
                "geo_lon": apartment.lon,
                "area": apartment.area,
                "kitchen_area": np.nan
                if apartment.kitchen_area is None
                else apartment.kitchen_area,
                "rooms": apartment.rooms,
                "level": apartment.level,
                "levels": apartment.levels,
                "building_type": BUILDING_CODES[apartment.building_type],
                "object_type": OBJECT_CODES[apartment.object_type],
                "date": pd.Timestamp(apartment.listing_date or dt.date.today()),
            }
        ]
    )
    X = build_features(raw, state["metro"])[bundle["features"]]
    log_price = float(bundle["model"].predict(X)[0]) + bundle.get("level_shift", 0.0)
    price = float(np.exp(log_price))
    return PredictionOut(
        price_rub=round(price, -3),
        price_per_m2_rub=round(price / apartment.area, 0),
        dist_metro_km=round(float(X["dist_metro_km"].iloc[0]), 3),
        dist_center_km=round(float(X["dist_center_km"].iloc[0]), 3),
    )
