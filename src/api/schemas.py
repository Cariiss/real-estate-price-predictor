"""Pydantic-схемы запроса и ответа сервиса."""

from __future__ import annotations

import datetime as dt
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from src.data.clean import MOSCOW_BBOX


class ApartmentIn(BaseModel):
    """Характеристики квартиры. Диапазоны совпадают с правилами очистки обучающих данных:
    за их пределами модель не обучалась, поэтому такие запросы отклоняем (422)."""

    lat: float = Field(ge=MOSCOW_BBOX["lat_min"], le=MOSCOW_BBOX["lat_max"], examples=[55.75])
    lon: float = Field(ge=MOSCOW_BBOX["lon_min"], le=MOSCOW_BBOX["lon_max"], examples=[37.62])
    area: float = Field(ge=10, le=500, description="Общая площадь, м²", examples=[54.0])
    kitchen_area: float | None = Field(default=None, gt=0, le=100, examples=[9.0])
    rooms: int = Field(ge=-1, le=9, description="-1 = студия", examples=[2])
    level: int = Field(ge=1, le=100, description="Этаж", examples=[5])
    levels: int = Field(ge=1, le=100, description="Этажность дома", examples=[12])
    building_type: Literal["other", "panel", "monolithic", "brick", "blocky", "wooden"] = "other"
    object_type: Literal["secondary", "new"] = "secondary"
    listing_date: dt.date | None = Field(
        default=None, description="Дата объявления (для признака месяца); по умолчанию — сегодня"
    )

    @model_validator(mode="after")
    def check_consistency(self) -> ApartmentIn:
        if self.level > self.levels:
            raise ValueError("level не может быть больше levels")
        if self.kitchen_area is not None and self.kitchen_area >= self.area:
            raise ValueError("kitchen_area должна быть меньше area")
        return self


class PredictionOut(BaseModel):
    price_rub: float
    price_per_m2_rub: float
    dist_metro_km: float
    dist_center_km: float


class HealthOut(BaseModel):
    status: str
    model_loaded: bool
