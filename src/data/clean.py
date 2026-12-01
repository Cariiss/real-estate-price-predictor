"""Очистка объявлений о продаже квартир в Москве.

Все пороги — фиксированные константы «из здравого смысла», а не квантили по всей выборке.
Так очистка не «подглядывает» в будущее (test): одно и то же правило применяется к любой строке
независимо от того, в какой части сплита она окажется.

Запуск: `python -m src.data.clean` (читает пути из configs/config.yaml).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

# Прямоугольник вокруг «старой» Москвы (внутри МКАД + ближайшие районы).
# Новую Москву и область отсекаем: там другой рынок и мало объявлений.
MOSCOW_BBOX = {"lat_min": 55.49, "lat_max": 55.96, "lon_min": 37.29, "lon_max": 37.97}

AREA_MIN, AREA_MAX = 10.0, 500.0  # общая площадь, м²
PRICE_MIN, PRICE_MAX = 1_000_000, 1_000_000_000  # руб.
PPM2_MIN, PPM2_MAX = 70_000, 1_500_000  # цена за м², руб. (только для фильтра, НЕ признак)
LEVELS_MAX = 100  # этажность дома
ROOMS_MIN, ROOMS_MAX = -1, 9  # -1 = студия; -2 и прочие коды считаем ошибкой

DUPLICATE_KEYS = ["geo_lat", "geo_lon", "area", "price", "level"]


def filter_bbox(df: pd.DataFrame, bbox: dict[str, float] = MOSCOW_BBOX) -> pd.DataFrame:
    """Оставить объявления, координаты которых попадают в bbox Москвы."""
    mask = df["geo_lat"].between(bbox["lat_min"], bbox["lat_max"]) & df["geo_lon"].between(
        bbox["lon_min"], bbox["lon_max"]
    )
    return df[mask]


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Удалить повторные публикации одной и той же квартиры.

    Дубликат = те же координаты, площадь, этаж и цена. Оставляем самую раннюю публикацию:
    повторное объявление «из будущего» не должно попасть в train вместо оригинала.
    """
    return df.sort_values("date", kind="stable").drop_duplicates(
        subset=DUPLICATE_KEYS, keep="first"
    )


def filter_invalid(df: pd.DataFrame) -> pd.DataFrame:
    """Убрать физически невозможные или явно ошибочные значения."""
    mask = (
        df["area"].between(AREA_MIN, AREA_MAX)
        & df["price"].between(PRICE_MIN, PRICE_MAX)
        & df["rooms"].between(ROOMS_MIN, ROOMS_MAX)
        & (df["level"] >= 1)
        & (df["levels"] >= 1)
        & (df["levels"] <= LEVELS_MAX)
        & (df["level"] <= df["levels"])  # этаж не выше этажности дома
        # кухня не может быть больше всей квартиры (NaN оставляем — это просто пропуск)
        & ~(df["kitchen_area"] >= df["area"])
    )
    return df[mask]


def filter_price_per_m2(df: pd.DataFrame) -> pd.DataFrame:
    """Убрать выбросы по цене за м² (ошибки ввода: цена в тысячах, аренда вместо продажи и т.п.)."""
    ppm2 = df["price"] / df["area"]
    return df[ppm2.between(PPM2_MIN, PPM2_MAX)]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Полный пайплайн очистки. Возвращает новый DataFrame с колонкой `date` типа datetime."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    steps = [filter_bbox, filter_invalid, filter_price_per_m2, drop_duplicates]
    for step in steps:
        before = len(out)
        out = step(out)
        print(f"{step.__name__:<22} {before:>8,} -> {len(out):>8,}")
    # time (время публикации) не используем — достаточно даты
    out = out.drop(columns=["time"], errors="ignore")
    return out.sort_values("date", kind="stable").reset_index(drop=True)


def main(config_path: str = "configs/config.yaml") -> None:
    cfg = yaml.safe_load(Path(config_path).read_text())
    raw = pd.read_parquet(cfg["paths"]["raw_listings"])
    cleaned = clean(raw)
    out_path = Path(cfg["paths"]["clean_listings"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_parquet(out_path, index=False)
    print(f"[ok] {len(cleaned):,} строк -> {out_path}")


if __name__ == "__main__":
    main()
