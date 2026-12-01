import pandas as pd

from src.data.clean import clean, drop_duplicates, filter_bbox, filter_invalid, filter_price_per_m2


def row(**kw) -> dict:
    base = {
        "date": "2020-01-01",
        "time": "12:00:00",
        "geo_lat": 55.75,
        "geo_lon": 37.62,
        "region": 3,
        "building_type": 1,
        "object_type": 1,
        "level": 5,
        "levels": 9,
        "rooms": 2,
        "area": 50.0,
        "kitchen_area": 8.0,
        "price": 10_000_000,
    }
    base.update(kw)
    return base


def test_filter_bbox_drops_points_outside_moscow():
    df = pd.DataFrame([row(), row(geo_lat=59.93, geo_lon=30.31)])  # второй — Петербург
    assert len(filter_bbox(df)) == 1


def test_filter_invalid_floors_and_area():
    df = pd.DataFrame(
        [
            row(),
            row(level=10, levels=9),  # этаж выше дома
            row(area=3.0),  # слишком маленькая площадь
            row(kitchen_area=60.0),  # кухня больше квартиры
            row(rooms=-2),  # неизвестный код комнат
            row(kitchen_area=None),  # пропуск кухни — допустим
        ]
    )
    out = filter_invalid(df)
    assert len(out) == 2


def test_filter_price_per_m2_outliers():
    df = pd.DataFrame([row(), row(price=1_000_000, area=50.0), row(price=200_000_000, area=50)])
    # 20k руб/м² и 4 млн руб/м² — выбросы
    assert filter_price_per_m2(df)["price"].tolist() == [10_000_000]


def test_drop_duplicates_keeps_earliest():
    df = pd.DataFrame([row(date="2020-05-01"), row(date="2020-01-01"), row(price=11_000_000)])
    df["date"] = pd.to_datetime(df["date"])
    out = drop_duplicates(df)
    assert len(out) == 2
    assert pd.Timestamp("2020-01-01") in set(out["date"])
    assert pd.Timestamp("2020-05-01") not in set(out["date"])


def test_clean_end_to_end():
    df = pd.DataFrame([row(), row(), row(level=12, levels=9)])
    out = clean(df)
    assert len(out) == 1
    assert "time" not in out.columns
    assert pd.api.types.is_datetime64_any_dtype(out["date"])
