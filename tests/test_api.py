import pytest
from fastapi.testclient import TestClient

from src.api import main

VALID = {
    "lat": 55.75,
    "lon": 37.62,
    "area": 54.0,
    "kitchen_area": 9.0,
    "rooms": 2,
    "level": 5,
    "levels": 12,
    "building_type": "panel",
    "object_type": "secondary",
    "listing_date": "2021-03-01",
}


@pytest.fixture
def client(tiny_model_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", tiny_model_path)
    with TestClient(main.app) as c:  # with — чтобы отработал lifespan (загрузка модели)
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_predict_ok(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert body["price_rub"] > 0
    assert body["price_per_m2_rub"] == pytest.approx(body["price_rub"] / 54.0, rel=1e-3)
    assert 0 <= body["dist_metro_km"] < 10
    assert body["dist_center_km"] < 1  # точка рядом с Кремлём


def test_predict_without_optional_fields(client):
    payload = {k: v for k, v in VALID.items() if k not in {"kitchen_area", "listing_date"}}
    assert client.post("/predict", json=payload).status_code == 200


@pytest.mark.parametrize(
    "patch",
    [
        {"lat": 59.93, "lon": 30.31},  # Петербург — вне bbox Москвы
        {"area": 5},  # слишком маленькая площадь
        {"level": 20, "levels": 10},  # этаж выше дома
        {"kitchen_area": 60.0},  # кухня больше квартиры
        {"building_type": "castle"},  # неизвестная категория
    ],
)
def test_predict_validation_errors(client, patch):
    r = client.post("/predict", json={**VALID, **patch})
    assert r.status_code == 422


def test_predict_returns_503_without_model(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    with TestClient(main.app) as c:
        assert c.get("/health").json()["model_loaded"] is False
        assert c.post("/predict", json=VALID).status_code == 503
