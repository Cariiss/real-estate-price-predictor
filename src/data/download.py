"""Скачивание открытых данных.

1. Объявления: датасет «Russia Real Estate 2018–2021» (автор daniilak, оригинал на Kaggle).
   Берём зеркало на HuggingFace — оно открыто без авторизации. HF автоматически
   конвертирует CSV в parquet (ветка refs/convert/parquet), качаем эти файлы:
   так быстрее и меньше по объёму, чем CSV на 400 МБ.
   Во всём датасете ~5.5 млн объявлений по России; оставляем только Москву (region == 3).
2. Станции метро Москвы: публичный API hh.ru (`/metro/1`), без ключа.

Запуск: `python -m src.data.download`
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

HF_PARQUET_URLS = [
    "https://huggingface.co/api/datasets/daniilakk/Russia_Real_Estate_2018_2021/"
    f"parquet/default/train/{i}.parquet"
    for i in (0, 1)
]
METRO_URL = "https://api.hh.ru/metro/1"  # 1 = Москва

# В датасете Москва имеет код региона 3 (Московская область — 81).
# Проверено по координатам: почти все точки в bbox Москвы имеют region 3 или 81.
MOSCOW_REGION_ID = 3

RAW_DIR = Path("data/raw")
SOURCE_DIR = RAW_DIR / "source"
LISTINGS_PATH = RAW_DIR / "moscow_listings.parquet"
METRO_PATH = RAW_DIR / "metro_stations.csv"


def _download(url: str, dest: Path) -> None:
    """Скачать файл потоково (не держим весь файл в памяти). Пропускаем, если уже скачан."""
    if dest.exists():
        print(f"[skip] {dest} уже есть")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {url} -> {dest}")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
        tmp.rename(dest)


def download_listings() -> pd.DataFrame:
    """Скачать весь датасет, отфильтровать Москву и сохранить в parquet."""
    parts = []
    for i, url in enumerate(HF_PARQUET_URLS):
        path = SOURCE_DIR / f"{i}.parquet"
        _download(url, path)
        df = pd.read_parquet(path)
        parts.append(df[df["region"] == MOSCOW_REGION_ID])
    moscow = pd.concat(parts, ignore_index=True)
    moscow.to_parquet(LISTINGS_PATH, index=False)
    print(f"[ok] Москва: {len(moscow):,} строк -> {LISTINGS_PATH}")
    return moscow


def parse_metro(payload: dict) -> pd.DataFrame:
    """Превратить ответ hh.ru (линии -> станции) в плоскую таблицу станций."""
    rows = []
    for line in payload["lines"]:
        for st in line["stations"]:
            rows.append(
                {
                    "station": st["name"],
                    "line": line["name"],
                    "lat": float(st["lat"]),
                    "lon": float(st["lng"]),
                }
            )
    df = pd.DataFrame(rows)
    # Пересадочные станции встречаются на нескольких линиях — для расстояния
    # дубликаты не мешают, но уберём полные повторы координат.
    return df.drop_duplicates(subset=["lat", "lon"]).reset_index(drop=True)


def download_metro() -> pd.DataFrame:
    """Скачать станции метро и закэшировать в CSV (небольшой файл)."""
    if METRO_PATH.exists():
        print(f"[skip] {METRO_PATH} уже есть")
        return pd.read_csv(METRO_PATH)
    r = requests.get(METRO_URL, timeout=30, headers={"User-Agent": "real-estate-pet-project"})
    r.raise_for_status()
    df = parse_metro(r.json())
    METRO_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(METRO_PATH, index=False)
    print(f"[ok] метро: {len(df)} станций -> {METRO_PATH}")
    return df


def main() -> None:
    download_listings()
    download_metro()


if __name__ == "__main__":
    main()
