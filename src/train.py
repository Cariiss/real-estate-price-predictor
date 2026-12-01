"""Обучение моделей цены квартиры с временной валидацией.

Схема:
  * таргет — log(price): цена сильно скошена вправо, в лог-шкале ошибка становится
    «относительной» и модель не подстраивается только под дорогие квартиры;
  * сплит по дате публикации: train — прошлое, val — следующий квартал (ранняя остановка),
    test — самое «будущее» (финальная оценка). Так мы честно имитируем прод:
    модель обучена на прошлом и применяется к новым объявлениям;
  * метрики MAE и MAPE считаем в рублях (после exp), чтобы их было легко интерпретировать.

Модели: константный бейзлайн (медиана train) -> Ridge в sklearn Pipeline -> CatBoost
(+ вариант CatBoost с калибровкой уровня цен по val, см. шаг 3b).
Дополнительно один раз считаем CatBoost на случайном сплите, чтобы показать,
насколько он завышает качество по сравнению с временным.

Запуск: `python -m src.train` (конфиг: configs/config.yaml)
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import CAT_FEATURES, FEATURES, NUM_FEATURES, MetroIndex, build_features


def load_config(path: str | Path = "configs/config.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text())


def regression_metrics(y_true_rub: np.ndarray, y_pred_rub: np.ndarray) -> dict[str, float]:
    """MAE (руб.) и MAPE (%) в исходной шкале цены."""
    return {
        "MAE": float(mean_absolute_error(y_true_rub, y_pred_rub)),
        "MAPE": float(mean_absolute_percentage_error(y_true_rub, y_pred_rub) * 100),
    }


def time_split(
    df: pd.DataFrame, val_start: str, test_start: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Разбить по дате: train < val_start <= val < test_start <= test."""
    val_start_ts, test_start_ts = pd.Timestamp(val_start), pd.Timestamp(test_start)
    train = df[df["date"] < val_start_ts]
    val = df[(df["date"] >= val_start_ts) & (df["date"] < test_start_ts)]
    test = df[df["date"] >= test_start_ts]
    return train, val, test


def make_ridge(alpha: float) -> Pipeline:
    """Ridge с препроцессингом внутри Pipeline.

    Imputer, StandardScaler и OneHotEncoder обучаются (fit) только на train при вызове
    pipeline.fit — статистики val/test в нормировку не попадают.
    """
    preprocess = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
                ),
                NUM_FEATURES,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ]
    )
    return Pipeline([("preprocess", preprocess), ("model", Ridge(alpha=alpha))])


def make_catboost(params: dict, seed: int) -> CatBoostRegressor:
    params = dict(params)
    early_stopping_rounds = params.pop("early_stopping_rounds")
    return CatBoostRegressor(
        **params,
        random_seed=seed,
        cat_features=CAT_FEATURES,
        early_stopping_rounds=early_stopping_rounds,
        allow_writing_files=False,  # не мусорим catboost_info/
    )


def fit_catboost(
    params: dict,
    seed: int,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> CatBoostRegressor:
    """CatBoost с ранней остановкой по val; use_best_model=True оставляет лучшую итерацию."""
    model = make_catboost(params, seed)
    model.fit(X_train, y_train, eval_set=(X_val, y_val), use_best_model=True)
    return model


def main(config_path: str = "configs/config.yaml") -> dict:
    cfg = load_config(config_path)
    seed = cfg["seed"]
    np.random.seed(seed)
    paths = cfg["paths"]

    df = pd.read_parquet(paths["clean_listings"])
    metro_stations = pd.read_csv(paths["metro"])
    metro = MetroIndex(metro_stations)

    X_all = build_features(df, metro)
    y_all = np.log(df["price"].to_numpy())  # таргет в лог-шкале

    train, val, test = time_split(df, cfg["split"]["val_start"], cfg["split"]["test_start"])
    X_tr, X_val, X_te = X_all.loc[train.index], X_all.loc[val.index], X_all.loc[test.index]
    y_tr, y_val, y_te = y_all[train.index], y_all[val.index], y_all[test.index]
    price_val, price_te = np.exp(y_val), np.exp(y_te)
    print(f"train={len(X_tr):,} val={len(X_val):,} test={len(X_te):,}")

    results: dict[str, dict] = {}

    # 1. Константный бейзлайн: медиана цены в train
    median_price = float(np.median(np.exp(y_tr)))
    results["baseline_median"] = {
        "val": regression_metrics(price_val, np.full_like(price_val, median_price)),
        "test": regression_metrics(price_te, np.full_like(price_te, median_price)),
    }

    # 2. Ridge (OHE + StandardScaler внутри Pipeline)
    ridge = make_ridge(cfg["ridge"]["alpha"]).fit(X_tr, y_tr)
    results["ridge"] = {
        "val": regression_metrics(price_val, np.exp(ridge.predict(X_val))),
        "test": regression_metrics(price_te, np.exp(ridge.predict(X_te))),
    }

    # 3. CatBoost с ранней остановкой по val
    cb = fit_catboost(cfg["catboost"], seed, X_tr, y_tr, X_val, y_val)
    results["catboost"] = {
        "val": regression_metrics(price_val, np.exp(cb.predict(X_val))),
        "test": regression_metrics(price_te, np.exp(cb.predict(X_te))),
        "best_iteration": int(cb.get_best_iteration()),
    }

    # 3b. Калибровка уровня цен по val. Рынок дорожает, а деревья не умеют экстраполировать
    # тренд во времени: на val/test модель систематически занижает цену. Самый простой фикс —
    # сдвинуть прогноз на медиану остатков в лог-шкале на val (это «прошлое» для test,
    # так что утечки нет). Это одно число, оно сохраняется вместе с моделью и применяется в API.
    level_shift = float(np.median(y_val - cb.predict(X_val)))
    results["catboost_level_shift"] = {
        "test": regression_metrics(price_te, np.exp(cb.predict(X_te) + level_shift)),
        "level_shift_log": level_shift,
    }

    # 4. Для сравнения: CatBoost на СЛУЧАЙНОМ сплите тех же пропорций.
    # Объявления из одного дома/периода попадают и в train, и в test, а рост цен во времени
    # «виден» модели — поэтому метрика получается оптимистичной.
    n = len(X_all)
    idx_trval, idx_te_r = train_test_split(np.arange(n), test_size=len(X_te) / n, random_state=seed)
    idx_tr_r, idx_val_r = train_test_split(
        idx_trval, test_size=len(X_val) / len(idx_trval), random_state=seed
    )
    cb_random = fit_catboost(
        cfg["catboost"],
        seed,
        X_all.iloc[idx_tr_r],
        y_all[idx_tr_r],
        X_all.iloc[idx_val_r],
        y_all[idx_val_r],
    )
    results["catboost_random_split"] = {
        "test": regression_metrics(
            np.exp(y_all[idx_te_r]), np.exp(cb_random.predict(X_all.iloc[idx_te_r]))
        ),
        "best_iteration": int(cb_random.get_best_iteration()),
    }

    # Сохраняем модель (временной сплит) + всё, что нужно для инференса в API
    model_dir = Path(paths["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": cb,
        "features": FEATURES,
        "cat_features": CAT_FEATURES,
        "metro_stations": metro_stations,
        "target": "log(price)",
        "level_shift": level_shift,  # добавляется к прогнозу в лог-шкале
    }
    joblib.dump(bundle, model_dir / "model.joblib")
    (model_dir / "features.json").write_text(json.dumps(FEATURES, indent=2))

    report = {
        "data": {
            "rows_total": int(n),
            "date_min": str(df["date"].min().date()),
            "date_max": str(df["date"].max().date()),
            "train_rows": len(X_tr),
            "val_rows": len(X_val),
            "test_rows": len(X_te),
            "split": cfg["split"],
        },
        "seed": seed,
        "results": results,
    }
    reports_dir = Path(paths["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print("\nTEST (time split):")
    for name in ["baseline_median", "ridge", "catboost", "catboost_level_shift"]:
        m = results[name]["test"]
        print(f"  {name:<22} MAE={m['MAE']:>12,.0f}  MAPE={m['MAPE']:6.2f}%")
    m = results["catboost_random_split"]["test"]
    print(f"  catboost (random split) MAE={m['MAE']:>12,.0f}  MAPE={m['MAPE']:6.2f}%")
    return report


if __name__ == "__main__":
    main()
