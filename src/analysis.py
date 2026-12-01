"""Анализ ошибок модели на временном test + SHAP.

Результаты:
  reports/segments.md                  — MAE/MAPE/смещение по сегментам
  reports/figures/shap_summary.png     — SHAP summary (важность и направление влияния признаков)
  reports/figures/shap_dist_metro.png  — SHAP dependence для расстояния до метро

Запуск: `python -m src.analysis` (после `python -m src.train`)
"""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # рисуем в файл, без GUI

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

from src.features import MetroIndex, build_features  # noqa: E402
from src.train import load_config, time_split  # noqa: E402

SHAP_SAMPLE = 3000  # SHAP по всему test считается долго — берём случайную подвыборку


def segment_table(frame: pd.DataFrame, by: str) -> pd.DataFrame:
    """Метрики по сегментам. bias — медиана (pred / true - 1): < 0 значит модель занижает."""
    grouped = frame.groupby(by, observed=True)
    return pd.DataFrame(
        {
            "n": grouped.size(),
            "MAE, млн руб.": grouped["abs_err"].mean() / 1e6,
            "MAPE, %": grouped["ape"].mean() * 100,
            "bias, %": grouped["rel_err"].median() * 100,
        }
    )


def to_markdown(table: pd.DataFrame) -> str:
    """Простая markdown-таблица (без зависимости от tabulate)."""
    header = "| " + " | ".join([table.index.name or "segment", *table.columns]) + " |"
    sep = "|" + "---|" * (len(table.columns) + 1)
    rows = []
    for idx, row in table.iterrows():
        cells = [str(idx)] + [f"{v:,.0f}" if col == "n" else f"{v:.2f}" for col, v in row.items()]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows])


def main(config_path: str = "configs/config.yaml") -> None:
    cfg = load_config(config_path)
    paths = cfg["paths"]
    bundle = joblib.load(Path(paths["model_dir"]) / "model.joblib")
    model, shift = bundle["model"], bundle["level_shift"]

    df = pd.read_parquet(paths["clean_listings"])
    _, _, test = time_split(df, cfg["split"]["val_start"], cfg["split"]["test_start"])
    X_te = build_features(test, MetroIndex(bundle["metro_stations"]))

    pred = np.exp(model.predict(X_te) + shift)
    frame = X_te.copy()
    frame["price"] = test["price"].to_numpy()
    frame["pred"] = pred
    frame["abs_err"] = (frame["pred"] - frame["price"]).abs()
    frame["ape"] = frame["abs_err"] / frame["price"]
    frame["rel_err"] = frame["pred"] / frame["price"] - 1

    # Сегменты
    frame["price_quintile"] = pd.qcut(
        frame["price"], 5, labels=["Q1 (дешёвые)", "Q2", "Q3", "Q4", "Q5 (дорогие)"]
    )
    frame["metro_dist"] = pd.cut(
        frame["dist_metro_km"],
        [0, 0.5, 1, 2, 3, np.inf],
        labels=["<0.5 км", "0.5-1 км", "1-2 км", "2-3 км", ">3 км"],
        include_lowest=True,
    )
    frame["rooms_group"] = np.where(
        frame["is_studio"] == 1, "студия", frame["rooms"].clip(upper=4).astype(str)
    )
    frame["rooms_group"] = frame["rooms_group"].replace({"4": "4+"})
    frame["center_dist"] = pd.cut(
        frame["dist_center_km"],
        [0, 5, 10, 15, np.inf],
        labels=["<5 км", "5-10 км", "10-15 км", ">15 км"],
        include_lowest=True,
    )

    sections = [
        ("Ценовые квинтили (по фактической цене)", "price_quintile"),
        ("Расстояние до ближайшего метро", "metro_dist"),
        ("Расстояние до центра", "center_dist"),
        ("Число комнат", "rooms_group"),
        ("Тип рынка", "object_type"),
    ]
    lines = [
        "# Анализ ошибок CatBoost (с калибровкой уровня) на временном test",
        "",
        f"Test: объявления с {cfg['split']['test_start']}, n = {len(frame):,}. "
        "bias — медиана (прогноз / факт − 1): отрицательный — модель занижает цену.",
        "",
    ]
    for title, col in sections:
        table = segment_table(frame, col)
        table.index.name = col
        lines += [f"## {title}", "", to_markdown(table), ""]

    reports_dir = Path(paths["reports_dir"])
    (reports_dir / "segments.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    # SHAP: TreeExplainer умеет работать с CatBoost (включая категориальные признаки)
    fig_dir = reports_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    sample = X_te.sample(min(SHAP_SAMPLE, len(X_te)), random_state=cfg["seed"])
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(sample)

    plt.figure()
    shap.summary_plot(shap_values, sample, show=False, max_display=16)
    plt.title("SHAP summary (вклад в log(price))")
    plt.tight_layout()
    plt.savefig(fig_dir / "shap_summary.png", dpi=120)
    plt.close("all")

    plt.figure()
    shap.dependence_plot(
        "dist_metro_km", shap_values.values, sample, interaction_index=None, show=False
    )
    plt.title("SHAP dependence: расстояние до метро")
    plt.tight_layout()
    plt.savefig(fig_dir / "shap_dist_metro.png", dpi=120)
    plt.close("all")
    print(f"[ok] графики SHAP -> {fig_dir}")


if __name__ == "__main__":
    main()
