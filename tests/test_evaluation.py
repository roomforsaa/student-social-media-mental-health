"""Uji metrik, cross-validation, dan pentingnya fitur."""

from pathlib import Path

import pandas as pd
import pytest

from student_health.config import Config
from student_health.data import load_data
from student_health.evaluation import (
    cross_validate_models,
    feature_importance,
    regression_metrics,
    select_best_model,
)
from student_health.models import build_models
from student_health.preprocessing import split_data

DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "raw"
    / "student_social_media_mental_health.csv"
)


def test_regression_metrics_known_values():
    metrics = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 4.0])

    assert metrics["n"] == 3
    assert metrics["mae"] == pytest.approx(1 / 3)
    assert metrics["rmse"] == pytest.approx((1 / 3) ** 0.5)
    assert metrics["r2"] == pytest.approx(0.5)
    assert metrics["mean_bias"] == pytest.approx(1 / 3)


def test_cross_validate_models_returns_folds_and_summary():
    data = load_data(DATA_PATH)
    X_train, _, y_train, _ = split_data(data, Config())
    models = build_models(Config(n_estimators=5))

    folds, summary = cross_validate_models(
        models,
        X_train,
        y_train,
        cv_folds=3,
        random_state=42,
    )

    assert len(folds) == 9
    assert set(folds["model"]) == {"Dummy", "Ridge", "RandomForest"}
    assert len(summary) == 3
    assert {"mae_mean", "rmse_mean", "r2_mean"}.issubset(summary.columns)


def test_select_best_model_uses_lowest_mae():
    summary = pd.DataFrame(
        [
            {"model": "A", "mae_mean": 0.50, "rmse_mean": 0.60, "r2_mean": 0.50},
            {"model": "B", "mae_mean": 0.20, "rmse_mean": 0.30, "r2_mean": 0.80},
        ]
    )

    name, row = select_best_model(summary, metric="mae_mean")

    assert name == "B"
    assert row["mae_mean"] == 0.20


def test_feature_importance_is_sorted():
    data = load_data(DATA_PATH)
    X_train, X_test, y_train, y_test = split_data(data, Config())
    models = build_models(Config(n_estimators=20))
    model = models["RandomForest"]
    model.fit(X_train, y_train)

    importance = feature_importance(model, X_test, y_test)

    assert {"feature", "importance"}.issubset(importance.columns)
    assert importance["importance"].is_monotonic_decreasing
    assert len(importance) == 26
