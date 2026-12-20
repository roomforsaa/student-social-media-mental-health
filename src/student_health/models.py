"""Model pembanding dan model utama."""

from __future__ import annotations

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from .config import Config
from .preprocessing import build_preprocessor


def build_models(config: Config) -> dict[str, Pipeline]:
    """Membangun tiga pipeline: naive mean, ridge, dan random forest."""

    return {
        "Dummy": Pipeline(
            [
                ("prep", build_preprocessor()),
                ("model", DummyRegressor(strategy="mean")),
            ]
        ),
        "Ridge": Pipeline(
            [
                ("prep", build_preprocessor()),
                ("model", Ridge(alpha=1.0)),
            ]
        ),
        "RandomForest": Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=config.n_estimators,
                        random_state=config.random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }
