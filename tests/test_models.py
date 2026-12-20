"""Uji pelatihan model dan prediksi."""

from pathlib import Path

import numpy as np

from student_health.config import Config
from student_health.data import load_data
from student_health.models import build_models
from student_health.preprocessing import split_data

DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "raw"
    / "student_social_media_mental_health.csv"
)


def test_dummy_predicts_training_mean():
    data = load_data(DATA_PATH)
    X_train, _, y_train, _ = split_data(data, Config())
    models = build_models(Config(n_estimators=10))

    models["Dummy"].fit(X_train, y_train)
    prediction = models["Dummy"].predict(X_train)

    assert np.allclose(prediction, float(y_train.mean()))


def test_random_forest_predictions_are_finite():
    data = load_data(DATA_PATH)
    X_train, X_test, y_train, y_test = split_data(data, Config())
    models = build_models(Config(n_estimators=20))

    models["RandomForest"].fit(X_train, y_train)
    prediction = models["RandomForest"].predict(X_test)

    assert prediction.shape == (len(y_test),)
    assert np.isfinite(prediction).all()


def test_unknown_category_is_handled():
    data = load_data(DATA_PATH)
    X_train, X_test, y_train, _ = split_data(data, Config())
    models = build_models(Config(n_estimators=10))
    models["RandomForest"].fit(X_train, y_train)

    X_new = X_test.iloc[:5].copy()
    X_new.loc[X_new.index[0], "Most_Used_Platform"] = "UnknownPlatform"
    prediction = models["RandomForest"].predict(X_new)

    assert prediction.shape == (5,)
    assert np.isfinite(prediction).all()
