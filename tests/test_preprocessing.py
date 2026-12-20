"""Uji pembagian data dan preprocessing."""

from pathlib import Path

from student_health.config import Config
from student_health.data import load_data
from student_health.models import build_models
from student_health.preprocessing import build_preprocessor, split_data

DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "raw"
    / "student_social_media_mental_health.csv"
)


def test_split_shapes_and_dropped_columns():
    data = load_data(DATA_PATH)
    config = Config()
    X_train, X_test, y_train, y_test = split_data(data, config)

    assert len(X_train) == 3998
    assert len(X_test) == 1000
    assert "Country" not in X_train.columns
    assert config.target not in X_train.columns
    assert len(y_train) == len(X_train)
    assert len(y_test) == len(X_test)


def test_preprocessor_output_width():
    data = load_data(DATA_PATH)
    X_train, _, _, _ = split_data(data, Config())

    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(X_train)

    assert transformed.shape[1] == 26
    assert preprocessor.get_feature_names_out().__len__() == 26


def test_build_models_returns_three_pipelines():
    models = build_models(Config(n_estimators=10))
    assert set(models) == {"Dummy", "Ridge", "RandomForest"}
    for model in models.values():
        assert list(model.named_steps) == ["prep", "model"]
