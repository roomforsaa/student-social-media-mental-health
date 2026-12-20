"""Alur eksekusi eksperimen prediksi skor kesehatan mental."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .data import load_and_clean
from .evaluation import (
    cross_validate_models,
    feature_importance,
    regression_metrics,
    select_best_model,
)
from .models import build_models
from .preprocessing import NUMERIC_FEATURES, split_data
from .visualization import (
    plot_category_counts,
    plot_correlation_matrix,
    plot_feature_importance,
    plot_predicted_vs_actual,
    plot_residuals,
    plot_target_distribution,
)


def run_experiment(
    data_path: str | Path,
    output_dir: str | Path | None = None,
    config: Config | None = None,
) -> dict:
    """Menjalankan validasi silang, pemilihan model, dan evaluasi uji.

    Prosedur:
    1. Memuat dan membersihkan data.
    2. Membagi data latih/uji.
    3. Memvalidasi tiga model dengan k-fold.
    4. Memilih model berdasarkan MAE CV rata-rata.
    5. Melatih model terbaik pada data latih dan mengevaluasi di uji.
    6. Menghitung pentingnya fitur dan menyimpan tabel/figur.
    """

    config = config or Config()
    output_dir = Path(output_dir or config.output_dir)
    table_dir = output_dir / "tables"
    figure_dir = output_dir / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    data, cleaning_report = load_and_clean(data_path)
    X_train, X_test, y_train, y_test = split_data(data, config)

    models = build_models(config)
    cv_folds, cv_summary = cross_validate_models(
        models,
        X_train,
        y_train,
        cv_folds=config.cv_folds,
        random_state=config.random_state,
    )
    best_name, best_row = select_best_model(cv_summary, metric="mae_mean")

    best_model = models[best_name]
    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)

    metrics = regression_metrics(y_test, y_pred)
    importance = feature_importance(
        best_model,
        X_test,
        y_test,
        random_state=config.random_state,
    )
    predictions = pd.DataFrame(
        {
            "actual": y_test.to_numpy(dtype=float),
            "predicted": np.asarray(y_pred, dtype=float),
        },
        index=y_test.index,
    )

    plot_target_distribution(
        data[config.target],
        figure_dir / "01_target_distribution.png",
    )
    plot_correlation_matrix(
        data,
        list(NUMERIC_FEATURES) + [config.target],
        figure_dir / "02_correlation_matrix.png",
    )
    plot_predicted_vs_actual(
        y_test,
        y_pred,
        figure_dir / "03_predicted_vs_actual.png",
    )
    plot_residuals(
        y_test,
        y_pred,
        figure_dir / "04_residuals.png",
    )
    plot_feature_importance(
        importance,
        figure_dir / "05_feature_importance.png",
    )
    plot_category_counts(
        data,
        "Stress_Level",
        figure_dir / "06_stress_level.png",
    )

    pd.DataFrame([cleaning_report]).to_csv(
        table_dir / "cleaning_report.csv",
        index=False,
    )
    cv_folds.to_csv(table_dir / "cv_folds.csv", index=False)
    cv_summary.to_csv(table_dir / "cv_summary.csv", index=False)
    pd.DataFrame([{"model": best_name, **metrics}]).to_csv(
        table_dir / "test_metrics.csv",
        index=False,
    )
    importance.to_csv(table_dir / "feature_importance.csv", index=False)
    predictions.to_csv(table_dir / "test_predictions.csv")

    return {
        "best_model": best_name,
        "best_cv_row": best_row,
        "test_metrics": metrics,
        "feature_importance": importance,
        "predictions": predictions,
        "cv_folds": cv_folds,
        "cv_summary": cv_summary,
        "cleaning_report": cleaning_report,
        "output_dir": output_dir,
    }
