"""Metrik, cross-validation, dan pentingnya fitur."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold


def regression_metrics(y_true, y_pred, epsilon: float = 1e-12) -> dict:
    """Menghitung metrik regresi untuk vektor aktual dan prediksi."""

    actual = np.asarray(y_true, dtype=float).ravel()
    predicted = np.asarray(y_pred, dtype=float).ravel()

    if actual.shape != predicted.shape:
        raise ValueError("Panjang aktual dan prediksi harus sama.")
    if actual.size == 0:
        raise ValueError("Data uji tidak boleh kosong.")

    error = predicted - actual
    absolute_error = np.abs(error)
    ss_residual = float(np.sum(error**2))
    ss_total = float(np.sum((actual - actual.mean()) ** 2))

    r2 = 1.0 - ss_residual / ss_total if ss_total > 0 else float("nan")

    nonzero = np.abs(actual) > epsilon
    if nonzero.any():
        mape = float(
            np.mean(absolute_error[nonzero] / np.abs(actual[nonzero])) * 100.0
        )
    else:
        mape = float("nan")

    return {
        "n": int(actual.size),
        "mae": float(np.mean(absolute_error)),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mse": ss_residual / actual.size,
        "mape": mape,
        "r2": r2,
        "mean_bias": float(np.mean(error)),
    }


def cross_validate_models(
    models: dict[str, object],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validasi silang 5 fold untuk setiap model.

    Returns:
        ``(fold_results, summary)``. ``summary`` berisi rata-rata dan simpulan
        baku metrik MAE, RMSE, dan R² per model.
    """

    if cv_folds < 2:
        raise ValueError("cv_folds harus minimal 2.")

    kfold = KFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=random_state,
    )
    rows = []
    for name, model in models.items():
        for fold, (train_index, validation_index) in enumerate(
            kfold.split(X_train), start=1
        ):
            estimator = clone(model)
            estimator.fit(
                X_train.iloc[train_index],
                y_train.iloc[train_index],
            )
            prediction = estimator.predict(
                X_train.iloc[validation_index]
            )
            metrics = regression_metrics(
                y_train.iloc[validation_index],
                prediction,
            )
            rows.append({"model": name, "fold": fold, **metrics})

    fold_results = pd.DataFrame.from_records(rows)
    summary = (
        fold_results.groupby("model", as_index=False)
        .agg(
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            r2_mean=("r2", "mean"),
            r2_std=("r2", "std"),
        )
        .sort_values("mae_mean")
        .reset_index(drop=True)
    )
    return fold_results, summary


def select_best_model(
    summary: pd.DataFrame,
    metric: str = "mae_mean",
) -> tuple[str, pd.Series]:
    """Memilih model dengan metrik CV terkecil."""

    if metric not in summary.columns:
        raise ValueError(f"Metrik tidak ditemukan: {metric}")

    best_index = summary[metric].idxmin()
    row = summary.loc[best_index]
    return str(row["model"]), row


def feature_importance(
    pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    random_state: int = 42,
) -> pd.DataFrame:
    """Mengambil pentingnya fitur dari model tree atau permutation importance."""

    model = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["prep"]

    if hasattr(model, "feature_importances_"):
        names = preprocessor.get_feature_names_out()
        values = model.feature_importances_
    else:
        result = permutation_importance(
            pipeline,
            X_test,
            y_test,
            n_repeats=10,
            random_state=random_state,
            scoring="r2",
        )
        names = np.asarray(X_test.columns)
        values = result.importances_mean

    frame = pd.DataFrame(
        {
            "feature": np.asarray(names),
            "importance": np.asarray(values, dtype=float),
        }
    )
    return frame.sort_values("importance", ascending=False).reset_index(drop=True)
