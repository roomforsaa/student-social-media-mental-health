"""Visualisasi eksplorasi dan hasil model."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _save(fig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_target_distribution(y: pd.Series, path: str | Path) -> None:
    """Memplot distribusi skor kesehatan mental."""

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.hist(y, bins=30, color="tab:blue", alpha=0.8, edgecolor="black")
    axis.axvline(
        y.mean(),
        color="tab:red",
        linestyle="--",
        label=f"Rata-rata = {y.mean():.3f}",
    )
    axis.set_title("Distribusi Mental Health Score")
    axis.set_xlabel("Skor kesehatan mental")
    axis.set_ylabel("Frekuensi")
    axis.grid(alpha=0.3)
    axis.legend()
    _save(figure, path)


def plot_correlation_matrix(
    data: pd.DataFrame,
    columns: list[str],
    path: str | Path,
) -> None:
    """Memplot matriks korelasi fitur numerik dan target."""

    selected = [column for column in columns if column in data.columns]
    correlation = data[selected].corr(numeric_only=True)

    figure, axis = plt.subplots(figsize=(10, 8))
    image = axis.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    axis.set_xticks(range(len(correlation.columns)))
    axis.set_yticks(range(len(correlation.index)))
    axis.set_xticklabels(correlation.columns, rotation=45, ha="right")
    axis.set_yticklabels(correlation.index)
    axis.set_title("Matriks Korelasi")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    _save(figure, path)


def plot_category_counts(
    data: pd.DataFrame,
    column: str,
    path: str | Path,
    top_n: int | None = None,
) -> None:
    """Memplot frekuensi kategori satu kolom."""

    counts = data[column].value_counts()
    if top_n is not None:
        counts = counts.head(top_n)

    figure, axis = plt.subplots(figsize=(10, 5))
    counts.plot(kind="bar", color="tab:green", ax=axis)
    axis.set_title(f"Frekuensi {column}")
    axis.set_xlabel(column)
    axis.set_ylabel("Frekuensi")
    axis.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=45, ha="right")
    _save(figure, path)


def plot_predicted_vs_actual(
    y_true: pd.Series,
    y_pred: pd.Series,
    path: str | Path,
) -> None:
    """Memplot aktual versus prediksi pada data uji."""

    figure, axis = plt.subplots(figsize=(7, 7))
    axis.scatter(y_true, y_pred, alpha=0.5, color="tab:blue")
    minimum = float(min(y_true.min(), y_pred.min()))
    maximum = float(max(y_true.max(), y_pred.max()))
    axis.plot([minimum, maximum], [minimum, maximum], color="black", linestyle="--")
    axis.set_xlabel("Aktual")
    axis.set_ylabel("Prediksi")
    axis.set_title("Aktual versus Prediksi (Data Uji)")
    axis.grid(alpha=0.3)
    _save(figure, path)


def plot_residuals(
    y_true: pd.Series,
    y_pred: pd.Series,
    path: str | Path,
) -> None:
    """Memplot residual terhadap prediksi dan distribusinya."""

    residuals = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(predicted, residuals, alpha=0.5, color="tab:orange")
    axes[0].axhline(0, color="black", linestyle="--")
    axes[0].set_xlabel("Prediksi")
    axes[0].set_ylabel("Residual")
    axes[0].set_title("Residual terhadap Prediksi")
    axes[0].grid(alpha=0.3)

    axes[1].hist(residuals, bins=30, color="tab:purple", alpha=0.8, edgecolor="black")
    axes[1].axvline(0, color="black", linestyle="--")
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Frekuensi")
    axes[1].set_title("Distribusi Residual")
    axes[1].grid(alpha=0.3)

    _save(figure, path)


def plot_feature_importance(
    importance: pd.DataFrame,
    path: str | Path,
    top_n: int = 15,
) -> None:
    """Memplot pentingnya fitur teratas."""

    selected = importance.head(top_n).sort_values("importance")
    figure, axis = plt.subplots(figsize=(10, 7))
    axis.barh(selected["feature"], selected["importance"], color="tab:red")
    axis.set_xlabel("Importance")
    axis.set_ylabel("Fitur")
    axis.set_title("Top Fitur Penting")
    axis.grid(axis="x", alpha=0.3)
    _save(figure, path)
