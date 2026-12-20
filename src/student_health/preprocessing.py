"""Pembentukan fitur dan preprocessing model."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .config import Config

NUMERIC_FEATURES: tuple = (
    "Age",
    "Avg_Daily_Usage_Hours",
    "Daily_Unlocks",
    "Study_Hours",
    "Physical_Activity_Hours",
    "Sleep_Hours_Per_Night",
)

NOMINAL_FEATURES: tuple = (
    "Gender",
    "Most_Used_Platform",
    "Purpose_Of_Use",
)

ORDINAL_FEATURES: tuple = ("Academic_Level", "Stress_Level")

ORDINAL_CATEGORIES: dict = {
    "Academic_Level": [
        "High School",
        "Undergraduate",
        "Graduate",
        "Postgraduate",
    ],
    "Stress_Level": ["Low", "Medium", "High", "Very High"],
}


def build_preprocessor() -> ColumnTransformer:
    """Membangun pipeline preprocessing untuk fitur numerik, nominal, ordinal."""

    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    nominal = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
    )
    ordinal = OrdinalEncoder(
        categories=[ORDINAL_CATEGORIES[column] for column in ORDINAL_FEATURES],
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        dtype=float,
    )

    return ColumnTransformer(
        [
            ("numeric", numeric, list(NUMERIC_FEATURES)),
            ("nominal", nominal, list(NOMINAL_FEATURES)),
            ("ordinal", ordinal, list(ORDINAL_FEATURES)),
        ],
        remainder="drop",
    )


def split_data(
    data: pd.DataFrame,
    config: Config,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Membagi fitur dan target menjadi latih/uji.

    ``Country`` dihapus dari fitur karena memiliki 111 kategori dengan
    dominansi "Other"; pemisahan ini sengaja mengikuti analisis asli.
    """

    drop_columns = [config.target, *config.drop_columns]
    missing = [column for column in drop_columns if column not in data.columns]
    if missing:
        raise ValueError(f"Kolom tidak ditemukan: {missing}")

    features = data.drop(columns=drop_columns)
    target = data[config.target]

    return train_test_split(
        features,
        target,
        test_size=config.test_size,
        random_state=config.random_state,
    )
