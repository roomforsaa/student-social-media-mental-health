"""Pemuatan dan pembersihan data mahasiswa."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS: tuple = (
    "Age",
    "Gender",
    "Country",
    "Academic_Level",
    "Most_Used_Platform",
    "Purpose_Of_Use",
    "Avg_Daily_Usage_Hours",
    "Daily_Unlocks",
    "Study_Hours",
    "Physical_Activity_Hours",
    "Sleep_Hours_Per_Night",
    "Stress_Level",
    "Mental_Health_Score",
)


def _validate_columns(frame: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}")


def clean_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Membersihkan data dan mengembalikan laporan pembersihan.

    Tindakan:
    1. Menghapus baris duplikat persis.
    2. Membulatkan nilai ``Physical_Activity_Hours`` negatif ke nol,
       karena jam aktivitas fisik tidak mungkin negatif.

    Parameters
    ----------
    frame:
        Data mentah dari CSV.

    Returns
    -------
    tuple:
        ``(data_bersih, laporan)``.
    """

    _validate_columns(frame)
    data = frame.copy()
    report = {"rows_raw": int(len(data))}

    before = len(data)
    data = data.drop_duplicates()
    report["duplicates_removed"] = int(before - len(data))

    negative = int((data["Physical_Activity_Hours"] < 0).sum())
    data["Physical_Activity_Hours"] = data["Physical_Activity_Hours"].clip(lower=0)
    report["negative_physical_activity_clipped"] = negative

    if data.isna().any().any():
        raise ValueError("Data mengandung nilai hilang setelah pembersihan.")

    report["rows_clean"] = int(len(data))
    return data, report


def load_and_clean(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Memuat CSV dan mengembalikan data bersih beserta laporan."""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File data tidak ditemukan: {path}")

    frame = pd.read_csv(path)
    return clean_data(frame)


def load_data(path: str | Path) -> pd.DataFrame:
    """Memuat data yang sudah dibersihkan."""

    data, _ = load_and_clean(path)
    return data
