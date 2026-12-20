"""Uji pembersihan data."""

from pathlib import Path

import pandas as pd

from student_health.data import clean_data, load_data

DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "raw"
    / "student_social_media_mental_health.csv"
)


def test_cleaning_removes_duplicates_and_clips_negative_activity():
    raw = pd.read_csv(DATA_PATH)
    clean, report = clean_data(raw)

    assert report["rows_raw"] == 5000
    assert report["duplicates_removed"] == 2
    assert report["negative_physical_activity_clipped"] == 10
    assert report["rows_clean"] == 4998
    assert (clean["Physical_Activity_Hours"] >= 0).all()
    assert not clean.isna().any().any()


def test_load_data_shape():
    data = load_data(DATA_PATH)
    assert data.shape == (4998, 13)
