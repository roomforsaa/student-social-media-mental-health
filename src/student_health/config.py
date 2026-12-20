"""Konfigurasi default proyek kesehatan mental dan media sosial."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    """Parameter dan jalur yang digunakan eksperimen."""

    data_path: Path = Path("data/raw/student_social_media_mental_health.csv")
    output_dir: Path = Path("results")

    target: str = "Mental_Health_Score"
    drop_columns: tuple = ("Country",)

    test_size: float = 0.2
    random_state: int = 42
    cv_folds: int = 5
    n_estimators: int = 200
