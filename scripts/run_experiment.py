#!/usr/bin/env python3
"""Eksekusi eksperimen prediksi skor kesehatan mental.

Contoh penggunaan:
    python scripts/run_experiment.py \
        --data data/raw/student_social_media_mental_health.csv \
        --output results
"""

from __future__ import annotations

import argparse
from pathlib import Path

from student_health.config import Config
from student_health.pipeline import run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prediksi skor kesehatan mental mahasiswa."
    )
    parser.add_argument(
        "--data",
        default="data/raw/student_social_media_mental_health.csv",
        help="Jalur file CSV data.",
    )
    parser.add_argument(
        "--output",
        default="results",
        help="Direktori hasil (default: results).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_experiment(
        data_path=Path(args.data),
        output_dir=Path(args.output),
        config=Config(),
    )

    print(f"Model terbaik: {result['best_model']}")
    print("\nLaporan pembersihan:")
    print(result["cleaning_report"])

    print("\nRingkasan cross-validation:")
    print(result["cv_summary"].round(4).to_string(index=False))

    print("\nMetrik data uji:")
    for key, value in result["test_metrics"].items():
        print(f"{key}: {value:.6f}" if isinstance(value, float) else f"{key}: {value}")

    print("\nTop 10 fitur:")
    print(result["feature_importance"].head(10).round(6).to_string(index=False))


if __name__ == "__main__":
    main()
