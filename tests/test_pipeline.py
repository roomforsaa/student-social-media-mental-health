"""Uji pipeline end-to-end pada data sintetis."""

from pathlib import Path

import numpy as np
import pandas as pd

from student_health.config import Config
from student_health.pipeline import run_experiment


def synthetic_frame(rows: int = 400, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    usage = rng.uniform(1.0, 8.8, rows)
    sleep = rng.uniform(3.6, 9.9, rows)
    score = 6.0 + 0.4 * (usage - 5.0) - 0.4 * (sleep - 7.0)
    score = np.clip(score + rng.normal(0, 0.5, rows), 3.6, 9.4)

    frame = pd.DataFrame(
        {
            "Age": rng.integers(18, 25, rows),
            "Gender": rng.choice(["Male", "Female"], rows),
            "Country": rng.choice(["Indonesia", "Other", "USA"], rows),
            "Academic_Level": rng.choice(
                ["High School", "Undergraduate", "Graduate"], rows
            ),
            "Most_Used_Platform": rng.choice(
                [
                    "Instagram",
                    "TikTok",
                    "Facebook",
                    "LinkedIn",
                    "YouTube",
                    "Twitter",
                    "Snapchat",
                    "WhatsApp",
                    "LINE",
                    "VKontakte",
                    "KakaoTalk",
                    "WeChat",
                ],
                rows,
            ),
            "Purpose_Of_Use": rng.choice(
                ["Entertainment", "Education", "Networking", "News"], rows
            ),
            "Avg_Daily_Usage_Hours": usage,
            "Daily_Unlocks": rng.integers(60, 274, rows),
            "Study_Hours": rng.uniform(0.3, 8.3, rows),
            "Physical_Activity_Hours": rng.uniform(-0.4, 4.1, rows),
            "Sleep_Hours_Per_Night": sleep,
            "Stress_Level": rng.choice(
                ["Low", "Medium", "High", "Very High"], rows
            ),
            "Mental_Health_Score": score,
        }
    )
    return frame


def test_run_experiment_writes_expected_outputs(tmp_path: Path) -> None:
    data = synthetic_frame()
    data_path = tmp_path / "synthetic.csv"
    data.to_csv(data_path, index=False)

    output = tmp_path / "results"
    config = Config(
        data_path=data_path,
        output_dir=output,
        n_estimators=20,
        cv_folds=3,
        test_size=0.2,
    )

    result = run_experiment(data_path, output, config=config)

    assert result["best_model"] in {"Dummy", "Ridge", "RandomForest"}
    assert result["test_metrics"]["n"] == 80
    assert len(result["cv_summary"]) == 3
    assert not result["feature_importance"].empty
    assert len(result["predictions"]) == 80

    assert (output / "tables" / "cleaning_report.csv").exists()
    assert (output / "tables" / "cv_folds.csv").exists()
    assert (output / "tables" / "cv_summary.csv").exists()
    assert (output / "tables" / "test_metrics.csv").exists()
    assert (output / "tables" / "feature_importance.csv").exists()
    assert (output / "tables" / "test_predictions.csv").exists()
    for name in (
        "01_target_distribution.png",
        "02_correlation_matrix.png",
        "03_predicted_vs_actual.png",
        "04_residuals.png",
        "05_feature_importance.png",
        "06_stress_level.png",
    ):
        assert (output / "figures" / name).exists()
