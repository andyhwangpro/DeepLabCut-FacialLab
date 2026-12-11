from __future__ import annotations

from pathlib import Path

import pandas as pd

from facial_classifier_web.app import load_ctrl_oof_predictions


def test_balanced_classifier_rows_map_back_to_source_windows(tmp_path: Path) -> None:
    classifier_root = tmp_path / "02_classifier"
    run_dir = classifier_root / "classifier_run"
    run_dir.mkdir(parents=True)

    pd.DataFrame(
        {
            "_source_row_index": [2, 5, 7],
            "video_id": ["M01_T01", "M02_T01", "M03_T01"],
            "mouse_id": ["M01", "M02", "M03"],
        }
    ).to_csv(
        classifier_root / "classifier_training_window_manifest.csv", index=False
    )
    pd.DataFrame(
        {
            "row_index": [0, 1, 2],
            "pred_probability_positive": [0.1, 0.5, 0.9],
        }
    ).to_csv(run_dir / "predictions_Random_Forest.csv", index=False)

    coordinates_path = tmp_path / "umap_window_coordinates_3d.csv"
    pd.DataFrame(
        {
            "row_index": list(range(8)),
            "video_id": [f"source_{index}" for index in range(8)],
            "mouse_id": [f"source_mouse_{index}" for index in range(8)],
            "behavior": ["baseline"] * 8,
        }
    ).to_csv(coordinates_path, index=False)

    recovered = load_ctrl_oof_predictions(
        {"output_dir": str(run_dir)},
        {"coordinates_3d_csv": str(coordinates_path)},
        "Random Forest",
    ).sort_values("row_index")

    assert recovered["row_index"].tolist() == [2, 5, 7]
    assert recovered["mouse_id"].tolist() == [
        "source_mouse_2",
        "source_mouse_5",
        "source_mouse_7",
    ]
    assert recovered["probability_immobility"].tolist() == [0.1, 0.5, 0.9]
