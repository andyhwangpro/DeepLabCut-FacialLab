from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from facial_classifier_web.app import build_classifier_training_table


def synthetic_music_table() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for video_index in range(2):
        video_id = f"ctrl_M{video_index + 1:03d}_T01"
        mouse_id = f"ctrl_M{video_index + 1:03d}"
        for window in range(250):
            rows.append(
                {
                    "video_id": video_id,
                    "mouse_id": mouse_id,
                    "behavior": "baseline",
                    "bin_start_s": float(window * 2),
                    "bin_stop_s": float(window * 2 + 2),
                    "ear_height_mean_bc": float(window),
                }
            )
        for window in range(1450):
            rows.append(
                {
                    "video_id": video_id,
                    "mouse_id": mouse_id,
                    "behavior": "music",
                    "bin_start_s": float(500 + window * 2),
                    "bin_stop_s": float(502 + window * 2),
                    "ear_height_mean_bc": float(window),
                }
            )
    return pd.DataFrame(rows)


def test_balanced_training_is_one_to_one_per_video() -> None:
    table = synthetic_music_table()
    training, summary = build_classifier_training_table(
        table,
        response_behavior="music",
        balance_one_to_one=True,
    )
    assert len(training) == 2 * (250 + 250)
    counts = (
        training.groupby(["video_id", "behavior"])
        .size()
        .unstack(fill_value=0)
    )
    assert np.all(counts["baseline"].to_numpy() == 250)
    assert np.all(counts["music"].to_numpy() == 250)
    assert np.all(summary["baseline_selected"].to_numpy() == 250)
    assert np.all(summary["response_selected"].to_numpy() == 250)

    # Sampling spans the complete response rather than keeping only the first
    # 500 seconds after onset.
    for _, video_table in training.loc[
        training["behavior"].eq("music")
    ].groupby("video_id"):
        assert video_table["bin_start_s"].min() == 500.0
        assert video_table["bin_start_s"].max() == 3398.0


def test_unbalanced_option_keeps_all_windows() -> None:
    table = synthetic_music_table()
    training, summary = build_classifier_training_table(
        table,
        response_behavior="music",
        balance_one_to_one=False,
    )
    assert len(training) == len(table)
    assert np.all(summary["baseline_selected"].to_numpy() == 250)
    assert np.all(summary["response_selected"].to_numpy() == 1450)


if __name__ == "__main__":
    test_balanced_training_is_one_to_one_per_video()
    test_unbalanced_option_keeps_all_windows()
    print("balanced classifier training tests OK")
