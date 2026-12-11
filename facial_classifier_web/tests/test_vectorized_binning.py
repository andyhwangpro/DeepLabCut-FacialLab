from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import stroking_baseline_pleasure_facial_ml as preprocessing


def test_vectorized_bins_preserve_window_statistics() -> None:
    fps = 10.0
    n_frames = 100
    time_s = np.arange(n_frames, dtype=float) / fps
    frame = pd.DataFrame(
        {
            "time_s": time_s,
            "label": np.where(time_s < 5.0, 0, 1),
        }
    )
    rng = np.random.default_rng(11)
    for metric in preprocessing.METRICS:
        frame[metric] = rng.normal(size=n_frames)
    frame.loc[::7, preprocessing.METRICS[0]] = np.nan

    intervals = pd.DataFrame(
        [
            {
                "video_id": "M001_T01",
                "mouse_id": "M001",
                "trial_id": "T01",
                "behavior_norm": "baseline",
                "start_s": 0.0,
                "stop_s": 5.0,
                "fps": fps,
            },
            {
                "video_id": "M001_T01",
                "mouse_id": "M001",
                "trial_id": "T01",
                "behavior_norm": "music",
                "start_s": 5.0,
                "stop_s": 10.0,
                "fps": fps,
            },
        ]
    )
    result = preprocessing.aggregate_bins_for_video(
        frame,
        intervals,
        bin_seconds=2.0,
        response_behavior="music",
    )

    assert len(result) == 6
    assert result["behavior"].tolist() == [
        "baseline",
        "baseline",
        "baseline",
        "music",
        "music",
        "music",
    ]
    assert result["n_frames"].tolist() == [20, 20, 10, 20, 20, 10]
    assert np.allclose(
        result["bin_start_s"].to_numpy(dtype=float),
        np.array([0, 2, 4, 5, 7, 9], dtype=float),
    )
    first_metric = preprocessing.METRICS[0]
    first_window = frame.loc[frame["time_s"].lt(2.0), first_metric]
    assert np.isclose(
        result.loc[0, f"{first_metric}_mean"],
        first_window.mean(),
        equal_nan=True,
    )
    assert np.isclose(
        result.loc[0, f"{first_metric}_std"],
        first_window.std(ddof=1),
        equal_nan=True,
    )


if __name__ == "__main__":
    test_vectorized_bins_preserve_window_statistics()
    print("vectorized binning test OK")
