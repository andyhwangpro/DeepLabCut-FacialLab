from __future__ import annotations

import tempfile
import warnings
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import stroking_baseline_pleasure_facial_ml as preprocessing
from facial_classifier_web.plot_event_locked_stroking_umap_trial import (
    feature_columns as event_umap_feature_columns,
)


def write_dlc_fixture(path: Path) -> None:
    scorer = "DLC_test"
    values: dict[tuple[str, str, str], list[float]] = {}

    def add_part(
        bodypart: str,
        x: list[float],
        y: list[float],
        likelihood: list[float],
    ) -> None:
        values[(scorer, bodypart, "x")] = x
        values[(scorer, bodypart, "y")] = y
        values[(scorer, bodypart, "likelihood")] = likelihood

    high = [0.99, 0.99, 0.99]
    add_part("nose_tip", [10, 10, 10], [0, 0, 0], high)
    add_part("ear_base", [0, 0, 0], [0, 0, 0], high)
    add_part("ear_tip", [0, 0, 0], [5, 5, 5], high)
    add_part("eye_back", [3, 3, 3], [2, 2, 2], high)
    add_part("eye_front", [5, 5, 5], [2, 2, 2], [0.99, 0.75, 0.99])

    frame = pd.DataFrame(values)
    frame.columns = pd.MultiIndex.from_tuples(frame.columns)
    frame.to_csv(path, index=False)


def test_pcutoff_masks_only_the_low_confidence_bodypart() -> None:
    with tempfile.TemporaryDirectory() as temp:
        csv_path = Path(temp) / "fixtureDLC.csv"
        write_dlc_fixture(csv_path)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            coords = preprocessing.extract_dlc_coordinates(csv_path, pcutoff=0.80)

        # The middle eye point is below 0.80 and must remain missing.  This
        # catches accidental interpolation across the low-confidence frame.
        assert np.isnan(coords.loc[1, "eye_front_x"])
        assert np.isnan(coords.loc[1, "eye_front_y"])
        assert np.isfinite(coords.loc[0, "eye_front_x"])
        assert np.isfinite(coords.loc[2, "eye_front_x"])

        # Other bodyparts in the same frame remain usable.
        assert np.isfinite(coords.loc[1, "ear_tip_x"])
        metrics = preprocessing.calculate_frame_metrics(coords, fps=30.0)
        assert np.isnan(metrics.loc[1, "eye_width"])
        assert np.isclose(metrics.loc[1, "ear_height"], 0.5)


def test_pcutoff_setting_changes_the_mask() -> None:
    with tempfile.TemporaryDirectory() as temp:
        csv_path = Path(temp) / "fixtureDLC.csv"
        write_dlc_fixture(csv_path)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            coords = preprocessing.extract_dlc_coordinates(csv_path, pcutoff=0.60)

        assert np.isfinite(coords.loc[1, "eye_front_x"])
        metrics = preprocessing.calculate_frame_metrics(coords, fps=30.0)
        assert np.isclose(metrics.loc[1, "eye_width"], 0.2)


def test_qc_columns_are_not_used_as_event_umap_features() -> None:
    frame = pd.DataFrame(
        {
            "video_id": ["ctrl_M001_T01"],
            "time_s": [0.0],
            "ear_height": [0.5],
            "pcutoff": [0.8],
            "valid_bodypart_count": [20],
            "valid_bodypart_fraction": [20 / 21],
        }
    )
    assert event_umap_feature_columns(frame) == ["ear_height"]


if __name__ == "__main__":
    test_pcutoff_masks_only_the_low_confidence_bodypart()
    test_pcutoff_setting_changes_the_mask()
    test_qc_columns_are_not_used_as_event_umap_features()
    print("pcutoff bodypart masking tests OK")
