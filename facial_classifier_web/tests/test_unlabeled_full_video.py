from pathlib import Path

import numpy as np
import pandas as pd

from facial_classifier_web.app import (
    create_unlabeled_continuous_boris,
    extract_stimulus_markers_from_boris,
    plot_full_video_probability_comparison,
    score_continuous_ctrl_lomo,
)


def test_internal_unlabeled_intervals_keep_post_baseline_unlabeled(tmp_path: Path):
    dlc_path = tmp_path / "ctrl_m001_T01DLC_model.csv"
    dlc_path.write_text(
        "scorer,scorer\nbodyparts,bodyparts\ncoords,coords\n"
        + "0,0\n" * 300,
        encoding="utf-8",
    )
    output = create_unlabeled_continuous_boris(
        [dlc_path], tmp_path / "internal.csv", baseline_seconds=5, fps=30
    )
    intervals = pd.read_csv(output)
    assert intervals["Behavior"].tolist() == ["baseline", "continuous_unlabeled"]
    assert intervals["Start (s)"].tolist() == [0.0, 5.0]
    assert intervals["Stop (s)"].tolist() == [5.0, 10.0]


def test_continuous_ctrl_scoring_is_leave_one_mouse_out(tmp_path: Path):
    training_rows = []
    continuous_rows = []
    for mouse_index, mouse_id in enumerate(["m1", "m2"]):
        for label, behavior in [(0, "baseline"), (1, "pleasure")]:
            for repeat in range(3):
                training_rows.append(
                    {
                        "video_id": f"{mouse_id}_T01",
                        "mouse_id": mouse_id,
                        "trial_id": "T01",
                        "behavior": behavior,
                        "label": label,
                        "bin_start_s": float(label * 10 + repeat),
                        "bin_stop_s": float(label * 10 + repeat + 1),
                        "feature_bc": float(label * 2 + mouse_index * 0.1 + repeat * 0.01),
                    }
                )
        for window in range(4):
            continuous_rows.append(
                {
                    "video_id": f"{mouse_id}_T01",
                    "mouse_id": mouse_id,
                    "trial_id": "T01",
                    "behavior": "continuous_unlabeled",
                    "analysis_phase": "unlabeled_video",
                    "bin_start_s": float(window),
                    "bin_stop_s": float(window + 1),
                    "feature_bc": float(window),
                }
            )
    predictions, method = score_continuous_ctrl_lomo(
        pd.DataFrame(continuous_rows),
        pd.DataFrame(training_rows),
        ["feature_bc"],
        "Logistic Regression",
        "pleasure",
        False,
        tmp_path,
    )
    assert len(predictions) == 8
    assert predictions["probability_immobility"].between(0, 1).all()
    assert predictions["prediction_source"].str.contains("held out").all()
    assert method["method"] == "leave-one-mouse-out full-video scoring"


def test_full_video_plot_exports_raw_timecourse_tables(tmp_path: Path):
    def predictions(group_offset: float) -> pd.DataFrame:
        rows = []
        for video in ["v1", "v2"]:
            for index in range(5):
                rows.append(
                    {
                        "video_id": video,
                        "bin_start_s": float(index),
                        "bin_stop_s": float(index + 1),
                        "probability_immobility": np.clip(
                            0.2 + group_offset + index * 0.05, 0, 1
                        ),
                    }
                )
        return pd.DataFrame(rows)

    result = plot_full_video_probability_comparison(
        predictions(0.0),
        predictions(0.1),
        tmp_path,
        "Experimental",
        "pleasure",
        baseline_seconds=2,
    )
    assert result["plot"]
    assert Path(result["windows_csv"]).is_file()
    assert Path(result["group_mean_csv"]).is_file()
    assert result["probability_scale"] == "raw model probability"


def test_normalized_plot_uses_ctrl_boris_stroking_start_and_end(tmp_path: Path):
    boris_path = tmp_path / "ctrl_label.csv"
    pd.DataFrame(
        [
            {
                "Observation id": "v1.mp4",
                "Subject": "m1_T01",
                "Behavior": "stroking",
                "Start (s)": 20.0,
                "Stop (s)": 80.0,
            },
            {
                "Observation id": "v2.mp4",
                "Subject": "m2_T01",
                "Behavior": "stroking",
                "Start (s)": 30.0,
                "Stop (s)": 90.0,
            },
        ]
    ).to_csv(boris_path, index=False)

    rows = []
    for video_id in ["v1", "v2"]:
        for index in range(10):
            rows.append(
                {
                    "video_id": video_id,
                    "bin_start_s": float(index * 10),
                    "bin_stop_s": float((index + 1) * 10),
                    "event_stop_s": 100.0,
                    "probability_immobility": 0.2 + index * 0.05,
                }
            )
    ctrl = pd.DataFrame(rows)
    markers = extract_stimulus_markers_from_boris(boris_path, ctrl, "stroking")
    assert markers["stimulus_start_normalized"].tolist() == [0.2, 0.3]
    assert markers["stimulus_end_normalized"].tolist() == [0.8, 0.9]

    result = plot_full_video_probability_comparison(
        ctrl,
        ctrl.assign(probability_immobility=lambda frame: frame["probability_immobility"] + 0.1),
        tmp_path,
        "Experimental",
        "pleasure",
        baseline_seconds=20,
        normalize_video_time=True,
        ctrl_stimulus_markers=markers,
    )
    assert result["normalized_video_time"] is True
    assert result["ctrl_stimulus_markers"]["available"] is True
    assert np.isclose(
        result["ctrl_stimulus_markers"]["median_start_normalized"], 0.25
    )
    assert np.isclose(
        result["ctrl_stimulus_markers"]["median_end_normalized"], 0.85
    )
