from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from facial_classifier_web.app import compare_frozen_test_sets


def make_test_set(
    root: Path,
    name: str,
    response_probability: float,
    feature_shift: float,
) -> dict:
    rows = []
    parameter_rows = []
    for mouse_index in range(3):
        mouse_id = f"{name}_M{mouse_index + 1:02d}"
        video_id = f"{mouse_id}_T01"
        for state, true_label, probabilities in [
            ("baseline", 0, [0.20, 0.22, 0.24]),
            (
                "immobility",
                1,
                [
                    response_probability - 0.02,
                    response_probability,
                    response_probability + 0.02,
                ],
            ),
        ]:
            behavior = "baseline" if state == "baseline" else "pleasure"
            for window_index, probability in enumerate(probabilities):
                rows.append(
                    {
                        "video_id": video_id,
                        "mouse_id": mouse_id,
                        "true_state": state,
                        "true_label": true_label,
                        "predicted_label": int(probability >= 0.5),
                        "probability_immobility": probability,
                        "behavior_event_id": f"{video_id}::{state}",
                        "event_progress": window_index / 2,
                    }
                )
                parameter_rows.append(
                    {
                        "video_id": video_id,
                        "mouse_id": mouse_id,
                        "behavior": behavior,
                        "bin_start_s": float(window_index * 2),
                        "bin_stop_s": float(window_index * 2 + 2),
                        "ear_angle_mean_bc": (
                            0.0
                            if state == "baseline"
                            else feature_shift + 0.02 * window_index
                        ),
                        "eye_width_mean_bc": (
                            0.0
                            if state == "baseline"
                            else feature_shift * 0.5 + 0.01 * window_index
                        ),
                    }
                )
    predictions = pd.DataFrame(rows)
    parameters = pd.DataFrame(parameter_rows)
    predictions_path = root / f"{name}_predictions.csv"
    parameter_path = root / f"{name}_parameters.csv"
    coordinates_path = root / f"{name}_umap_coordinates.csv"
    predictions.to_csv(predictions_path, index=False)
    parameters.to_csv(parameter_path, index=False)
    coordinates = predictions[
        ["video_id", "mouse_id", "true_state", "true_label", "event_progress"]
    ].copy()
    coordinates["dataset"] = "test"
    coordinates["state"] = coordinates["true_state"]
    coordinates["label"] = coordinates["true_label"]
    coordinates["UMAP1"] = np.where(
        coordinates["true_label"].eq(1),
        feature_shift,
        0.0,
    ) + coordinates["event_progress"] * 0.08
    coordinates["UMAP2"] = np.where(
        coordinates["true_label"].eq(1),
        response_probability,
        0.2,
    ) + np.arange(len(coordinates)) * 0.002
    coordinates.to_csv(coordinates_path, index=False)
    y_true = predictions["true_label"].to_numpy(dtype=int)
    y_pred = predictions["predicted_label"].to_numpy(dtype=int)
    matrix = np.zeros((2, 2), dtype=int)
    for truth, predicted in zip(y_true, y_pred):
        matrix[truth, predicted] += 1
    return {
        "test_run_id": name,
        "test_group_name": name,
        "test_set_role": "ctrl_holdout" if name == "CTRL_holdout" else "experimental",
        "selected_ctrl_model": "Logistic Regression",
        "experimental_response_behavior": "pleasure",
        "n_mice": 3,
        "n_videos": 3,
        "metrics": {
            "accuracy": float((y_true == y_pred).mean()),
            "balanced_accuracy": 1.0,
            "f1": 1.0,
            "roc_auc": 1.0,
        },
        "confusion_matrix": matrix.tolist(),
        "predictions_csv": str(predictions_path),
        "parameter_csv": str(parameter_path),
        "reference_umap": {"coordinates_csv": str(coordinates_path)},
    }


def main() -> None:
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        reference = make_test_set(root, "CTRL_holdout", 0.78, 0.8)
        comparison = make_test_set(root, "Experimental", 0.56, 0.25)
        result = compare_frozen_test_sets(
            reference,
            comparison,
            ["ear_angle_mean_bc", "eye_width_mean_bc"],
            root / "comparison",
            inference_unit="mouse",
            ctrl_response_behavior="pleasure",
        )
        assert result["reference_name"] == "CTRL_holdout"
        assert result["comparison_name"] == "Experimental"
        assert result["confusion_matrix_plot"]
        assert result["umap_comparison"]["plot"]
        assert Path(result["umap_comparison"]["coordinates_csv"]).exists()
        assert result["probability_summary"]["plot"]
        assert result["probability_permutation"]["plot"]
        assert result["feature_auc_statistics"]["n_features"] == 2
        assert Path(result["metrics_csv"]).exists()
        print("independent test-set comparison smoke test OK")


if __name__ == "__main__":
    main()
