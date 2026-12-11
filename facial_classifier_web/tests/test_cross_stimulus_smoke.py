from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from facial_classifier_web.cross_stimulus_analysis import run_cross_stimulus_analysis


def synthetic_table(stimulus: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    response = "music" if stimulus == "music" else "pleasure"
    effect = np.array([1.2, 0.65, 1.0 if stimulus == "music" else -1.0])
    rows = []
    for mouse_index in range(4):
        for video_index in range(2):
            video_id = f"{stimulus}_M{mouse_index + 1:02d}_T{video_index + 1:02d}"
            mouse_id = f"{stimulus}_M{mouse_index + 1:02d}"
            for behavior, n_windows in [("baseline", 3), (response, 5)]:
                center = np.zeros(3) if behavior == "baseline" else effect
                for window in range(n_windows):
                    values = center + rng.normal(0, 0.22, size=3)
                    rows.append(
                        {
                            "video_id": video_id,
                            "mouse_id": mouse_id,
                            "behavior": behavior,
                            "bin_start_s": float(window * 2),
                            "eye_width_mean_bc": values[0],
                            "ear_angle_mean_bc": values[1],
                            "pad_area_mean_bc": values[2],
                            "pupil_width_mean_bc": (
                                np.nan
                                if stimulus == "music"
                                else float(values[0] * 0.1)
                            ),
                        }
                    )
    return pd.DataFrame(rows)


def main() -> None:
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        music_csv = root / "music.csv"
        stroking_csv = root / "stroking.csv"
        synthetic_table("music", 1).to_csv(music_csv, index=False)
        synthetic_table("stroking", 2).to_csv(stroking_csv, index=False)
        result = run_cross_stimulus_analysis(
            music_csv,
            stroking_csv,
            root / "output",
            inference_unit="mouse",
            n_permutations=100,
        )
        assert result["music_response_label"] == "music"
        assert result["stroking_response_label"] == "pleasure"
        assert result["n_features"] == 4
        assert result["n_comparable_features"] == 3
        assert result["n_not_comparable_features"] == 1
        assert result["category_counts"]["not_comparable"] == 1
        assert result["category_plot"]
        assert result["feature_plot"]
        assert result["feature_detail_plot"]
        assert result["cross_decoding"]["plot"]
        assert result["pca_plot"]
        print(
            "cross-stimulus smoke test OK:",
            result["representation_similarity"],
        )


if __name__ == "__main__":
    main()
