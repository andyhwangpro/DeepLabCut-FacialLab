from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from facial_classifier_web.app import plot_music_mouse_trajectory_umap_3d


def test_music_trajectory_contains_one_line_per_mouse() -> None:
    rows: list[dict[str, object]] = []
    for mouse_index in range(2):
        for video_index in range(2):
            for behavior in ["baseline", "music"]:
                for point_index, progress in enumerate(np.linspace(0, 1, 8)):
                    offset = mouse_index * 0.4 + video_index * 0.05
                    response_shift = 1.0 if behavior == "music" else 0.0
                    rows.append(
                        {
                            "video_id": f"M{mouse_index}_T{video_index}",
                            "mouse_id": f"M{mouse_index}",
                            "behavior": behavior,
                            "event_progress": progress,
                            "UMAP1": offset + progress + response_shift,
                            "UMAP2": offset + progress**2,
                            "UMAP3": offset + np.sin(progress),
                        }
                    )
    coordinates = pd.DataFrame(rows)
    with tempfile.TemporaryDirectory() as temp:
        output = Path(temp) / "music_trajectory.png"
        result = plot_music_mouse_trajectory_umap_3d(
            coordinates,
            output,
            baseline_seconds=30.0,
            response_seconds=300.0,
        )
        trajectory = pd.read_csv(result["trajectory_csv"])

        assert output.exists()
        assert result["plot"]
        assert result["n_mice"] == 2
        assert set(trajectory["phase"]) == {"baseline", "music"}
        assert trajectory.groupby("mouse_id").size().tolist() == [92, 92]


if __name__ == "__main__":
    test_music_trajectory_contains_one_line_per_mouse()
    print("music continuous UMAP test OK")
