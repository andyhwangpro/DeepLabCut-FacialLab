from __future__ import annotations

import sys
import unittest
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stroking_baseline_pleasure_facial_ml import music_intervals_for_video


def onset_table(onset_s: float = 500.0) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "video_id": "ctrl_M001_T01",
                "mouse_id": "ctrl_M001",
                "trial_id": "T01",
                "behavior_norm": "music",
                "start_s": onset_s,
                "stop_s": float("nan"),
            }
        ]
    )


class MusicTimingTests(unittest.TestCase):
    def test_music_response_window_is_configurable(self) -> None:
        for response_seconds, expected_stop in [
            (60.0, 560.0),
            (300.0, 800.0),
            (None, 1000.0),
        ]:
            with self.subTest(response_seconds=response_seconds):
                intervals = music_intervals_for_video(
                    onset_table(),
                    video_duration_s=1000.0,
                    baseline_seconds=300.0,
                    music_response_seconds=response_seconds,
                )
                baseline = intervals.loc[
                    intervals["behavior_norm"].eq("baseline")
                ].iloc[0]
                music = intervals.loc[intervals["behavior_norm"].eq("music")].iloc[0]
                self.assertEqual(baseline["start_s"], 200.0)
                self.assertEqual(baseline["stop_s"], 500.0)
                self.assertEqual(music["start_s"], 500.0)
                self.assertEqual(music["stop_s"], expected_stop)

    def test_music_baseline_and_response_are_truncated_to_available_video(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            intervals = music_intervals_for_video(
                onset_table(onset_s=120.0),
                video_duration_s=700.0,
                baseline_seconds=500.0,
                music_response_seconds=1000.0,
            )
        self.assertGreaterEqual(len(caught), 2)
        baseline = intervals.loc[intervals["behavior_norm"].eq("baseline")].iloc[0]
        music = intervals.loc[intervals["behavior_norm"].eq("music")].iloc[0]
        self.assertEqual(baseline["start_s"], 0.0)
        self.assertEqual(baseline["stop_s"], 120.0)
        self.assertEqual(music["stop_s"], 700.0)

    def test_music_response_duration_must_be_positive_when_set(self) -> None:
        with self.assertRaisesRegex(ValueError, "Music response duration"):
            music_intervals_for_video(
                onset_table(),
                video_duration_s=1000.0,
                baseline_seconds=300.0,
                music_response_seconds=0.0,
            )


if __name__ == "__main__":
    unittest.main()
