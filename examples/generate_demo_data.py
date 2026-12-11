#!/usr/bin/env python
"""Generate synthetic DeepLabCut CSVs and BORIS labels for testing DLC FacialLab.

The generated dataset contains synthetic facial landmark coordinates (21 landmarks)
for 4 control mice (CTRL_M01..CTRL_M04) and 3 experimental mice (EXP_M01..EXP_M03),
along with a matching BORIS label CSV containing ``baseline`` and ``pleasure``
intervals. All values are purely synthetic and intended solely for demonstrating
and verifying the analysis pipeline.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


SCORER = "DLC_Resnet50_DemoFacial"
FPS = 30.0
DURATION_S = 60.0

BASE_LANDMARKS: dict[str, tuple[float, float]] = {
    "nose_tip": (210.0, 120.0),
    "nose_top": (195.0, 108.0),
    "nose_base": (182.0, 124.0),
    "pad_top": (188.0, 122.0),
    "pad_side": (176.0, 134.0),
    "pad_center": (190.0, 132.0),
    "eye_front": (162.0, 106.0),
    "eye_top": (150.0, 96.0),
    "eye_back": (138.0, 106.0),
    "eye_bottom": (150.0, 116.0),
    "ear_tip": (92.0, 56.0),
    "ear_base": (118.0, 104.0),
    "ear_outer_edge": (96.0, 82.0),
    "ear_inner_edge": (118.0, 78.0),
    "lower_lip": (198.0, 142.0),
    "chin_mid": (178.0, 148.0),
    "chin_tip": (160.0, 150.0),
    "pupil_front": (155.0, 106.0),
    "pupil_back": (145.0, 106.0),
    "pupil_top": (150.0, 101.0),
    "pupil_bottom": (150.0, 111.0),
}


def synthesize_video_dlc(
    rng: np.random.Generator,
    n_frames: int,
    stim_mask: np.ndarray,
    effect_scale: float,
) -> pd.DataFrame:
    """Create a 3-row-header DeepLabCut coordinate DataFrame."""
    columns = []
    arrays = []

    # Mouse-specific static geometry offset
    mouse_dx = rng.normal(0.0, 3.0)
    mouse_dy = rng.normal(0.0, 3.0)

    for bp, (bx, by) in BASE_LANDMARKS.items():
        x = np.full(n_frames, bx + mouse_dx, dtype=float) + rng.normal(0.0, 0.6, n_frames)
        y = np.full(n_frames, by + mouse_dy, dtype=float) + rng.normal(0.0, 0.6, n_frames)
        like = np.clip(rng.normal(0.96, 0.03, n_frames), 0.1, 1.0)

        # Inject a small fraction of low-likelihood frames to exercise pcutoff masking
        drop_mask = rng.random(n_frames) < 0.02
        like[drop_mask] = rng.uniform(0.1, 0.45, size=int(drop_mask.sum()))

        # Synthetic stimulus-evoked ear / eye / whisker-pad shifts
        if bp == "ear_tip":
            x[stim_mask] += 5.5 * effect_scale
            y[stim_mask] += 4.0 * effect_scale
        elif bp == "ear_outer_edge":
            x[stim_mask] += 2.5 * effect_scale
            y[stim_mask] += 2.0 * effect_scale
        elif bp == "eye_top":
            y[stim_mask] += 1.4 * effect_scale
        elif bp == "eye_bottom":
            y[stim_mask] -= 1.2 * effect_scale
        elif bp == "pad_center":
            x[stim_mask] += 1.8 * effect_scale

        for coord, vals in (("x", x), ("y", y), ("likelihood", like)):
            columns.append((SCORER, bp, coord))
            arrays.append(vals)

    multi_cols = pd.MultiIndex.from_tuples(columns, names=["scorer", "bodyparts", "coords"])
    df = pd.DataFrame(np.column_stack(arrays), columns=multi_cols)
    df.index.name = None
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("examples/demo_dataset"),
        help="Destination folder for synthetic DLC CSVs and BORIS labels.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    out_dir = args.output_dir.resolve()
    ctrl_dir = out_dir / "ctrl_dlc_csv"
    exp_dir = out_dir / "exp_dlc_csv"
    ctrl_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    n_frames = int(DURATION_S * FPS)
    times = np.arange(n_frames) / FPS
    stim_mask = (times >= 25.0) & (times <= 50.0)

    boris_rows: list[dict[str, object]] = []

    subjects = [
        ("ctrl_M01_T01", "CTRL_M01", ctrl_dir, 1.0),
        ("ctrl_M02_T01", "CTRL_M02", ctrl_dir, 0.95),
        ("ctrl_M03_T01", "CTRL_M03", ctrl_dir, 1.1),
        ("ctrl_M04_T01", "CTRL_M04", ctrl_dir, 0.9),
        ("exp_M01_T01", "EXP_M01", exp_dir, 0.25),
        ("exp_M02_T01", "EXP_M02", exp_dir, 0.20),
        ("exp_M03_T01", "EXP_M03", exp_dir, 0.30),
    ]

    for video_id, subject_id, folder, effect_scale in subjects:
        df = synthesize_video_dlc(rng, n_frames, stim_mask, effect_scale)
        csv_path = folder / f"{video_id}{SCORER}shuffle1_100000.csv"
        df.to_csv(csv_path)

        boris_rows.append(
            {
                "Observation id": video_id,
                "Media file name": f"{video_id}.mp4",
                "Subject": subject_id,
                "Behavior": "baseline",
                "Start (s)": 2.0,
                "Stop (s)": 22.0,
            }
        )
        boris_rows.append(
            {
                "Observation id": video_id,
                "Media file name": f"{video_id}.mp4",
                "Subject": subject_id,
                "Behavior": "pleasure",
                "Start (s)": 25.0,
                "Stop (s)": 50.0,
            }
        )

    labels_df = pd.DataFrame(boris_rows)
    labels_path = out_dir / "boris_labels_demo.csv"
    labels_df.to_csv(labels_path, index=False)

    print(f"Synthetic demo dataset created in: {out_dir}")
    print(f"  Control DLC CSVs:      {ctrl_dir} (4 files)")
    print(f"  Experimental DLC CSVs: {exp_dir} (3 files)")
    print(f"  BORIS labels:          {labels_path}")


if __name__ == "__main__":
    main()
