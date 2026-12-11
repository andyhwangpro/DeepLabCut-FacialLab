from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


ALIGNED_DIMS = [
    "UMAP1_baseline_aligned",
    "UMAP2_baseline_aligned",
    "UMAP3_baseline_aligned",
]


def aggregate_state_trajectory(
    coordinates: pd.DataFrame,
    state: str,
    grid: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Interpolate each real event separately, then average event->video->mouse->group."""
    subset = coordinates.loc[coordinates["state"].eq(state)].copy()
    event_rows: list[dict[str, object]] = []
    for keys, event in subset.groupby(
        ["dataset_group", "mouse_id", "video_id", "behavior_event_id"],
        dropna=False,
        sort=False,
    ):
        group, mouse_id, video_id, event_id = keys
        progress = pd.to_numeric(event["event_progress"], errors="coerce")
        valid = progress.notna()
        for dimension in ALIGNED_DIMS:
            valid &= pd.to_numeric(event[dimension], errors="coerce").notna()
        if not valid.any():
            continue

        progress_values = progress.loc[valid].clip(0, 1).to_numpy(dtype=float)
        order = np.argsort(progress_values)
        progress_values = progress_values[order]
        unique_progress, unique_index = np.unique(progress_values, return_index=True)
        interpolated: dict[str, np.ndarray] = {}
        for dimension in ALIGNED_DIMS:
            values = pd.to_numeric(event.loc[valid, dimension], errors="coerce").to_numpy(dtype=float)
            values = values[order][unique_index]
            interpolated[dimension] = (
                np.repeat(values[0], len(grid))
                if len(unique_progress) == 1
                else np.interp(grid, unique_progress, values)
            )
        for index, progress_value in enumerate(grid):
            event_rows.append(
                {
                    "dataset_group": str(group),
                    "mouse_id": str(mouse_id),
                    "video_id": str(video_id),
                    "behavior_event_id": str(event_id),
                    "state": state,
                    "normalized_progress": float(progress_value),
                    **{dimension: float(interpolated[dimension][index]) for dimension in ALIGNED_DIMS},
                }
            )

    event_grid = pd.DataFrame(event_rows)
    if event_grid.empty:
        raise ValueError(f"No usable {state!r} events were found.")
    video_grid = event_grid.groupby(
        ["dataset_group", "mouse_id", "video_id", "state", "normalized_progress"],
        as_index=False,
    )[ALIGNED_DIMS].mean()
    mouse_grid = video_grid.groupby(
        ["dataset_group", "mouse_id", "state", "normalized_progress"],
        as_index=False,
    )[ALIGNED_DIMS].mean()
    group_grid = mouse_grid.groupby(
        ["dataset_group", "state", "normalized_progress"],
        as_index=False,
    )[ALIGNED_DIMS].mean()
    return event_grid, mouse_grid, group_grid


def save_figure(fig: plt.Figure, output_stem: Path) -> None:
    fig.savefig(output_stem.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(output_stem.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(output_stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight", facecolor="white")


def smooth_coordinates(table: pd.DataFrame, sigma: float) -> np.ndarray:
    values = table[ALIGNED_DIMS].to_numpy(dtype=float)
    if sigma <= 0 or len(values) < 3:
        return values
    return np.column_stack(
        [gaussian_filter1d(values[:, index], sigma=sigma, mode="nearest") for index in range(3)]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--experimental-label", default="Experimental")
    parser.add_argument("--smooth-sigma", type=float, default=1.15)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    coordinates = pd.read_csv(args.input_csv)
    required = {
        "dataset_group",
        "mouse_id",
        "video_id",
        "behavior_event_id",
        "event_progress",
        "state",
        *ALIGNED_DIMS,
    }
    missing = sorted(required.difference(coordinates.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    baseline_event, baseline_mouse, baseline_group = aggregate_state_trajectory(
        coordinates, "baseline", np.linspace(0.0, 1.0, 11)
    )
    response_event, response_mouse, response_group = aggregate_state_trajectory(
        coordinates, "immobility", np.linspace(0.0, 1.0, 21)
    )
    event_grid = pd.concat([baseline_event, response_event], ignore_index=True)
    mouse_grid = pd.concat([baseline_mouse, response_mouse], ignore_index=True)
    group_grid = pd.concat([baseline_group, response_group], ignore_index=True)
    event_grid.to_csv(args.output_dir / "trial_umap_event_grid.csv", index=False, encoding="utf-8-sig")
    mouse_grid.to_csv(args.output_dir / "trial_umap_mouse_grid.csv", index=False, encoding="utf-8-sig")
    group_grid.to_csv(args.output_dir / "trial_umap_group_grid.csv", index=False, encoding="utf-8-sig")

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
        }
    )
    colors = {"CTRL": "#2563EB", "Experimental": "#DC2626"}
    labels = {"CTRL": "CTRL", "Experimental": args.experimental_label}
    fig = plt.figure(figsize=(7.1, 5.8))
    ax = fig.add_subplot(111, projection="3d")

    for group in ["CTRL", "Experimental"]:
        color = colors[group]
        baseline = group_grid.loc[
            group_grid["dataset_group"].eq(group) & group_grid["state"].eq("baseline")
        ].sort_values("normalized_progress")
        response = group_grid.loc[
            group_grid["dataset_group"].eq(group) & group_grid["state"].eq("immobility")
        ].sort_values("normalized_progress")
        if not baseline.empty:
            baseline_smooth = smooth_coordinates(baseline, args.smooth_sigma)
            ax.plot(
                baseline_smooth[:, 0], baseline_smooth[:, 1], baseline_smooth[:, 2],
                color=color, linestyle="--", linewidth=1.8, alpha=0.9,
            )
            ax.scatter(
                baseline[ALIGNED_DIMS[0]], baseline[ALIGNED_DIMS[1]], baseline[ALIGNED_DIMS[2]],
                facecolor="white", edgecolor=color, linewidth=0.8, s=22, alpha=0.55, depthshade=False,
            )
        if not response.empty:
            response_smooth = smooth_coordinates(response, args.smooth_sigma)
            ax.plot(
                response_smooth[:, 0], response_smooth[:, 1], response_smooth[:, 2],
                color=color, linewidth=2.6, alpha=0.95,
            )
            marker_rows = response.iloc[::2]
            ax.scatter(
                marker_rows[ALIGNED_DIMS[0]], marker_rows[ALIGNED_DIMS[1]], marker_rows[ALIGNED_DIMS[2]],
                facecolor=color, edgecolor="white", linewidth=0.5, s=25, alpha=0.48, depthshade=False,
            )
            ax.text(
                response_smooth[-1, 0], response_smooth[-1, 1], response_smooth[-1, 2],
                f"  {labels[group]}", color=color, fontsize=9, weight="bold",
            )

    ax.scatter(0, 0, 0, marker="o", s=70, facecolor="white", edgecolor="#111827", linewidth=1.2)
    ax.plot([], [], [], color="#64748B", linestyle="--", marker="o", markerfacecolor="white", label="Baseline fragment progress")
    ax.plot([], [], [], color="#64748B", linestyle="-", marker="o", label="Response fragment progress")
    ax.set_xlabel("UMAP 1 (baseline aligned)", labelpad=7)
    ax.set_ylabel("UMAP 2 (baseline aligned)", labelpad=7)
    ax.set_zlabel("UMAP 3 (baseline aligned)", labelpad=7)
    ax.set_title(f"Baseline and response dynamics: CTRL vs {args.experimental_label}", pad=12)
    ax.view_init(elev=23, azim=-58)
    ax.grid(True, alpha=0.16)
    ax.legend(loc="upper left")
    fig.text(
        0.02, 0.015,
        "Each labeled fragment was normalized separately; no line connects discontinuous baseline and response fragments.",
        fontsize=7, color="#475569",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    output_stem = args.output_dir / "trial_umap_baseline_and_response_3d_smoothed"
    save_figure(fig, output_stem)
    plt.close(fig)

    method = {
        "core_question": "Do CTRL and experimental response paths diverge after showing baseline dynamics?",
        "input": "per-video baseline-aligned coordinates in frozen CTRL UMAP space",
        "baseline_display": "each baseline fragment interpolated separately to 11 normalized points",
        "response_display": "each response fragment interpolated separately to 21 normalized points",
        "averaging": "event -> video -> mouse -> group; equal mouse weight",
        "line_integrity": "baseline and response paths are not connected",
        "display_smoothing": (
            f"Gaussian sigma={args.smooth_sigma:g}, applied separately to group-mean baseline and response paths; "
            "raw group-mean points remain visible and source coordinates are unchanged"
        ),
        "inference": "exploratory visualization only",
    }
    (args.output_dir / "trial_umap_method.json").write_text(
        json.dumps(method, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
