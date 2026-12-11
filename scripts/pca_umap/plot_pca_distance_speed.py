#!/usr/bin/env python
from __future__ import annotations

"""Plot distance-from-baseline and trajectory speed for z-scored side-view PCA."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OUTPUT_DIR = Path("outputs/sideview_pca_trajectory_zscore")
FIGURE_DIR = OUTPUT_DIR / "figures"
COORD_FILE = OUTPUT_DIR / "pca_trajectory_coordinates_zscore.csv"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 7,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def save_figure(fig: plt.Figure, base: Path) -> None:
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coord-file", type=Path, default=COORD_FILE, help="CSV with time_s, PC1, PC2, PC3 columns.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory (defaults to parent of --coord-file).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    global OUTPUT_DIR, FIGURE_DIR, COORD_FILE
    COORD_FILE = args.coord_file.resolve()
    OUTPUT_DIR = args.output_dir.resolve() if args.output_dir is not None else COORD_FILE.parent
    FIGURE_DIR = OUTPUT_DIR / "figures"

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    coords = pd.read_csv(COORD_FILE)
    time = coords["time_s"].to_numpy(float)
    xyz = coords[["PC1", "PC2", "PC3"]].to_numpy(float)

    baseline_mask = time < 0
    stim_mask = time >= 0
    baseline_ref = np.nanmean(xyz[baseline_mask], axis=0)
    distance = np.linalg.norm(xyz - baseline_ref, axis=1)

    segment_start = time[:-1]
    segment_end = time[1:]
    segment_mid = (segment_start + segment_end) / 2.0
    dt = segment_end - segment_start
    step_distance = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    speed = step_distance / dt

    point_table = coords.copy()
    point_table["distance_from_baseline_centroid"] = distance
    point_table.to_csv(OUTPUT_DIR / "pca_distance_from_baseline_by_time.csv", index=False)

    interval_table = pd.DataFrame(
        {
            "interval_start_s": segment_start,
            "interval_end_s": segment_end,
            "interval_mid_s": segment_mid,
            "trajectory_step_distance": step_distance,
            "trajectory_speed_per_s": speed,
            "distance_start": distance[:-1],
            "distance_end": distance[1:],
            "mean_distance": (distance[:-1] + distance[1:]) / 2.0,
        }
    )
    interval_table["interval_label"] = interval_table.apply(
        lambda row: f"{row.interval_start_s:g}-{row.interval_end_s:g} s", axis=1
    )
    interval_table.to_csv(OUTPUT_DIR / "pca_distance_speed_by_interval.csv", index=False)

    stim_intervals = interval_table.loc[
        (interval_table["interval_start_s"] >= 0) & (interval_table["interval_end_s"] <= 5)
    ].copy()
    top_distance = stim_intervals.sort_values("mean_distance", ascending=False).head(1)
    top_speed = stim_intervals.sort_values("trajectory_speed_per_s", ascending=False).head(1)
    summary = pd.DataFrame(
        [
            {
                "metric": "largest_mean_distance_from_baseline",
                "interval_label": top_distance["interval_label"].iloc[0],
                "value": top_distance["mean_distance"].iloc[0],
            },
            {
                "metric": "largest_trajectory_speed",
                "interval_label": top_speed["interval_label"].iloc[0],
                "value": top_speed["trajectory_speed_per_s"].iloc[0],
            },
        ]
    )
    summary.to_csv(OUTPUT_DIR / "pca_largest_change_summary.csv", index=False)

    color_distance = "#7E5AA6"
    color_speed = "#D27D4A"
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(4.8, 4.1),
        sharex=True,
        gridspec_kw={"height_ratios": [1.05, 0.95]},
        constrained_layout=True,
    )
    for ax in axes:
        ax.axvspan(-5, 0, color="#DDDDDD", alpha=0.35, lw=0)
        ax.axvspan(0, 5, color="#7E5AA6", alpha=0.07, lw=0)
        ax.axvline(0, color="#222222", lw=0.8)

    axes[0].plot(time, distance, color=color_distance, lw=2.0, marker="o", ms=3.2)
    axes[0].scatter(time[time == 0], distance[time == 0], s=38, facecolor="white", edgecolor="#222222", zorder=5)
    axes[0].set_ylabel("Distance from\nbaseline centroid")
    axes[0].set_title("Z-scored PCA trajectory deviation after beta-citronellol", fontsize=9.2)
    axes[0].text(-2.5, axes[0].get_ylim()[1], "baseline", ha="center", va="top", fontsize=7)
    axes[0].text(2.5, axes[0].get_ylim()[1], "stimulation", ha="center", va="top", fontsize=7)

    axes[1].plot(segment_mid, speed, color=color_speed, lw=2.0, marker="o", ms=3.2)
    axes[1].set_ylabel("Trajectory\nspeed")
    axes[1].set_xlabel("Time from stimulus onset (s)")

    for _, row in stim_intervals.iterrows():
        axes[1].text(
            row["interval_mid_s"],
            row["trajectory_speed_per_s"],
            row["interval_label"].replace(" s", ""),
            fontsize=5.8,
            ha="center",
            va="bottom",
            color="#555555",
        )

    axes[0].annotate(
        f"largest distance: {top_distance['interval_label'].iloc[0]}",
        xy=(top_distance["interval_mid_s"].iloc[0], top_distance["mean_distance"].iloc[0]),
        xytext=(0.98, 0.87),
        textcoords="axes fraction",
        ha="right",
        arrowprops={"arrowstyle": "-", "lw": 0.7, "color": "#555555"},
        fontsize=6.4,
    )
    axes[1].annotate(
        f"largest speed: {top_speed['interval_label'].iloc[0]}",
        xy=(top_speed["interval_mid_s"].iloc[0], top_speed["trajectory_speed_per_s"].iloc[0]),
        xytext=(0.98, 0.86),
        textcoords="axes fraction",
        ha="right",
        arrowprops={"arrowstyle": "-", "lw": 0.7, "color": "#555555"},
        fontsize=6.4,
    )
    axes[1].set_xlim(-5.2, 5.2)

    fig.text(
        0.5,
        -0.02,
        "Distance uses the mean pre-stimulus PCA coordinate (-5-0 s) as baseline reference; speed is step distance per second.",
        ha="center",
        fontsize=6,
    )
    save_figure(fig, FIGURE_DIR / "sideview_zscore_pca_distance_speed")
    print("Largest change summary:")
    print(summary.to_string(index=False))
    print(f"Outputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
