#!/usr/bin/env python
from __future__ import annotations

"""Side-view beta-citronellol PCA trajectory with baseline correction + z-score.

Workflow:
  1. Read side-view DLC coordinates and compute facial metrics.
  2. Extract -5 to +5 s around each labelled betacitro event.
  3. Baseline-correct each event by subtracting its own -5 to 0 s mean.
  4. Z-score each feature across all event x time samples after baseline correction.
  5. Average z-scored event trajectories.
  6. Fit PCA on the event-averaged 0 to 5 s stimulus trajectory.
  7. Plot the full -5 to +5 s trajectory in PC1-PC2-PC3 without manual alignment.
"""

import argparse
from pathlib import Path
import sys
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import sideview_pca_trajectory as side


OUTPUT_DIR = Path("outputs/sideview_pca_trajectory_zscore")
FIGURE_DIR = OUTPUT_DIR / "figures"
TIME_STEP_S = 1.0
BASELINE_WINDOW = (-5.0, 0.0)
STIM_WINDOW = (0.0, 5.0)
EPSILON = 1e-12

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 7,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)


def save_figure(fig: plt.Figure, base: Path) -> None:
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_timeline_axis(fig: plt.Figure) -> None:
    ax = fig.add_axes([0.16, 0.79, 0.72, 0.11])
    ax.plot([-5.0, -0.12], [0, 0], color="#777777", lw=1.4, ls="--")
    ax.plot([0.12, 5.0], [0, 0], color="#222222", lw=1.5)
    ax.scatter(-5.0, 0, s=26, marker="o", color="#777777", zorder=3)
    ax.scatter(0.0, 0, s=34, marker="o", facecolor="white", edgecolor="#222222", linewidth=0.8, zorder=4)
    ax.scatter(5.0, 0, s=31, marker="^", color="#222222", zorder=4)
    ax.text(-2.5, 0.30, "baseline window", ha="center", va="bottom", fontsize=7)
    ax.text(2.5, 0.30, "stimulation window", ha="center", va="bottom", fontsize=7)
    ax.text(0.0, 0.55, "stimulus onset", ha="center", va="bottom", fontsize=7)
    for x, label in [(-5.0, "-5 s"), (0.0, "0 s"), (5.0, "5 s")]:
        ax.text(x, -0.32, label, ha="center", va="top", fontsize=7)
    ax.set(xlim=(-5.5, 5.5), ylim=(-0.68, 0.80))
    ax.axis("off")


def extract_baseline_corrected_trajectories(
    csv_dir: Path,
    label_file: Path,
    behavior_name: str,
) -> tuple[np.ndarray, pd.DataFrame, np.ndarray, pd.DataFrame]:
    events = side.read_events(label_file, behavior_name)
    relative_time = np.round(np.arange(-5.0, 5.0 + 1e-9, TIME_STEP_S), 10)
    baseline_mask = (relative_time >= BASELINE_WINDOW[0] - 1e-9) & (
        relative_time < BASELINE_WINDOW[1] - 1e-9
    )

    video_cache: dict[str, tuple[pd.DataFrame, np.ndarray]] = {}
    needed_videos = set(events["video_name"])
    for csv_path in sorted(csv_dir.glob("*.csv")):
        video_name = side.video_name_from_csv(csv_path)
        if video_name not in needed_videos:
            continue
        coords = side.read_side_coords(csv_path)
        metrics = side.calculate_side_metrics(coords)
        video_cache[video_name] = (metrics, coords["time_s"].to_numpy(float))

    trajectories: list[np.ndarray] = []
    used_event_rows: list[dict[str, object]] = []
    qc_rows: list[dict[str, object]] = []
    for event in events.itertuples(index=False):
        if event.video_name not in video_cache:
            qc_rows.append({**event._asdict(), "used": False, "reason": "missing DLC csv"})
            continue
        metrics, absolute_time = video_cache[event.video_name]
        if event.event_time_s - 5.0 < absolute_time.min() or event.event_time_s + 5.0 > absolute_time.max():
            qc_rows.append({**event._asdict(), "used": False, "reason": "event too close to video edge"})
            continue
        raw = side.sample_event_trajectory(metrics, absolute_time, event.event_time_s, relative_time)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            baseline_mean = np.nanmean(raw[baseline_mask], axis=0)
        corrected = raw - baseline_mean
        trajectories.append(corrected)
        used_event_rows.append(event._asdict())
        qc_rows.append(
            {
                **event._asdict(),
                "used": True,
                "reason": "",
                "corrected_finite_fraction": float(np.isfinite(corrected).mean()),
            }
        )

    if not trajectories:
        raise RuntimeError("No valid betacitro event trajectories were extracted.")
    return (
        np.stack(trajectories),
        pd.DataFrame(used_event_rows),
        relative_time,
        pd.DataFrame(qc_rows),
    )


def zscore_trajectories(trajectory_array: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    flat = trajectory_array.reshape(-1, trajectory_array.shape[-1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        feature_mean = np.nanmean(flat, axis=0)
        feature_sd = np.nanstd(flat, axis=0, ddof=1)
    keep = np.isfinite(feature_mean) & np.isfinite(feature_sd) & (feature_sd > EPSILON)
    kept_features = [feature for feature, ok in zip(side.SIDE_FEATURES, keep) if ok]
    if len(kept_features) < 3:
        raise RuntimeError("Fewer than three z-score-able features remain.")
    z = (trajectory_array[:, :, keep] - feature_mean[keep]) / feature_sd[keep]
    return z, feature_mean[keep], feature_sd[keep], keep, kept_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-dir", type=Path, default=side.CSV_DIR, help="Directory of side-view DLC CSV files.")
    parser.add_argument("--label-file", type=Path, default=side.LABEL_FILE, help="BORIS label file (.xlsx or .csv).")
    parser.add_argument("--behavior", type=str, default=side.DEFAULT_EVENT_BEHAVIOR, help="Stimulus event name in BORIS Behavior column.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Output directory for z-scored PCA results.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    global OUTPUT_DIR, FIGURE_DIR
    OUTPUT_DIR = args.output_dir.resolve()
    FIGURE_DIR = OUTPUT_DIR / "figures"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    trajectories, used_events, relative_time, qc = extract_baseline_corrected_trajectories(
        csv_dir=args.csv_dir.resolve(),
        label_file=args.label_file.resolve(),
        behavior_name=args.behavior,
    )
    z_trajectories, z_mean, z_sd, keep_mask, kept_features = zscore_trajectories(trajectories)

    stim_mask = (relative_time >= STIM_WINDOW[0] - 1e-9) & (relative_time <= STIM_WINDOW[1] + 1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean_trajectory = np.nanmean(z_trajectories, axis=0)

    fit_matrix = mean_trajectory[stim_mask]
    fit_keep = np.isfinite(fit_matrix).any(axis=0)
    fit_features = [feature for feature, ok in zip(kept_features, fit_keep) if ok]
    fit_matrix = fit_matrix[:, fit_keep]
    mean_trajectory_fit = mean_trajectory[:, fit_keep]

    imputer = SimpleImputer(strategy="median")
    fit_matrix = imputer.fit_transform(fit_matrix)
    pca = PCA(n_components=3, random_state=42).fit(fit_matrix)
    projected = pca.transform(imputer.transform(mean_trajectory_fit))

    onset_index = int(np.argmin(np.abs(relative_time - 0.0)))
    final_index = int(np.argmin(np.abs(relative_time - 5.0)))

    coord = pd.DataFrame(
        {
            "time_s": relative_time,
            "PC1": projected[:, 0],
            "PC2": projected[:, 1],
            "PC3": projected[:, 2],
            "segment": np.where(relative_time < 0, "baseline", "stimulation"),
        }
    )
    coord.to_csv(OUTPUT_DIR / "pca_trajectory_coordinates_zscore.csv", index=False)
    used_events.to_csv(OUTPUT_DIR / "events_used.csv", index=False)
    qc.to_csv(OUTPUT_DIR / "event_qc.csv", index=False)
    pd.DataFrame(
        {
            "feature": fit_features,
            "zscore_mean": z_mean[fit_keep],
            "zscore_sd": z_sd[fit_keep],
        }
    ).to_csv(OUTPUT_DIR / "zscore_parameters.csv", index=False)
    pd.DataFrame(
        pca.components_.T,
        index=fit_features,
        columns=["PC1", "PC2", "PC3"],
    ).reset_index(names="feature").to_csv(OUTPUT_DIR / "pca_loadings.csv", index=False)
    pd.DataFrame(
        {
            "component": ["PC1", "PC2", "PC3"],
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "cumulative_explained_variance": np.cumsum(pca.explained_variance_ratio_),
        }
    ).to_csv(OUTPUT_DIR / "pca_explained_variance.csv", index=False)
    np.savez_compressed(
        OUTPUT_DIR / "event_trajectories_baseline_corrected_zscore.npz",
        z_trajectories=z_trajectories.astype(np.float32),
        time_s=relative_time,
        feature_names=np.asarray(kept_features),
        event_id=used_events["event_id"].to_numpy(str),
        mouse_id=used_events["mouse_id"].to_numpy(str),
    )
    joblib.dump(
        {
            "pca": pca,
            "imputer": imputer,
            "baseline_window_s": BASELINE_WINDOW,
            "fit_window_s": STIM_WINDOW,
            "time_step_s": TIME_STEP_S,
            "zscore_features": fit_features,
            "manual_pca_alignment": False,
        },
        OUTPUT_DIR / "pca_model_zscore.joblib",
    )

    # Include the onset point in both segments so the red baseline trajectory
    # and blue stimulus trajectory meet at the same 0 s coordinate.
    baseline = relative_time <= 0
    stimulation = relative_time >= 0
    baseline_color = "#D94A4A"
    stimulation_color = "#2F6DB5"
    handles = [
        Line2D([0], [0], color=baseline_color, lw=1.8, label="Baseline (-5-0 s)"),
        Line2D(
            [0],
            [0],
            color=stimulation_color,
            lw=2.4,
            label="Betacitro (0-5 s)",
        ),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor="#222222", markersize=5.4, label="Onset (0 s)"),
        Line2D([0], [0], marker="^", linestyle="none", color="#222222", markersize=5.2, label="End (5 s)"),
    ]

    fig = plt.figure(figsize=(4.9, 4.9))
    fig.suptitle("Z-scored side-view beta-citronellol facial-state trajectory", y=0.985, fontsize=10.2)
    make_timeline_axis(fig)
    ax = fig.add_axes([0.07, 0.08, 0.86, 0.66], projection="3d")
    ax.plot(
        projected[baseline, 0],
        projected[baseline, 1],
        projected[baseline, 2],
        color=baseline_color,
        lw=1.8,
        ls="-",
        alpha=1.0,
    )
    stim_line = ax.plot(
        projected[stimulation, 0],
        projected[stimulation, 1],
        projected[stimulation, 2],
        color=stimulation_color,
        lw=2.4,
        ls="-",
    )[0]
    ax.scatter(*projected[onset_index], marker="o", s=42, facecolor="white", edgecolor="#222222", linewidth=0.9, depthshade=False, zorder=6)
    ax.scatter(*projected[final_index], marker="^", s=44, color="#222222", edgecolor="white", linewidth=0.5, depthshade=False, zorder=6)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)")
    ax.set_zlabel("")
    fig.text(0.955, 0.43, f"PC3 ({pca.explained_variance_ratio_[2] * 100:.1f}%)", rotation=90, va="center", ha="center")
    ax.view_init(elev=17, azim=-60)
    ax.set_box_aspect((1.08, 1.08, 0.92))
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(nbins=4))
        axis.pane.set_facecolor((0.97, 0.97, 0.97, 0.55))
        axis.pane.set_edgecolor((1, 1, 1, 0))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.03, 1.03), fontsize=6.3)
    fig.text(
        0.5,
        0.025,
        "Per-event baseline correction = own -5-0 s mean; feature z-score across event x time; PCA fit = 0-5 s; no manual alignment",
        ha="center",
        fontsize=5.8,
    )
    save_figure(fig, FIGURE_DIR / "sideview_betacitro_pca_pre5_baseline_post5_zscore_3d")

    (OUTPUT_DIR / "README.txt").write_text(
        "Side-view betacitro PCA trajectory with baseline correction and z-score. "
        "Each event was baseline-corrected by its own -5 to 0 s mean. Each feature "
        "was then z-scored across all event x time samples before event averaging. "
        "PCA was fit on the event-averaged 0 to 5 s stimulus trajectory and used "
        "to project the full -5 to +5 s trajectory. No post-PCA manual alignment "
        "was performed.\n",
        encoding="utf-8",
    )
    print(f"Used events: {len(used_events)}")
    print(
        "Explained variance PC1-PC3: "
        + ", ".join(f"{value:.4f}" for value in pca.explained_variance_ratio_)
    )
    print(f"Outputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
