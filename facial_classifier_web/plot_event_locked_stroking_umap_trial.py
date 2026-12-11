from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler


META_COLUMNS = {
    "video_id",
    "mouse_id",
    "trial_id",
    "frame_index",
    "time_s",
    "behavior",
    "label",
    "pcutoff",
    "valid_bodypart_count",
    "valid_bodypart_fraction",
}


def video_stem(value: object) -> str:
    return Path(str(value)).stem


def parse_mouse(video_id: str) -> str:
    match = re.search(r"(.+?)_(T\d+)$", str(video_id), flags=re.IGNORECASE)
    return match.group(1) if match else str(video_id)


def read_labels(path: Path) -> pd.DataFrame:
    return pd.read_excel(path) if path.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(path)


def load_stimulus_intervals(
    path: Path,
    allowed_videos: set[str],
    stimulus_behavior: str = "stroking",
) -> pd.DataFrame:
    labels = read_labels(path)
    behavior = str(stimulus_behavior).strip().lower()
    labels = labels.loc[labels["Behavior"].astype(str).str.strip().str.lower().eq(behavior)].copy()
    video_column = "Observation id" if "Observation id" in labels.columns else "Media file name"
    labels["video_id"] = labels[video_column].map(video_stem)
    labels = labels.loc[labels["video_id"].isin(allowed_videos)].copy()
    labels["start_s"] = pd.to_numeric(labels["Start (s)"], errors="coerce")
    labels["stop_s"] = (
        pd.to_numeric(labels["Stop (s)"], errors="coerce")
        if "Stop (s)" in labels.columns
        else np.nan
    )
    return labels.dropna(subset=["start_s"])


def load_immobility_intervals(path: Path, allowed_videos: set[str]) -> pd.DataFrame:
    labels = read_labels(path)
    behavior = labels["Behavior"].astype(str).str.strip().str.lower()
    labels = labels.loc[behavior.isin({"pleasure", "immobility", "immobile"})].copy()
    video_column = "Observation id" if "Observation id" in labels.columns else "Media file name"
    labels["video_id"] = labels[video_column].map(video_stem)
    labels = labels.loc[labels["video_id"].isin(allowed_videos)].copy()
    labels["start_s"] = pd.to_numeric(labels["Start (s)"], errors="coerce")
    labels["stop_s"] = pd.to_numeric(labels["Stop (s)"], errors="coerce")
    labels = labels.dropna(subset=["start_s", "stop_s"])
    return labels.loc[labels["stop_s"] > labels["start_s"]]


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [
        column
        for column in frame.columns
        if column not in META_COLUMNS and pd.api.types.is_numeric_dtype(frame[column])
    ]


def aggregate_interval(
    frame: pd.DataFrame,
    start_s: float,
    stop_s: float,
    bin_seconds: float,
    metrics: list[str],
) -> pd.DataFrame:
    segment = frame.loc[frame["time_s"].ge(start_s) & frame["time_s"].lt(stop_s)].copy()
    if segment.empty:
        return pd.DataFrame()
    segment["local_bin"] = np.floor((segment["time_s"] - start_s) / bin_seconds).astype(int)
    rows: list[dict[str, float]] = []
    for local_bin, block in segment.groupby("local_bin", sort=True):
        row: dict[str, float] = {
            "local_bin": int(local_bin),
            "center_s": float(start_s + (float(local_bin) + 0.5) * bin_seconds),
        }
        for metric in metrics:
            values = pd.to_numeric(block[metric], errors="coerce")
            row[f"{metric}_mean"] = float(values.mean()) if values.notna().any() else np.nan
            row[f"{metric}_std"] = float(values.std(ddof=1)) if values.notna().sum() >= 2 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def interpolate_feature_grid(
    table: pd.DataFrame,
    x_column: str,
    target: np.ndarray,
    features: list[str],
) -> np.ndarray:
    source_x = pd.to_numeric(table[x_column], errors="coerce").to_numpy(dtype=float)
    output = np.full((len(target), len(features)), np.nan, dtype=float)
    for index, feature in enumerate(features):
        values = pd.to_numeric(table[feature], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(source_x) & np.isfinite(values)
        if not valid.any():
            continue
        x = source_x[valid]
        y = values[valid]
        order = np.argsort(x)
        x, y = x[order], y[order]
        unique_x, unique_index = np.unique(x, return_index=True)
        y = y[unique_index]
        output[:, index] = (
            np.repeat(y[0], len(target))
            if len(unique_x) == 1
            else np.interp(target, unique_x, y)
        )
    return output


def build_event_grid(
    frame_csv: Path,
    label_path: Path,
    group: str,
    pre_seconds: float,
    response_points: int,
    stimulus_behavior: str = "stroking",
    response_seconds: float | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    frame = pd.read_csv(frame_csv, low_memory=False)
    frame["time_s"] = pd.to_numeric(frame["time_s"], errors="coerce")
    videos = set(frame["video_id"].dropna().astype(str).unique())
    stimulus_behavior = str(stimulus_behavior).strip().lower()
    intervals = load_stimulus_intervals(label_path, videos, stimulus_behavior)
    immobility_intervals = (
        load_immobility_intervals(label_path, videos)
        if stimulus_behavior == "stroking"
        else pd.DataFrame(columns=["video_id", "start_s", "stop_s"])
    )
    metrics = feature_columns(frame)
    features = [f"{metric}_{stat}" for metric in metrics for stat in ("mean", "std")]
    pre_target = np.linspace(-pre_seconds + 0.5, -0.5, int(round(pre_seconds)))
    response_target = np.linspace(0.0, 1.0, response_points)
    rows: list[dict[str, object]] = []

    for _, interval in intervals.iterrows():
        video_id = str(interval["video_id"])
        video = frame.loc[frame["video_id"].astype(str).eq(video_id)].copy()
        onset = float(interval["start_s"])
        annotated_stop = pd.to_numeric(pd.Series([interval.get("stop_s")]), errors="coerce").iloc[0]
        stop = (
            float(video["time_s"].max())
            if stimulus_behavior == "music" or not np.isfinite(annotated_stop)
            else float(annotated_stop)
        )
        if stimulus_behavior == "music" and response_seconds is not None:
            stop = min(stop, onset + float(response_seconds))
        if stop <= onset:
            continue
        video_immobility = immobility_intervals.loc[
            immobility_intervals["video_id"].astype(str).eq(video_id)
        ]
        pre = aggregate_interval(video, onset - pre_seconds, onset, 1.0, metrics)
        response = aggregate_interval(video, onset, stop, 2.0, metrics)
        if pre.empty or response.empty:
            continue
        pre["relative_s"] = pre["center_s"] - onset
        duration = stop - onset
        response["progress"] = ((response["center_s"] - onset) / duration).clip(0, 1)

        baseline_reference = pre[features].apply(pd.to_numeric, errors="coerce").mean()
        pre_corrected = pre[features].apply(pd.to_numeric, errors="coerce") - baseline_reference
        response_corrected = response[features].apply(pd.to_numeric, errors="coerce") - baseline_reference
        pre_work = pd.concat([pre[["relative_s"]].reset_index(drop=True), pre_corrected], axis=1)
        response_work = pd.concat([response[["progress"]].reset_index(drop=True), response_corrected], axis=1)
        pre_values = interpolate_feature_grid(pre_work, "relative_s", pre_target, features)
        response_values = interpolate_feature_grid(response_work, "progress", response_target, features)
        mouse_id = parse_mouse(video_id)

        for index, target in enumerate(pre_target):
            rows.append(
                {
                    "dataset_group": group,
                    "mouse_id": mouse_id,
                    "video_id": video_id,
                    "phase": "pre5",
                    "phase_progress": float((target + pre_seconds) / pre_seconds),
                    "timeline": float(target / pre_seconds),
                    "time_label": float(target),
                    "immobile_fraction": 0.0,
                    **{feature: pre_values[index, j] for j, feature in enumerate(features)},
                }
            )
        for index, target in enumerate(response_target):
            absolute_time = onset + float(target) * duration
            is_immobile = bool(
                (
                    video_immobility["start_s"].le(absolute_time)
                    & video_immobility["stop_s"].gt(absolute_time)
                ).any()
            )
            rows.append(
                {
                    "dataset_group": group,
                    "mouse_id": mouse_id,
                    "video_id": video_id,
                    "phase": "stroking",
                    "phase_progress": float(target),
                    "timeline": float(target),
                    "time_label": float(target),
                    "immobile_fraction": float(is_immobile),
                    **{feature: response_values[index, j] for j, feature in enumerate(features)},
                }
            )
    return pd.DataFrame(rows), features


def load_compatible_umap():
    from umap import UMAP
    import umap.distances as umap_distances
    import umap.umap_ as umap_module
    from sklearn.metrics import pairwise_distances
    from sklearn.utils.validation import check_array

    def compatible_check_array(*args, **kwargs):
        if "force_all_finite" in kwargs and "ensure_all_finite" not in kwargs:
            kwargs["ensure_all_finite"] = kwargs.pop("force_all_finite")
        return check_array(*args, **kwargs)

    def compatible_pairwise_distances(*args, **kwargs):
        if "force_all_finite" in kwargs and "ensure_all_finite" not in kwargs:
            kwargs["ensure_all_finite"] = kwargs.pop("force_all_finite")
        return pairwise_distances(*args, **kwargs)

    umap_module.check_array = compatible_check_array
    umap_module.pairwise_distances = compatible_pairwise_distances
    umap_distances.pairwise_distances = compatible_pairwise_distances
    return UMAP


def smooth(values: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    return np.column_stack(
        [gaussian_filter1d(values[:, index], sigma=sigma, mode="nearest") for index in range(values.shape[1])]
    )


def save_figure(fig: plt.Figure, output_stem: Path) -> None:
    fig.savefig(output_stem.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(output_stem.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(output_stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight", facecolor="white")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ctrl-frames", type=Path, required=True)
    parser.add_argument("--ctrl-labels", type=Path, required=True)
    parser.add_argument("--experimental-frames", type=Path, required=True)
    parser.add_argument("--experimental-labels", type=Path, required=True)
    parser.add_argument("--reference-features", type=Path, required=True)
    parser.add_argument("--reference-coordinates", type=Path, required=True)
    parser.add_argument("--experimental-name", default="Experimental")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pre-seconds", type=float, default=5.0)
    parser.add_argument("--response-points", type=int, default=41)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    ctrl, ctrl_features = build_event_grid(
        args.ctrl_frames, args.ctrl_labels, "CTRL", args.pre_seconds, args.response_points
    )
    experimental, experimental_features = build_event_grid(
        args.experimental_frames,
        args.experimental_labels,
        "Experimental",
        args.pre_seconds,
        args.response_points,
    )
    features = [feature for feature in ctrl_features if feature in experimental_features]
    combined = pd.concat([ctrl, experimental], ignore_index=True, sort=False)
    reference_features = pd.read_csv(args.reference_features)
    reference_coordinates = pd.read_csv(args.reference_coordinates)
    reference_columns = [f"{feature}_bc" for feature in features]
    missing_reference = [column for column in reference_columns if column not in reference_features]
    if missing_reference:
        raise ValueError(f"Reference UMAP is missing features: {missing_reference}")
    reference_values = reference_features[reference_columns].copy()
    new_values = combined[features].copy()
    new_values.columns = reference_columns
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    reference_scaled = scaler.fit_transform(imputer.fit_transform(reference_values))
    new_scaled = scaler.transform(imputer.transform(new_values))
    new_scaled = np.clip(new_scaled, -6, 6)
    reference_embedding = reference_coordinates[["UMAP1", "UMAP2", "UMAP3"]].to_numpy(dtype=float)
    projector = KNeighborsRegressor(n_neighbors=15, weights="distance", p=2)
    projector.fit(reference_scaled, reference_embedding)
    embedding = projector.predict(new_scaled)
    for index in range(3):
        combined[f"UMAP{index + 1}"] = embedding[:, index]

    dimensions = ["UMAP1", "UMAP2", "UMAP3"]
    aligned_parts = []
    for (_, video_id), video in combined.groupby(["dataset_group", "video_id"], sort=False):
        video = video.copy()
        center = video.loc[video["phase"].eq("pre5"), dimensions].mean().to_numpy(dtype=float)
        video[dimensions] = video[dimensions].to_numpy(dtype=float) - center
        aligned_parts.append(video)
    aligned = pd.concat(aligned_parts, ignore_index=True)
    aligned.to_csv(args.output_dir / "event_locked_umap_all_video_points.csv", index=False, encoding="utf-8-sig")

    trajectory_columns = [*dimensions, "immobile_fraction"]
    mouse_grid = aligned.groupby(
        ["dataset_group", "mouse_id", "phase", "phase_progress", "timeline"],
        as_index=False,
    )[trajectory_columns].mean()
    group_grid = mouse_grid.groupby(
        ["dataset_group", "phase", "phase_progress", "timeline"],
        as_index=False,
    )[trajectory_columns].mean()
    mouse_grid.to_csv(args.output_dir / "event_locked_umap_mouse_grid.csv", index=False, encoding="utf-8-sig")
    group_grid.to_csv(args.output_dir / "event_locked_umap_group_grid.csv", index=False, encoding="utf-8-sig")

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )
    colors = {"CTRL": "#2563EB", "Experimental": "#DC2626"}
    labels = {"CTRL": "CTRL", "Experimental": args.experimental_name}
    counts = mouse_grid.groupby("dataset_group")["mouse_id"].nunique().to_dict()
    fig = plt.figure(figsize=(10.2, 5.2))
    grid_spec = fig.add_gridspec(1, 2, width_ratios=[1.65, 1.0], wspace=0.12)
    ax3d = fig.add_subplot(grid_spec[0, 0], projection="3d")
    ax_time = fig.add_subplot(grid_spec[0, 1])

    for group in ["CTRL", "Experimental"]:
        color = colors[group]
        pre = group_grid.loc[
            group_grid["dataset_group"].eq(group) & group_grid["phase"].eq("pre5")
        ].sort_values("phase_progress")
        stroke = group_grid.loc[
            group_grid["dataset_group"].eq(group) & group_grid["phase"].eq("stroking")
        ].sort_values("phase_progress")
        pre_smooth = smooth(pre[dimensions].to_numpy(dtype=float), sigma=0.65)
        stroke_smooth = smooth(stroke[dimensions].to_numpy(dtype=float), sigma=1.15)
        full = np.vstack([pre_smooth, stroke_smooth])
        ax3d.plot(
            pre_smooth[:, 0], pre_smooth[:, 1], pre_smooth[:, 2],
            color="#94A3B8", linestyle="--", linewidth=2.0, alpha=0.9,
        )
        ax3d.plot(
            np.r_[pre_smooth[-1, 0], stroke_smooth[:, 0]],
            np.r_[pre_smooth[-1, 1], stroke_smooth[:, 1]],
            np.r_[pre_smooth[-1, 2], stroke_smooth[:, 2]],
            color=color, linewidth=3.0,
        )
        ax3d.scatter(
            pre_smooth[:, 0], pre_smooth[:, 1], pre_smooth[:, 2],
            facecolor="white", edgecolor=color, marker="D", s=34, linewidth=1.0, depthshade=False,
        )
        marker_rows = stroke_smooth[::5]
        ax3d.scatter(
            marker_rows[:, 0], marker_rows[:, 1], marker_rows[:, 2],
            facecolor=color, edgecolor="white", s=32, linewidth=0.6, depthshade=False,
        )
        ax3d.text(
            full[-1, 0], full[-1, 1], full[-1, 2],
            f"  {labels[group]}", color=color, fontsize=9, weight="bold",
        )

        mouse = mouse_grid.loc[mouse_grid["dataset_group"].eq(group)].copy()
        mouse["distance"] = np.sqrt(np.square(mouse[dimensions]).sum(axis=1))
        summary = mouse.groupby(["phase", "phase_progress", "timeline"])["distance"].agg(
            mean="mean", sem="sem"
        ).reset_index()
        pre_distance = summary.loc[summary["phase"].eq("pre5")].sort_values("phase_progress")
        stroke_distance = summary.loc[summary["phase"].eq("stroking")].sort_values("phase_progress")
        pre_x = pre_distance["timeline"].to_numpy(dtype=float)
        stroke_x = stroke_distance["timeline"].to_numpy(dtype=float)
        pre_mean = gaussian_filter1d(pre_distance["mean"].to_numpy(dtype=float), 0.65, mode="nearest")
        stroke_mean = gaussian_filter1d(stroke_distance["mean"].to_numpy(dtype=float), 1.15, mode="nearest")
        ax_time.plot(pre_x, pre_mean, color=color, linewidth=2.0, alpha=0.7)
        ax_time.plot(
            np.r_[pre_x[-1], stroke_x],
            np.r_[pre_mean[-1], stroke_mean],
            color=color, linewidth=2.6,
            label=f"{labels[group]} (n={counts.get(group, 0)} mice)",
        )
        ax_time.fill_between(
            pre_x,
            np.maximum(0, pre_mean - pre_distance["sem"].fillna(0).to_numpy(dtype=float)),
            pre_mean + pre_distance["sem"].fillna(0).to_numpy(dtype=float),
            color=color, alpha=0.10, linewidth=0,
        )
        ax_time.fill_between(
            stroke_x,
            np.maximum(0, stroke_mean - stroke_distance["sem"].fillna(0).to_numpy(dtype=float)),
            stroke_mean + stroke_distance["sem"].fillna(0).to_numpy(dtype=float),
            color=color, alpha=0.10, linewidth=0,
        )

    ax3d.scatter(0, 0, 0, s=55, facecolor="white", edgecolor="#111827", linewidth=1.1)
    ax3d.plot(
        [], [], [], color="#94A3B8", linestyle="--", marker="D",
        markerfacecolor="white", markeredgecolor="#64748B",
        label="Pre-stroking baseline (−5 to 0 s)",
    )
    ax3d.plot([], [], [], color="#64748B", linewidth=3.0, label="Stroking trajectory")
    ax3d.set_xlabel("UMAP 1")
    ax3d.set_ylabel("UMAP 2")
    ax3d.set_zlabel("UMAP 3")
    ax3d.set_title("a  Event-locked UMAP trajectory", loc="left", weight="bold")
    ax3d.view_init(elev=23, azim=-58)
    ax3d.grid(True, alpha=0.14)
    ax3d.legend(loc="upper left", fontsize=7)

    ax_time.axvline(0, color="#111827", linestyle=":", linewidth=1.0)
    ax_time.set_xlim(-1.02, 1.02)
    ax_time.set_xticks([-1, 0, 1], ["−5 s", "stroking onset", "stroking end"])
    ax_time.set_xlabel("Event-locked time")
    ax_time.set_ylabel("Distance from pre-stroking baseline")
    ax_time.set_title("b  Facial-state displacement", loc="left", weight="bold")
    ax_time.legend(loc="upper left")
    ax_time.grid(axis="y", alpha=0.18)
    fig.suptitle(
        f"Five-second pre-stroking baseline to the full stroking period: CTRL vs {args.experimental_name}",
        fontsize=12,
        y=0.99,
    )
    fig.text(
        0.01,
        0.012,
        "Each video: −5 to 0 s baseline, followed by the complete stroking event normalized from onset to end; "
        "video → mouse → group averaging.",
        fontsize=7,
        color="#475569",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.96))
    save_figure(fig, args.output_dir / "event_locked_pre5_to_full_stroking_umap")
    plt.close(fig)

    method = {
        "pre_stroking_baseline": f"{args.pre_seconds:g} seconds immediately before stroking onset",
        "pre_bins": "1 second",
        "stroking_bins": "2 seconds, interpolated to equal normalized progress per video",
        "feature_correction": "subtract each video's pre-stroking feature centroid",
        "embedding": (
            "event-locked features projected into the saved CTRL UMAP coordinate system "
            "by local distance-weighted interpolation of reference UMAP points"
        ),
        "display_alignment": "subtract each video's pre-stroking UMAP centroid",
        "averaging": "video -> mouse -> group; equal mouse weight",
        "display_smoothing": "Gaussian smoothing of group mean paths only; source points unchanged",
        "inference": "exploratory visualization; not a significance test",
    }
    (args.output_dir / "event_locked_umap_method.json").write_text(
        json.dumps(method, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
