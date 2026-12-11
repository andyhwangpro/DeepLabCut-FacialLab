#!/usr/bin/env python
from __future__ import annotations

"""Side-view stimulus PCA trajectory using per-event -5..0 s baselines.

Input:
  --csv-dir: directory containing side-view DeepLabCut CSV files
  --label-file: BORIS-exported Excel/CSV label table
  --output-dir: directory to write coordinates, model, and figures

Workflow:
  1. Read side-view DLC coordinates.
  2. Compute normalized facial geometry metrics.
  3. Extract -5 to +5 s around each labelled stimulus event.
  4. Baseline-correct every event by its own -5 to 0 s mean.
  5. Average events, fit PCA on the 0 to 5 s stimulus segment, and plot
     the full -5 to +5 s trajectory without any post-PCA manual alignment.
"""

import argparse
from pathlib import Path
import math
import re

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer


PROJECT_DIR = Path("data/sideview_project")
CSV_DIR = PROJECT_DIR / "analyze_outputs"
LABEL_FILE = PROJECT_DIR / "labels.xlsx"
OUTPUT_DIR = Path("outputs/sideview_pca_trajectory")
DEFAULT_EVENT_BEHAVIOR = "betacitro"

FPS = 30.0
PCUTOFF = 0.50
MAX_INTERP_GAP_FRAMES = 5
SMOOTH_WINDOW_FRAMES = 5
TIME_STEP_S = 1.0
BASELINE_WINDOW = (-5.0, 0.0)
STIM_WINDOW = (0.0, 5.0)
EPSILON = 1e-12

CANONICAL_TO_DLC = {
    "S_nose_tip": "S_nose_tip_R",
    "S_nose_top": "S_nose_top_R",
    "S_nose_bottom": "S_nose_base_R",
    "S_pad_top_R": "S_pad_top_R",
    "S_pad_side_R": "S_pad_side_R",
    "S_pad_center": "S_pad_center_R",
    "S_eye_front_R": "S_eye_front_R",
    "S_eye_top_R": "S_eye_top_R",
    "S_eye_back_R": "S_eye_back_R",
    "S_eye_bottom_R": "S_eye_bottom_R",
    "S_pupil_front": "S_pupil_front_R",
    "S_pupil_top": "S_pupil_top_R",
    "S_pupil_back": "S_pupil_back_R",
    "S_pupil_bottom": "S_pupil_bottom_R",
    "S_ear_base_R": "S_ear_base_R",
    "S_ear_tip_R": "S_ear_tip_R",
    "S_ear_outer_R": "S_ear_outer_edge_R",
    "S_ear_inner_R": "S_ear_inner_edge_R",
}

SIDE_FEATURES = [
    "S_eye_width",
    "S_eye_height",
    "S_eye_area",
    "S_eye_ratio",
    "S_ear_height",
    "S_ear_width",
    "S_ear_area",
    "S_ear_angle",
    "S_ear_position",
    "S_pad_area",
    "S_pad_depth",
    "S_pad_center_speed",
    "S_nose_length",
    "S_nose_angle",
    "S_nose_pad_area",
    "S_pupil_length",
    "S_pupil_width",
    "S_pupil_ratio",
    "S_pupil_area",
    "S_head_axis_angle",
]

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


def normalize_name(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def video_name_from_csv(path: Path) -> str:
    return re.split(r"DLC_", path.stem, maxsplit=1)[0]


def mouse_id_from_name(value: str) -> str:
    match = re.search(r"(M\d+)", str(value), flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"Could not parse mouse id from {value}")
    return match.group(1).upper()


def interpolate_short_internal_gaps(series: pd.Series, max_gap: int) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").astype(float)
    if max_gap <= 0 or not values.isna().any():
        return values
    candidate = values.interpolate(method="linear", limit_area="inside")
    missing = values.isna().to_numpy()
    start = 0
    n = len(values)
    while start < n:
        if not missing[start]:
            start += 1
            continue
        stop = start
        while stop < n and missing[stop]:
            stop += 1
        if start == 0 or stop == n or (stop - start) > max_gap:
            candidate.iloc[start:stop] = np.nan
        start = stop
    return candidate


def read_side_coords(csv_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(csv_path, header=[0, 1, 2], low_memory=False)
    first_col = raw.columns[0]
    frame = pd.to_numeric(raw[first_col], errors="coerce")
    if frame.isna().all():
        frame = pd.Series(np.arange(len(raw)), index=raw.index, dtype=int)
    else:
        frame = frame.fillna(pd.Series(np.arange(len(raw)), index=raw.index)).astype(int)

    lookup: dict[tuple[str, str], object] = {}
    for col in raw.columns:
        bodypart = normalize_name(col[1])
        coord = str(col[2]).strip().lower()
        if coord in {"x", "y", "likelihood"}:
            lookup[(bodypart, coord)] = col

    coords = pd.DataFrame({"frame": frame.to_numpy(), "time_s": frame.to_numpy() / FPS})
    for canonical, dlc_name in CANONICAL_TO_DLC.items():
        key = normalize_name(dlc_name)
        if not all((key, coord) in lookup for coord in ("x", "y", "likelihood")):
            coords[f"{canonical}_x"] = np.nan
            coords[f"{canonical}_y"] = np.nan
            coords[f"{canonical}_likelihood"] = np.nan
            continue
        x = pd.to_numeric(raw[lookup[(key, "x")]], errors="coerce")
        y = pd.to_numeric(raw[lookup[(key, "y")]], errors="coerce")
        likelihood = pd.to_numeric(raw[lookup[(key, "likelihood")]], errors="coerce")
        valid = likelihood.ge(PCUTOFF) & x.notna() & y.notna()
        coords[f"{canonical}_x"] = interpolate_short_internal_gaps(
            x.where(valid), MAX_INTERP_GAP_FRAMES
        )
        coords[f"{canonical}_y"] = interpolate_short_internal_gaps(
            y.where(valid), MAX_INTERP_GAP_FRAMES
        )
        coords[f"{canonical}_likelihood"] = likelihood
    return coords


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denom = pd.to_numeric(denominator, errors="coerce").where(lambda x: np.abs(x) > EPSILON)
    return pd.to_numeric(numerator, errors="coerce") / denom


def distance(coords: pd.DataFrame, p1: str, p2: str) -> pd.Series:
    return np.hypot(
        coords[f"{p1}_x"] - coords[f"{p2}_x"],
        coords[f"{p1}_y"] - coords[f"{p2}_y"],
    )


def triangle_area(coords: pd.DataFrame, p1: str, p2: str, p3: str) -> pd.Series:
    x1, y1 = coords[f"{p1}_x"], coords[f"{p1}_y"]
    x2, y2 = coords[f"{p2}_x"], coords[f"{p2}_y"]
    x3, y3 = coords[f"{p3}_x"], coords[f"{p3}_y"]
    return 0.5 * np.abs(x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))


def perpendicular_distance(coords: pd.DataFrame, point: str, line_p1: str, line_p2: str) -> pd.Series:
    px, py = coords[f"{point}_x"], coords[f"{point}_y"]
    x1, y1 = coords[f"{line_p1}_x"], coords[f"{line_p1}_y"]
    x2, y2 = coords[f"{line_p2}_x"], coords[f"{line_p2}_y"]
    numerator = np.abs((y2 - y1) * px - (x2 - x1) * py + x2 * y1 - y2 * x1)
    denominator = np.hypot(y2 - y1, x2 - x1)
    return safe_divide(pd.Series(numerator, index=coords.index), pd.Series(denominator, index=coords.index))


def orientation_angle(coords: pd.DataFrame, p1: str, p2: str) -> pd.Series:
    return pd.Series(
        np.degrees(
            np.arctan2(
                coords[f"{p2}_y"] - coords[f"{p1}_y"],
                coords[f"{p2}_x"] - coords[f"{p1}_x"],
            )
        ),
        index=coords.index,
    )


def vector_angle(v1x: pd.Series, v1y: pd.Series, v2x: pd.Series, v2y: pd.Series) -> pd.Series:
    dot = v1x * v2x + v1y * v2y
    norm = np.hypot(v1x, v1y) * np.hypot(v2x, v2y)
    cosine = safe_divide(dot, pd.Series(norm, index=v1x.index)).clip(-1.0, 1.0)
    return pd.Series(np.degrees(np.arccos(cosine)), index=v1x.index)


def calculate_side_metrics(coords: pd.DataFrame) -> pd.DataFrame:
    metrics = pd.DataFrame(index=coords.index)
    side_head_length = distance(coords, "S_nose_tip", "S_ear_base_R").where(lambda x: x > EPSILON)
    side_head_area = side_head_length**2

    eye_width_px = distance(coords, "S_eye_front_R", "S_eye_back_R")
    eye_height_px = distance(coords, "S_eye_top_R", "S_eye_bottom_R")
    metrics["S_eye_width"] = safe_divide(eye_width_px, side_head_length)
    metrics["S_eye_height"] = safe_divide(eye_height_px, side_head_length)
    metrics["S_eye_area"] = safe_divide((math.pi / 4.0) * eye_width_px * eye_height_px, side_head_area)
    metrics["S_eye_ratio"] = safe_divide(eye_height_px, eye_width_px)

    ear_height_px = distance(coords, "S_ear_base_R", "S_ear_tip_R")
    ear_width_px = distance(coords, "S_ear_outer_R", "S_ear_inner_R")
    metrics["S_ear_height"] = safe_divide(ear_height_px, side_head_length)
    metrics["S_ear_width"] = safe_divide(ear_width_px, side_head_length)
    metrics["S_ear_area"] = safe_divide((math.pi / 4.0) * ear_height_px * ear_width_px, side_head_area)
    ear_vx = coords["S_ear_tip_R_x"] - coords["S_ear_base_R_x"]
    ear_vy = coords["S_ear_tip_R_y"] - coords["S_ear_base_R_y"]
    nose_vx = coords["S_nose_tip_x"] - coords["S_nose_bottom_x"]
    nose_vy = coords["S_nose_tip_y"] - coords["S_nose_bottom_y"]
    metrics["S_ear_angle"] = vector_angle(ear_vx, ear_vy, nose_vx, nose_vy)
    metrics["S_ear_position"] = safe_divide(
        perpendicular_distance(coords, "S_ear_tip_R", "S_nose_tip", "S_ear_base_R"),
        side_head_length,
    )

    metrics["S_pad_area"] = safe_divide(
        triangle_area(coords, "S_pad_top_R", "S_pad_side_R", "S_pad_center"),
        side_head_area,
    )
    metrics["S_pad_depth"] = safe_divide(
        perpendicular_distance(coords, "S_pad_center", "S_nose_tip", "S_ear_base_R"),
        side_head_length,
    )
    pad_displacement = np.hypot(coords["S_pad_center_x"].diff(), coords["S_pad_center_y"].diff())
    metrics["S_pad_center_speed"] = safe_divide(
        pd.Series(pad_displacement, index=coords.index) * FPS,
        side_head_length,
    )

    metrics["S_nose_length"] = safe_divide(distance(coords, "S_nose_top", "S_nose_tip"), side_head_length)
    metrics["S_nose_angle"] = orientation_angle(coords, "S_nose_bottom", "S_nose_tip")
    metrics["S_nose_pad_area"] = safe_divide(
        triangle_area(coords, "S_nose_bottom", "S_pad_top_R", "S_pad_side_R"),
        side_head_area,
    )

    pupil_length_px = distance(coords, "S_pupil_top", "S_pupil_bottom")
    pupil_width_px = distance(coords, "S_pupil_front", "S_pupil_back")
    metrics["S_pupil_length"] = safe_divide(pupil_length_px, side_head_length)
    metrics["S_pupil_width"] = safe_divide(pupil_width_px, side_head_length)
    metrics["S_pupil_ratio"] = safe_divide(pupil_length_px, pupil_width_px)
    metrics["S_pupil_area"] = safe_divide((math.pi / 4.0) * pupil_length_px * pupil_width_px, side_head_area)
    metrics["S_head_axis_angle"] = orientation_angle(coords, "S_nose_tip", "S_ear_base_R")

    return metrics.rolling(SMOOTH_WINDOW_FRAMES, center=True, min_periods=1).mean()


def read_events(
    label_file: Path = LABEL_FILE,
    behavior_name: str = DEFAULT_EVENT_BEHAVIOR,
) -> pd.DataFrame:
    if label_file.suffix.lower() in {".xlsx", ".xls"}:
        labels = pd.read_excel(label_file, sheet_name=0)
    else:
        labels = pd.read_csv(label_file)
    events = labels.loc[
        labels["Behavior"].astype(str).str.strip().str.lower().eq(behavior_name.strip().lower())
    ].copy()
    events["video_name"] = events["Observation id"].map(lambda value: Path(str(value)).stem)
    events["mouse_id"] = events["video_name"].map(mouse_id_from_name)
    events["event_time_s"] = pd.to_numeric(events["Start (s)"], errors="coerce")
    events = events.loc[events["event_time_s"].notna()].copy()
    events["event_id"] = [
        f"{row.video_name}_event{i:02d}_{row.event_time_s:.3f}s"
        for i, row in enumerate(events.itertuples(index=False), 1)
    ]
    return events[["event_id", "video_name", "mouse_id", "event_time_s"]].reset_index(drop=True)


def sample_event_trajectory(
    metrics: pd.DataFrame,
    absolute_time: np.ndarray,
    event_time_s: float,
    relative_time: np.ndarray,
) -> np.ndarray:
    out = np.full((len(relative_time), len(SIDE_FEATURES)), np.nan, dtype=float)
    target_time = event_time_s + relative_time
    for j, feature in enumerate(SIDE_FEATURES):
        values = pd.to_numeric(metrics[feature], errors="coerce").to_numpy(float)
        good = np.isfinite(values)
        if good.sum() < 2:
            continue
        out[:, j] = np.interp(target_time, absolute_time[good], values[good], left=np.nan, right=np.nan)
    return out


def make_timeline_axis(fig: plt.Figure) -> None:
    timeline_ax = fig.add_axes([0.16, 0.79, 0.72, 0.11])
    timeline_ax.plot([-5.0, 0.0], [0, 0], color="#777777", lw=1.4, ls="--")
    timeline_ax.plot([0.0, 5.0], [0, 0], color="#222222", lw=1.5)
    timeline_ax.scatter(-5.0, 0, s=26, marker="o", color="#777777", zorder=3)
    timeline_ax.scatter(0.0, 0, s=34, marker="o", facecolor="white", edgecolor="#222222", linewidth=0.8, zorder=4)
    timeline_ax.scatter(2.0, 0, s=28, marker="s", color="#777777", zorder=4)
    timeline_ax.scatter(5.0, 0, s=31, marker="^", color="#222222", zorder=4)
    timeline_ax.text(-2.5, 0.30, "baseline window", ha="center", va="bottom", fontsize=7)
    timeline_ax.text(2.5, 0.30, "stimulation window", ha="center", va="bottom", fontsize=7)
    timeline_ax.text(0.0, 0.55, "stimulus onset", ha="center", va="bottom", fontsize=7)
    for x, label in [(-5.0, "−5 s"), (0.0, "0 s"), (2.0, "2 s"), (5.0, "5 s")]:
        timeline_ax.text(x, -0.32, label, ha="center", va="top", fontsize=7)
    timeline_ax.set(xlim=(-5.5, 5.5), ylim=(-0.68, 0.80))
    timeline_ax.axis("off")


def save_figure(fig: plt.Figure, base: Path) -> None:
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-dir", type=Path, default=CSV_DIR, help="Directory of side-view DLC CSV files.")
    parser.add_argument("--label-file", type=Path, default=LABEL_FILE, help="BORIS label file (.xlsx or .csv).")
    parser.add_argument("--behavior", type=str, default=DEFAULT_EVENT_BEHAVIOR, help="Stimulus event name in BORIS Behavior column.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Output directory for PCA coordinates and figures.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    global CSV_DIR, LABEL_FILE, OUTPUT_DIR
    CSV_DIR = args.csv_dir.resolve()
    LABEL_FILE = args.label_file.resolve()
    OUTPUT_DIR = args.output_dir.resolve()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure_dir = OUTPUT_DIR / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    events = read_events(LABEL_FILE, args.behavior)
    relative_time = np.round(np.arange(-5.0, 5.0 + 1e-9, TIME_STEP_S), 10)
    baseline_mask = (relative_time >= BASELINE_WINDOW[0] - 1e-9) & (relative_time < BASELINE_WINDOW[1] - 1e-9)
    stim_mask = (relative_time >= STIM_WINDOW[0] - 1e-9) & (relative_time <= STIM_WINDOW[1] + 1e-9)

    video_cache: dict[str, tuple[pd.DataFrame, np.ndarray]] = {}
    trajectories = []
    used_event_rows = []
    qc_rows = []
    for csv_path in sorted(CSV_DIR.glob("*.csv")):
        video_name = video_name_from_csv(csv_path)
        if video_name not in set(events["video_name"]):
            continue
        coords = read_side_coords(csv_path)
        metrics = calculate_side_metrics(coords)
        video_cache[video_name] = (metrics, coords["time_s"].to_numpy(float))

    for event in events.itertuples(index=False):
        if event.video_name not in video_cache:
            qc_rows.append(
                {
                    "event_id": event.event_id,
                    "video_name": event.video_name,
                    "mouse_id": event.mouse_id,
                    "event_time_s": event.event_time_s,
                    "used": False,
                    "reason": "missing DLC csv",
                }
            )
            continue
        metrics, absolute_time = video_cache[event.video_name]
        if event.event_time_s - 5.0 < absolute_time.min() or event.event_time_s + 5.0 > absolute_time.max():
            qc_rows.append(
                {
                    "event_id": event.event_id,
                    "video_name": event.video_name,
                    "mouse_id": event.mouse_id,
                    "event_time_s": event.event_time_s,
                    "used": False,
                    "reason": "event too close to video edge",
                }
            )
            continue
        raw_traj = sample_event_trajectory(metrics, absolute_time, event.event_time_s, relative_time)
        baseline_mean = np.nanmean(raw_traj[baseline_mask], axis=0)
        corrected = raw_traj - baseline_mean
        valid_feature_fraction = np.isfinite(corrected).mean(axis=0)
        trajectories.append(corrected)
        used_event_rows.append(event._asdict())
        qc_rows.append(
            {
                "event_id": event.event_id,
                "video_name": event.video_name,
                "mouse_id": event.mouse_id,
                "event_time_s": event.event_time_s,
                "used": True,
                "reason": "",
                "min_feature_valid_fraction": float(np.nanmin(valid_feature_fraction)),
                "mean_feature_valid_fraction": float(np.nanmean(valid_feature_fraction)),
            }
        )

    if not trajectories:
        raise RuntimeError("No valid betacitro event trajectories were extracted.")

    trajectory_array = np.stack(trajectories)
    mean_trajectory = np.nanmean(trajectory_array, axis=0)
    fit_matrix_full = mean_trajectory[stim_mask]
    feature_keep_mask = np.isfinite(fit_matrix_full).any(axis=0)
    selected_features = [
        feature for feature, keep in zip(SIDE_FEATURES, feature_keep_mask) if keep
    ]
    if len(selected_features) < 3:
        raise RuntimeError(
            "Fewer than three usable features remain after dropping all-NaN features."
        )
    fit_matrix = fit_matrix_full[:, feature_keep_mask]
    mean_trajectory_for_pca = mean_trajectory[:, feature_keep_mask]
    imputer = SimpleImputer(strategy="median")
    fit_matrix = imputer.fit_transform(fit_matrix)
    pca = PCA(n_components=3, random_state=42).fit(fit_matrix)
    projected = pca.transform(imputer.transform(mean_trajectory_for_pca))

    onset_index = int(np.argmin(np.abs(relative_time - 0.0)))
    two_index = int(np.argmin(np.abs(relative_time - 2.0)))
    final_index = int(np.argmin(np.abs(relative_time - 5.0)))

    coordinate_table = pd.DataFrame(
        {
            "time_s": relative_time,
            "PC1": projected[:, 0],
            "PC2": projected[:, 1],
            "PC3": projected[:, 2],
            "segment": np.where(relative_time < 0, "baseline", "stimulation"),
        }
    )
    coordinate_table.to_csv(OUTPUT_DIR / "pca_trajectory_coordinates.csv", index=False)
    pd.DataFrame(qc_rows).to_csv(OUTPUT_DIR / "event_trajectory_qc.csv", index=False)
    used_events = pd.DataFrame(used_event_rows)
    used_events.to_csv(OUTPUT_DIR / "events_used.csv", index=False)
    pd.DataFrame(
        pca.components_.T, index=selected_features, columns=["PC1", "PC2", "PC3"]
    ).reset_index(names="feature").to_csv(OUTPUT_DIR / "pca_loadings.csv", index=False)
    pd.DataFrame(
        {
            "component": ["PC1", "PC2", "PC3"],
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "cumulative_explained_variance": np.cumsum(pca.explained_variance_ratio_),
        }
    ).to_csv(OUTPUT_DIR / "pca_explained_variance.csv", index=False)
    np.savez_compressed(
        OUTPUT_DIR / "event_trajectories_pre5_baseline_corrected.npz",
        trajectories=trajectory_array.astype(np.float32),
        time_s=relative_time,
        feature_names=np.asarray(SIDE_FEATURES),
        pca_feature_names=np.asarray(selected_features),
        event_id=used_events["event_id"].to_numpy(str),
        mouse_id=used_events["mouse_id"].to_numpy(str),
    )
    joblib.dump(
        {
            "pca": pca,
            "imputer": imputer,
            "fit_window_s": STIM_WINDOW,
            "baseline_window_s": BASELINE_WINDOW,
            "manual_pca_alignment": False,
            "selected_features": selected_features,
        },
        OUTPUT_DIR / "pca_model.joblib",
    )

    fig = plt.figure(figsize=(4.9, 4.9))
    fig.suptitle(
        "Side-view beta-citronellol facial-state trajectory",
        y=0.985,
        fontsize=11,
    )
    make_timeline_axis(fig)
    ax = fig.add_axes([0.07, 0.08, 0.86, 0.66], projection="3d")
    baseline = relative_time < 0
    stimulation = relative_time >= 0
    color = "#7E5AA6"
    ax.plot(
        projected[baseline, 0],
        projected[baseline, 1],
        projected[baseline, 2],
        color=color,
        lw=1.2,
        ls="--",
        alpha=0.48,
    )
    ax.plot(
        projected[stimulation, 0],
        projected[stimulation, 1],
        projected[stimulation, 2],
        color=color,
        lw=2.2,
    )
    ax.scatter(*projected[onset_index], marker="o", s=42, facecolor="white", edgecolor="#222222", linewidth=0.9, depthshade=False, zorder=6)
    ax.scatter(*projected[two_index], marker="s", s=38, color="#777777", edgecolor="white", linewidth=0.5, depthshade=False, zorder=6)
    ax.scatter(*projected[final_index], marker="^", s=44, color="#222222", edgecolor="white", linewidth=0.5, depthshade=False, zorder=6)
    ax.set(xlabel="PC1", ylabel="PC2", zlabel="")
    fig.text(0.955, 0.43, "PC3", rotation=90, va="center", ha="center")
    ax.view_init(elev=15, azim=-67)
    ax.set_box_aspect((1.08, 1.08, 0.92))
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(nbins=4))
        axis.pane.set_facecolor((0.97, 0.97, 0.97, 0.55))
        axis.pane.set_edgecolor((1, 1, 1, 0))

    handles = [
        Line2D([0], [0], color=color, lw=1.5, ls="--", alpha=0.60, label="Baseline (−5–0 s)"),
        Line2D([0], [0], color=color, lw=2.2, label="Betacitro (0–5 s)"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor="#222222", markersize=5.4, label="Onset (0 s)"),
        Line2D([0], [0], marker="s", linestyle="none", color="#777777", markersize=5.0, label="2 s"),
        Line2D([0], [0], marker="^", linestyle="none", color="#222222", markersize=5.2, label="End (5 s)"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.03, 1.03), fontsize=6.4)
    fig.text(
        0.5,
        0.025,
        "Per-event baseline correction = own −5–0 s mean; PCA fit = 0–5 s; no post-PCA manual alignment",
        ha="center",
        fontsize=6.5,
    )
    save_figure(fig, figure_dir / "sideview_betacitro_pca_pre5_baseline_post5")

    (OUTPUT_DIR / "README.txt").write_text(
        "Side-view betacitro PCA trajectory. Each event was extracted from -5 to +5 s "
        "around the labelled POINT event. Facial features were baseline-corrected by "
        "subtracting that event's own -5 to 0 s mean. The PCA was fit on the event-"
        "averaged 0 to 5 s stimulus trajectory and then used to transform the full "
        "-5 to +5 s trajectory. No post-PCA manual onset or baseline alignment was "
        "performed.\n",
        encoding="utf-8",
    )
    print(f"Used events: {len(trajectories)} / {len(events)}")
    print(f"Explained variance PC1-PC3: {pca.explained_variance_ratio_.sum():.6f}")
    print(f"Outputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
