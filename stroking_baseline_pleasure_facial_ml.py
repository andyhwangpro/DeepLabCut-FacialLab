from __future__ import annotations

import argparse
import math
import re
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# ---------------------------------------------------------------------------
# User-editable defaults
# ---------------------------------------------------------------------------

INPUT_DIR = str(Path.cwd())
OUTPUT_DIR_NAME = "facial_ml_outputs"
DEFAULT_LABEL_FILE = "stroking label.xlsx"
CONTROL_SUBJECT_PATTERN = r"(?i)^ctrl_|^control_"

LIKELIHOOD_THRESHOLD = 0.60
DEFAULT_FPS = 30.0
BIN_SECONDS = 2.0
MIN_VALID_FRACTION = 0.50
N_PERMUTATIONS = 500
RANDOM_STATE = 42
EPSILON = 1e-9
USE_RAW_FEATURES = False

BEHAVIORS = {"baseline": 0, "pleasure": 1}

BODY_PART_ALIASES = {
    "pupil_front": ["pupil_front", "pupil_fron"],
    "eye_bottom": ["eye_bottom", "eye_bottum"],
}

REQUIRED_BODY_PARTS = [
    "nose_tip",
    "nose_top",
    "nose_base",
    "pad_top",
    "pad_side",
    "pad_center",
    "eye_front",
    "eye_top",
    "eye_back",
    "eye_bottom",
    "ear_tip",
    "ear_base",
    "ear_outer_edge",
    "ear_inner_edge",
    "lower_lip",
    "chin_mid",
    "chin_tip",
    "pupil_front",
    "pupil_back",
    "pupil_top",
    "pupil_bottom",
]

METRICS = [
    "eye_width",
    "eye_height",
    "eye_area",
    "eye_ratio",
    "ear_height",
    "ear_width",
    "ear_area",
    "ear_angle",
    "ear_position",
    "pad_area",
    "pad_depth",
    "pad_center_speed",
    "nose_length",
    "nose_angle",
    "nose_pad_area",
    "mouth_chin_angle",
    "pupil_length",
    "pupil_width",
    "pupil_ratio",
    "pupil_area",
]

META_COLUMNS = [
    "video_id",
    "mouse_id",
    "trial_id",
    "behavior",
    "label",
    "bin_start_s",
    "bin_stop_s",
    "behavior_event_id",
    "behavior_event_index",
    "event_start_s",
    "event_stop_s",
    "time_from_event_onset_s",
    "event_progress",
    "valid_fraction",
    "n_frames",
    "n_valid_frames",
]


def normalize_name(value: object) -> str:
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    text = re.sub(r"[^a-z0-9_]+", "_", text)
    return re.sub(r"_+", "_", text).strip("_")


def video_stem(value: object) -> str:
    text = str(value)
    name = Path(text).name if text else ""
    stem = Path(name).stem
    return stem


def dlc_video_stem(csv_path: Path) -> str:
    stem = csv_path.stem
    return re.split(r"DLC_", stem, maxsplit=1)[0]


def parse_mouse_trial(subject: object) -> tuple[str, str]:
    text = str(subject)
    match = re.search(r"(.+?)_(T\d+)", text, flags=re.IGNORECASE)
    if match:
        return match.group(1), match.group(2)
    warnings.warn(f"Could not parse mouse/trial from Subject={text!r}; using Subject as mouse_id.")
    return text, ""


def safe_divide(a: pd.Series | np.ndarray, b: pd.Series | np.ndarray) -> pd.Series:
    return pd.Series(a) / (pd.Series(b).replace(0, np.nan) + EPSILON)


def distance(coords: pd.DataFrame, p1: str, p2: str) -> pd.Series:
    return np.sqrt((coords[f"{p1}_x"] - coords[f"{p2}_x"]) ** 2 + (coords[f"{p1}_y"] - coords[f"{p2}_y"]) ** 2)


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
    denominator = np.sqrt((y2 - y1) ** 2 + (x2 - x1) ** 2)
    return safe_divide(numerator, denominator)


def vector_angle_degrees(v1x: pd.Series, v1y: pd.Series, v2x: pd.Series, v2y: pd.Series) -> pd.Series:
    dot = v1x * v2x + v1y * v2y
    norm1 = np.sqrt(v1x**2 + v1y**2)
    norm2 = np.sqrt(v2x**2 + v2y**2)
    cosang = dot / (norm1 * norm2 + EPSILON)
    return pd.Series(np.degrees(np.arccos(np.clip(cosang, -1, 1))))


def orientation_angle_degrees(coords: pd.DataFrame, p1: str, p2: str) -> pd.Series:
    return np.degrees(np.arctan2(coords[f"{p2}_y"] - coords[f"{p1}_y"], coords[f"{p2}_x"] - coords[f"{p1}_x"]))


def aliases_for(bodypart: str) -> list[str]:
    return [bodypart, *BODY_PART_ALIASES.get(bodypart, [])]


def read_annotation_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path, sheet_name=0)
    return pd.read_csv(path, low_memory=False)


def read_boris_annotations(
    path: Path,
    subject_pattern: str = CONTROL_SUBJECT_PATTERN,
    response_behavior: str = "pleasure",
    analysis_mode: str = "stroking",
) -> pd.DataFrame:
    df = read_annotation_table(path)
    analysis_mode = normalize_name(analysis_mode)
    required = ["Behavior", "Start (s)", "Subject"]
    if analysis_mode != "music":
        required.append("Stop (s)")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"BORIS file is missing required columns: {missing}")
    df["behavior_norm"] = df["Behavior"].map(lambda x: normalize_name(x))
    response_behavior = normalize_name(response_behavior)
    allowed_behaviors = {response_behavior} if analysis_mode == "music" else {"baseline", response_behavior}
    df = df.loc[df["behavior_norm"].isin(allowed_behaviors)].copy()
    if subject_pattern:
        mask = df["Subject"].astype(str).str.contains(subject_pattern, regex=True, na=False)
        dropped = int((~mask).sum())
        if dropped:
            print(f"Training-label filter: dropped {dropped} non-control annotation rows from {path.name}.")
        df = df.loc[mask].copy()
    if df.empty:
        expected = response_behavior if analysis_mode == "music" else f"baseline/{response_behavior}"
        raise ValueError(f"No {expected} rows found in BORIS annotations.")
    if "Observation id" in df.columns:
        df["video_id"] = df["Observation id"].map(video_stem)
    elif "Media file name" in df.columns:
        df["video_id"] = df["Media file name"].map(video_stem)
    else:
        raise ValueError("BORIS file lacks Observation id and Media file name.")
    if df["video_id"].eq("").any() and "Media file name" in df.columns:
        df.loc[df["video_id"].eq(""), "video_id"] = df.loc[df["video_id"].eq(""), "Media file name"].map(video_stem)
    parsed = df["Subject"].map(parse_mouse_trial)
    df["mouse_id"] = [x[0] for x in parsed]
    df["trial_id"] = [x[1] for x in parsed]
    df["start_s"] = pd.to_numeric(df["Start (s)"], errors="coerce")
    df["stop_s"] = (
        pd.to_numeric(df["Stop (s)"], errors="coerce")
        if "Stop (s)" in df.columns
        else np.nan
    )
    if "FPS (frame/s)" in df.columns:
        df["fps"] = pd.to_numeric(df["FPS (frame/s)"], errors="coerce")
    else:
        df["fps"] = np.nan
    df = df.dropna(subset=["video_id", "start_s"])
    if analysis_mode != "music":
        df = df.dropna(subset=["stop_s"])
        df = df.loc[df["stop_s"] > df["start_s"]].copy()
    return df


def music_intervals_for_video(
    onset_rows: pd.DataFrame,
    video_duration_s: float,
    baseline_seconds: float,
    music_response_seconds: float | None = None,
) -> pd.DataFrame:
    """Convert one BORIS music-onset point into baseline and music intervals.

    ``music_response_seconds=None`` keeps the response interval open until the
    end of the DLC video. A positive value limits it to onset + duration.
    """
    if baseline_seconds <= 0:
        raise ValueError("Music baseline duration must be > 0 seconds.")
    if music_response_seconds is not None:
        music_response_seconds = float(music_response_seconds)
        if not np.isfinite(music_response_seconds) or music_response_seconds <= 0:
            raise ValueError("Music response duration must be > 0 seconds or omitted for full duration.")
    if onset_rows.empty:
        return onset_rows.copy()
    ordered = onset_rows.sort_values("start_s").copy()
    onset = float(ordered.iloc[0]["start_s"])
    if len(ordered) > 1:
        warnings.warn(
            f"{ordered.iloc[0]['video_id']}: multiple music onset rows found; using the earliest at {onset:g} s."
        )
    if onset <= 0 or onset >= video_duration_s:
        raise ValueError(
            f"{ordered.iloc[0]['video_id']}: music onset {onset:g} s is outside video duration "
            f"0-{video_duration_s:g} s."
        )
    baseline_start = max(0.0, onset - float(baseline_seconds))
    if baseline_start > onset - float(baseline_seconds) + 1e-9:
        warnings.warn(
            f"{ordered.iloc[0]['video_id']}: only {onset:g} s are available before music onset; "
            f"the requested {baseline_seconds:g} s baseline was truncated."
        )
    template = ordered.iloc[0].copy()
    baseline = template.copy()
    baseline["behavior_norm"] = "baseline"
    baseline["start_s"] = baseline_start
    baseline["stop_s"] = onset
    music = template.copy()
    music["behavior_norm"] = "music"
    music["start_s"] = onset
    requested_stop = (
        float(video_duration_s)
        if music_response_seconds is None
        else onset + music_response_seconds
    )
    music["stop_s"] = min(float(video_duration_s), requested_stop)
    if music_response_seconds is not None and requested_stop > video_duration_s + 1e-9:
        warnings.warn(
            f"{ordered.iloc[0]['video_id']}: only {video_duration_s - onset:g} s are available "
            f"after music onset; the requested {music_response_seconds:g} s response was truncated."
        )
    return pd.DataFrame([baseline, music]).reset_index(drop=True)


def find_files(input_dir: Path, label_file: str = DEFAULT_LABEL_FILE) -> tuple[Path, list[Path]]:
    preferred = input_dir / label_file
    boris_candidates = []
    if preferred.exists():
        boris_candidates.append(preferred)
    boris_candidates += (
        sorted(input_dir.glob("*label*.xlsx"))
        + sorted(input_dir.glob("*label*.xls"))
        + sorted(input_dir.glob("*label*.csv"))
        + sorted(input_dir.glob("*BORIS*.csv"))
        + sorted(input_dir.glob("*boris*.csv"))
    )
    boris_candidates = list(dict.fromkeys(boris_candidates))
    dlc_csvs = sorted([p for p in input_dir.glob("*.csv") if "DLC" in p.name])
    if not boris_candidates:
        non_dlc = sorted(
            p
            for pattern in ("*.csv", "*.xlsx", "*.xls")
            for p in input_dir.glob(pattern)
            if "DLC" not in p.name
        )
        if not non_dlc:
            raise FileNotFoundError(f"No BORIS CSV/XLS/XLSX file found in {input_dir}")
        boris = non_dlc[0]
    else:
        boris = boris_candidates[0]
    if not dlc_csvs:
        raise FileNotFoundError(f"No DLC CSV files found in {input_dir}")
    return boris, dlc_csvs


def extract_dlc_coordinates(
    csv_path: Path,
    pcutoff: float = LIKELIHOOD_THRESHOLD,
) -> pd.DataFrame:
    """Read DLC coordinates and mask low-confidence bodyparts independently.

    A bodypart below ``pcutoff`` loses only its own x/y coordinates for that
    frame.  The frame remains available to metrics that do not depend on that
    bodypart.  Low-confidence coordinates are deliberately not interpolated.
    """
    pcutoff = float(pcutoff)
    if not np.isfinite(pcutoff) or not 0.0 <= pcutoff <= 1.0:
        raise ValueError("pcutoff must be between 0 and 1.")
    raw = pd.read_csv(csv_path, header=[0, 1, 2], low_memory=False)
    out = pd.DataFrame(index=np.arange(len(raw)))
    column_lookup: dict[tuple[str, str], object] = {}
    for col in raw.columns:
        levels = [normalize_name(x) for x in col]
        coord_hits = [c for c in ["x", "y", "likelihood"] if c in levels]
        if not coord_hits:
            continue
        coord = coord_hits[-1]
        body_candidates = [x for x in levels if x not in {"scorer", "bodyparts", "coords", coord} and not x.startswith("unnamed")]
        for bodypart in REQUIRED_BODY_PARTS:
            if any(normalize_name(alias) in body_candidates for alias in aliases_for(bodypart)):
                column_lookup[(bodypart, coord)] = col
                break
    for bodypart in REQUIRED_BODY_PARTS:
        found_any = False
        for coord in ["x", "y", "likelihood"]:
            key = (bodypart, coord)
            if key in column_lookup:
                out[f"{bodypart}_{coord}"] = pd.to_numeric(raw[column_lookup[key]], errors="coerce")
                found_any = True
            else:
                out[f"{bodypart}_{coord}"] = np.nan
        if not found_any:
            warnings.warn(f"{csv_path.name}: missing bodypart {bodypart}; dependent features will be skipped/NaN.")
    for bodypart in REQUIRED_BODY_PARTS:
        likelihood = pd.to_numeric(out[f"{bodypart}_likelihood"], errors="coerce")
        low = likelihood.notna() & likelihood.lt(pcutoff)
        out.loc[low, [f"{bodypart}_x", f"{bodypart}_y"]] = np.nan
    out.attrs["pcutoff"] = pcutoff
    return out


def calculate_frame_metrics(coords: pd.DataFrame, fps: float) -> pd.DataFrame:
    metrics = pd.DataFrame(index=coords.index)
    head_length = distance(coords, "nose_tip", "ear_base")
    head_length = head_length.where(head_length > EPSILON)
    head_area = head_length**2

    eye_width_raw = distance(coords, "eye_front", "eye_back")
    eye_height_raw = distance(coords, "eye_top", "eye_bottom")
    metrics["eye_width"] = safe_divide(eye_width_raw, head_length)
    metrics["eye_height"] = safe_divide(eye_height_raw, head_length)
    metrics["eye_area"] = safe_divide((math.pi / 4.0) * eye_width_raw * eye_height_raw, head_area)
    metrics["eye_ratio"] = safe_divide(eye_height_raw, eye_width_raw)

    ear_height_raw = distance(coords, "ear_base", "ear_tip")
    ear_width_raw = distance(coords, "ear_outer_edge", "ear_inner_edge")
    metrics["ear_height"] = safe_divide(ear_height_raw, head_length)
    metrics["ear_width"] = safe_divide(ear_width_raw, head_length)
    metrics["ear_area"] = safe_divide((math.pi / 4.0) * ear_height_raw * ear_width_raw, head_area)
    ear_vec_x = coords["ear_tip_x"] - coords["ear_base_x"]
    ear_vec_y = coords["ear_tip_y"] - coords["ear_base_y"]
    nose_vec_x = coords["nose_tip_x"] - coords["nose_base_x"]
    nose_vec_y = coords["nose_tip_y"] - coords["nose_base_y"]
    metrics["ear_angle"] = vector_angle_degrees(ear_vec_x, ear_vec_y, nose_vec_x, nose_vec_y)
    metrics["ear_position"] = safe_divide(perpendicular_distance(coords, "ear_tip", "nose_base", "nose_tip"), head_length)

    metrics["pad_area"] = safe_divide(triangle_area(coords, "pad_top", "pad_side", "pad_center"), head_area)
    metrics["pad_depth"] = safe_divide(perpendicular_distance(coords, "pad_center", "nose_tip", "ear_base"), head_length)
    pad_dx = coords["pad_center_x"].diff()
    pad_dy = coords["pad_center_y"].diff()
    metrics["pad_center_speed"] = safe_divide(np.sqrt(pad_dx**2 + pad_dy**2) * fps, head_length)

    metrics["nose_length"] = safe_divide(distance(coords, "nose_top", "nose_tip"), head_length)
    metrics["nose_angle"] = orientation_angle_degrees(coords, "nose_base", "nose_tip")
    metrics["nose_pad_area"] = safe_divide(triangle_area(coords, "nose_base", "pad_top", "pad_side"), head_area)

    metrics["mouth_chin_angle"] = orientation_angle_degrees(coords, "lower_lip", "chin_tip")

    pupil_length_raw = distance(coords, "pupil_top", "pupil_bottom")
    pupil_width_raw = distance(coords, "pupil_front", "pupil_back")
    metrics["pupil_length"] = safe_divide(pupil_length_raw, head_length)
    metrics["pupil_width"] = safe_divide(pupil_width_raw, head_length)
    metrics["pupil_ratio"] = safe_divide(pupil_length_raw, pupil_width_raw)
    metrics["pupil_area"] = safe_divide((math.pi / 4.0) * pupil_length_raw * pupil_width_raw, head_area)
    return metrics


def assign_labels(
    time_s: pd.Series,
    intervals: pd.DataFrame,
    response_behavior: str = "pleasure",
) -> pd.DataFrame:
    label = pd.Series(np.nan, index=time_s.index, dtype=float)
    behavior = pd.Series(pd.NA, index=time_s.index, dtype="object")
    for _, row in intervals.loc[intervals["behavior_norm"] == "baseline"].iterrows():
        mask = (time_s >= row["start_s"]) & (time_s < row["stop_s"])
        label.loc[mask] = 0
        behavior.loc[mask] = "baseline"
    response_behavior = normalize_name(response_behavior)
    for _, row in intervals.loc[intervals["behavior_norm"] == response_behavior].iterrows():
        mask = (time_s >= row["start_s"]) & (time_s < row["stop_s"])
        label.loc[mask] = 1
        behavior.loc[mask] = response_behavior
    return pd.DataFrame({"behavior": behavior, "label": label})


def aggregate_bins_for_video(
    frame_df: pd.DataFrame,
    intervals: pd.DataFrame,
    bin_seconds: float = BIN_SECONDS,
    response_behavior: str = "pleasure",
) -> pd.DataFrame:
    if bin_seconds <= 0:
        raise ValueError("bin_seconds must be > 0.")
    response_behavior = normalize_name(response_behavior)
    behavior_labels = {"baseline": 0, response_behavior: 1}
    frames: list[pd.DataFrame] = []
    event_counters: dict[str, int] = {}
    ordered_intervals = intervals.sort_values(["start_s", "stop_s"]).copy()
    for _, interval in ordered_intervals.iterrows():
        behavior = interval["behavior_norm"]
        label = behavior_labels[behavior]
        event_counters[behavior] = event_counters.get(behavior, 0) + 1
        behavior_event_index = event_counters[behavior]
        behavior_event_id = f"{interval['video_id']}__{behavior}__{behavior_event_index:03d}"
        event_duration = float(interval["stop_s"] - interval["start_s"])
        sub = frame_df.loc[
            (frame_df["time_s"] >= interval["start_s"])
            & (frame_df["time_s"] < interval["stop_s"])
            & (frame_df["label"] == label)
        ].copy()
        if sub.empty:
            continue
        sub["local_bin"] = np.floor((sub["time_s"] - interval["start_s"]) / bin_seconds).astype(int)
        sub["_valid_metric_row"] = sub[METRICS].notna().any(axis=1).astype(int)
        grouped = sub.groupby("local_bin", sort=True)
        bin_start = grouped["time_s"].min().astype(float)
        n_frames = grouped.size().astype(int)
        n_valid_frames = grouped["_valid_metric_row"].sum().astype(int)
        bin_stop = np.minimum(
            bin_start.to_numpy(dtype=float) + float(bin_seconds),
            float(interval["stop_s"]),
        )
        expected = np.maximum(
            1,
            np.rint(
                (bin_stop - bin_start.to_numpy(dtype=float))
                * float(interval["fps"])
            ).astype(int),
        )
        valid_fraction = n_valid_frames.to_numpy(dtype=float) / expected

        metric_means = grouped[METRICS].mean().rename(
            columns={metric: f"{metric}_mean" for metric in METRICS}
        )
        metric_stds = grouped[METRICS].std(ddof=1).rename(
            columns={metric: f"{metric}_std" for metric in METRICS}
        )
        summary = pd.DataFrame(index=bin_start.index)
        summary["video_id"] = interval["video_id"]
        summary["mouse_id"] = interval["mouse_id"]
        summary["trial_id"] = interval["trial_id"]
        summary["behavior"] = behavior
        summary["label"] = label
        summary["bin_start_s"] = bin_start.to_numpy(dtype=float)
        summary["bin_stop_s"] = bin_stop
        summary["behavior_event_id"] = behavior_event_id
        summary["behavior_event_index"] = behavior_event_index
        summary["event_start_s"] = float(interval["start_s"])
        summary["event_stop_s"] = float(interval["stop_s"])
        summary["time_from_event_onset_s"] = (
            summary["bin_start_s"] - float(interval["start_s"])
        )
        summary["event_progress"] = (
            summary["time_from_event_onset_s"] / event_duration
            if event_duration > 0
            else 0.0
        )
        summary["valid_fraction"] = valid_fraction
        summary["n_frames"] = n_frames.to_numpy(dtype=int)
        summary["n_valid_frames"] = n_valid_frames.to_numpy(dtype=int)
        summary = pd.concat([summary, metric_means, metric_stds], axis=1)
        summary = summary.loc[
            pd.to_numeric(summary["valid_fraction"], errors="coerce")
            >= MIN_VALID_FRACTION
        ]
        if not summary.empty:
            ordered_columns = [
                "video_id",
                "mouse_id",
                "trial_id",
                "behavior",
                "label",
                "bin_start_s",
                "bin_stop_s",
                "behavior_event_id",
                "behavior_event_index",
                "event_start_s",
                "event_stop_s",
                "time_from_event_onset_s",
                "event_progress",
                "valid_fraction",
                "n_frames",
                "n_valid_frames",
            ]
            for metric in METRICS:
                ordered_columns.extend(
                    [f"{metric}_mean", f"{metric}_std"]
                )
            frames.append(summary.reset_index(drop=True)[ordered_columns])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def match_dlc_to_boris(boris: pd.DataFrame, dlc_csvs: list[Path]) -> dict[str, Path]:
    by_stem = {dlc_video_stem(p): p for p in dlc_csvs}
    matches: dict[str, Path] = {}
    for video_id in sorted(boris["video_id"].unique()):
        if video_id in by_stem:
            matches[video_id] = by_stem[video_id]
        else:
            candidates = [p for stem, p in by_stem.items() if stem in video_id or video_id in stem]
            if candidates:
                matches[video_id] = candidates[0]
            else:
                warnings.warn(f"No DLC CSV matched BORIS video {video_id!r}; skipping.")
    return matches


def build_frame_and_bin_tables(
    input_dir: Path,
    out_dir: Path,
    label_file: str = DEFAULT_LABEL_FILE,
    subject_pattern: str = CONTROL_SUBJECT_PATTERN,
    bin_seconds: float = BIN_SECONDS,
    response_behavior: str = "pleasure",
    analysis_mode: str = "stroking",
    baseline_seconds: float = 30.0,
    music_response_seconds: float | None = None,
    pcutoff: float = LIKELIHOOD_THRESHOLD,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if bin_seconds <= 0:
        raise ValueError("bin_seconds must be > 0.")
    pcutoff = float(pcutoff)
    if not np.isfinite(pcutoff) or not 0.0 <= pcutoff <= 1.0:
        raise ValueError("pcutoff must be between 0 and 1.")
    boris_path, dlc_csvs = find_files(input_dir, label_file)
    print(f"Label file: {boris_path}")
    print(f"DLC CSV files: {len(dlc_csvs)}")
    response_behavior = normalize_name(response_behavior)
    analysis_mode = normalize_name(analysis_mode)
    if analysis_mode not in {"stroking", "music"}:
        raise ValueError("analysis_mode must be stroking or music.")
    if analysis_mode == "music":
        response_behavior = "music"
    boris = read_boris_annotations(
        boris_path,
        subject_pattern=subject_pattern,
        response_behavior=response_behavior,
        analysis_mode=analysis_mode,
    )
    matches = match_dlc_to_boris(boris, dlc_csvs)
    if not matches:
        boris_examples = ", ".join(map(str, boris["video_id"].dropna().unique()[:5]))
        dlc_examples = ", ".join(dlc_video_stem(path) for path in dlc_csvs[:5])
        raise ValueError(
            "BORIS 标签与 DLC 文件没有任何同名视频。"
            f"BORIS 示例: {boris_examples or '无'}；"
            f"DLC 示例: {dlc_examples or '无'}。"
            "请在实验组上传区选择该实验组自己的 BORIS 标签文件，"
            "不要选择 CTRL 的标签文件。"
        )

    all_frames: list[pd.DataFrame] = []
    all_bins: list[pd.DataFrame] = []
    coordinate_qc_rows: list[dict[str, object]] = []
    for video_id, csv_path in matches.items():
        source_intervals = boris.loc[boris["video_id"] == video_id].copy()
        fps = pd.to_numeric(source_intervals["fps"], errors="coerce").dropna()
        fps_value = float(fps.iloc[0]) if len(fps) else DEFAULT_FPS
        print(f"Processing {video_id}: {csv_path.name}, fps={fps_value:g}")
        coords = extract_dlc_coordinates(csv_path, pcutoff=pcutoff)
        for bodypart in REQUIRED_BODY_PARTS:
            likelihood = pd.to_numeric(
                coords[f"{bodypart}_likelihood"], errors="coerce"
            )
            below_cutoff = likelihood.notna() & likelihood.lt(pcutoff)
            valid_xy = (
                coords[f"{bodypart}_x"].notna()
                & coords[f"{bodypart}_y"].notna()
            )
            coordinate_qc_rows.append(
                {
                    "video_id": video_id,
                    "bodypart": bodypart,
                    "pcutoff": pcutoff,
                    "n_frames": int(len(coords)),
                    "n_likelihood_available": int(likelihood.notna().sum()),
                    "n_below_pcutoff": int(below_cutoff.sum()),
                    "fraction_below_pcutoff": (
                        float(below_cutoff.sum() / likelihood.notna().sum())
                        if likelihood.notna().any()
                        else np.nan
                    ),
                    "n_valid_xy_after_pcutoff": int(valid_xy.sum()),
                    "valid_xy_fraction": (
                        float(valid_xy.mean()) if len(valid_xy) else np.nan
                    ),
                }
            )
        video_duration_s = float(len(coords) / fps_value)
        intervals = (
            music_intervals_for_video(
                source_intervals,
                video_duration_s,
                baseline_seconds,
                music_response_seconds=music_response_seconds,
            )
            if analysis_mode == "music"
            else source_intervals
        )
        intervals["fps"] = fps_value
        metrics = calculate_frame_metrics(coords, fps_value)
        valid_bodyparts = pd.DataFrame(
            {
                bodypart: (
                    coords[f"{bodypart}_x"].notna()
                    & coords[f"{bodypart}_y"].notna()
                )
                for bodypart in REQUIRED_BODY_PARTS
            },
            index=coords.index,
        )
        metrics["pcutoff"] = pcutoff
        metrics["valid_bodypart_count"] = valid_bodyparts.sum(axis=1).astype(int)
        metrics["valid_bodypart_fraction"] = valid_bodyparts.mean(axis=1)
        metrics.insert(0, "time_s", np.arange(len(metrics)) / fps_value)
        labels = assign_labels(metrics["time_s"], intervals, response_behavior=response_behavior)
        frame_df = pd.concat([metrics, labels], axis=1)
        first = intervals.iloc[0]
        frame_df.insert(0, "video_id", video_id)
        frame_df.insert(1, "mouse_id", first["mouse_id"])
        frame_df.insert(2, "trial_id", first["trial_id"])
        frame_df.insert(3, "frame_index", np.arange(len(frame_df)))
        keep_frame = frame_df.loc[frame_df["label"].notna()].copy()
        all_frames.append(keep_frame)
        bins = aggregate_bins_for_video(
            frame_df,
            intervals,
            bin_seconds=bin_seconds,
            response_behavior=response_behavior,
        )
        if not bins.empty:
            bins["pcutoff"] = pcutoff
            all_bins.append(bins)
    if not all_bins:
        raise ValueError(f"No valid baseline/{response_behavior} bins were produced.")
    frame_metrics = pd.concat(all_frames, ignore_index=True)
    binned = pd.concat(all_bins, ignore_index=True)
    frame_metrics.to_csv(out_dir / "per_frame_metrics.csv", index=False, encoding="utf-8-sig")
    binned.to_csv(out_dir / "binned_features_raw.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(coordinate_qc_rows).to_csv(
        out_dir / "pcutoff_qc_by_video_bodypart.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return frame_metrics, binned


def baseline_correct_bins(binned: pd.DataFrame, out_dir: Path) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    feature_cols = [c for c in binned.columns if c.endswith("_mean") or c.endswith("_std")]
    rows = []
    dropped_videos = []
    for video_id, sub in binned.groupby("video_id", sort=True):
        baseline = sub.loc[sub["behavior"] == "baseline"]
        if baseline.empty:
            warnings.warn(f"{video_id}: no baseline bins; dropping video from baseline-corrected table.")
            dropped_videos.append(video_id)
            continue
        out = sub.copy()
        for col in feature_cols:
            base_vals = pd.to_numeric(baseline[col], errors="coerce")
            mean = base_vals.mean()
            std = base_vals.std(ddof=1)
            if pd.isna(std) or std <= EPSILON:
                std = 1.0
            out[f"{col}_bc"] = pd.to_numeric(out[col], errors="coerce") - mean
            out[f"{col}_z"] = (pd.to_numeric(out[col], errors="coerce") - mean) / (std + EPSILON)
        rows.append(out)
    corrected = pd.concat(rows, ignore_index=True)
    corrected.to_csv(out_dir / "binned_features_baseline_corrected.csv", index=False, encoding="utf-8-sig")

    raw_features = feature_cols
    bc_features = [f"{c}_bc" for c in feature_cols]
    z_features = [f"{c}_z" for c in feature_cols]
    return corrected, raw_features, bc_features, z_features


def choose_feature_set(df: pd.DataFrame, raw_features: list[str], bc_features: list[str], z_features: list[str], use_raw: bool, use_z: bool) -> tuple[list[str], pd.DataFrame]:
    if use_raw:
        features = raw_features
    elif use_z:
        features = z_features
    else:
        features = bc_features
    nan_fraction = df[features].isna().mean()
    dropped = nan_fraction[nan_fraction > 0.50].index.tolist()
    if dropped:
        print("Dropped features with >50% NaN:")
        for col in dropped:
            print(f"  - {col}: {nan_fraction[col]:.1%} NaN")
    features = [c for c in features if c not in dropped]
    if not features:
        raise ValueError("All candidate features were dropped because of missing values.")
    return features, pd.DataFrame({"feature": features, "nan_fraction": nan_fraction[features].to_numpy()})


def build_models() -> dict[str, Pipeline]:
    return {
        "RF": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=500,
                        random_state=RANDOM_STATE,
                        class_weight="balanced",
                        max_features="sqrt",
                    ),
                ),
            ]
        ),
        "LR": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        penalty="l2",
                        solver="liblinear",
                        class_weight="balanced",
                        max_iter=5000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "SVM": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    SVC(
                        kernel="rbf",
                        probability=True,
                        class_weight="balanced",
                        C=1.0,
                        gamma="scale",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "EN": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        penalty="elasticnet",
                        solver="saga",
                        l1_ratio=0.5,
                        C=1.0,
                        class_weight="balanced",
                        max_iter=10000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def positive_probability(model: Pipeline, x: pd.DataFrame) -> np.ndarray:
    proba = model.predict_proba(x)
    return proba[:, list(model.classes_).index(1)]


def safe_roc_auc(y_true: np.ndarray, score: np.ndarray) -> float:
    return float(roc_auc_score(y_true, score)) if len(np.unique(y_true)) == 2 else np.nan


def cv_predict_model(model: Pipeline, data: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    x = data[features]
    y = data["label"].astype(int).to_numpy()
    groups = data["mouse_id"].astype(str).to_numpy()
    logo = LeaveOneGroupOut()
    pred_rows = []
    fold_rows = []
    for fold, (tr, te) in enumerate(logo.split(x, y, groups), start=1):
        est = clone(model).fit(x.iloc[tr], y[tr])
        pred = est.predict(x.iloc[te]).astype(int)
        prob = positive_probability(est, x.iloc[te])
        fold_rows.append(
            {
                "fold": fold,
                "heldout_mouse_id": str(groups[te][0]),
                "n_test_bins": int(len(te)),
                "balanced_accuracy": balanced_accuracy_score(y[te], pred),
                "accuracy": accuracy_score(y[te], pred),
                "roc_auc": safe_roc_auc(y[te], prob),
                "f1": f1_score(y[te], pred, zero_division=0),
                "precision": precision_score(y[te], pred, zero_division=0),
                "recall": recall_score(y[te], pred, zero_division=0),
            }
        )
        out = data.iloc[te][META_COLUMNS].copy()
        out["fold"] = fold
        out["true_label"] = y[te]
        out["pred_label"] = pred
        out["pred_probability_pleasure"] = prob
        pred_rows.append(out)
    return pd.concat(pred_rows, ignore_index=True), pd.DataFrame(fold_rows)


def permutation_test_model(model: Pipeline, data: pd.DataFrame, features: list[str], observed: float, n_perm: int) -> tuple[float, pd.DataFrame]:
    if n_perm <= 0:
        return np.nan, pd.DataFrame()
    x = data[features]
    y = data["label"].astype(int).to_numpy()
    groups = data["mouse_id"].astype(str).to_numpy()
    logo = LeaveOneGroupOut()
    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    for i in range(n_perm):
        y_perm = rng.permutation(y)
        preds = np.zeros_like(y_perm)
        for tr, te in logo.split(x, y_perm, groups):
            est = clone(model).fit(x.iloc[tr], y_perm[tr])
            preds[te] = est.predict(x.iloc[te]).astype(int)
        score = balanced_accuracy_score(y_perm, preds)
        rows.append({"permutation_index": i + 1, "permuted_balanced_accuracy": score, "observed_balanced_accuracy": observed})
    null = pd.DataFrame(rows)
    p_value = float(((null["permuted_balanced_accuracy"] >= observed).sum() + 1) / (n_perm + 1))
    return p_value, null


def evaluate_models(data: pd.DataFrame, features: list[str], out_dir: Path, n_perm: int) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    if data["mouse_id"].nunique() < 2:
        raise ValueError("Need at least two mice for Leave-One-Mouse-Out cross-validation.")
    models = build_models()
    summaries = []
    all_predictions = []
    all_null = []
    for name, model in models.items():
        print(f"Running Leave-One-Mouse-Out CV: {name}")
        pred_df, fold_df = cv_predict_model(model, data, features)
        pred_df["model"] = name
        fold_df["model"] = name
        pred_df.to_csv(out_dir / f"predictions_{name}.csv", index=False, encoding="utf-8-sig")
        fold_df.to_csv(out_dir / f"cv_folds_{name}.csv", index=False, encoding="utf-8-sig")
        metrics = {
            "model": name,
            "balanced_accuracy_mean": fold_df["balanced_accuracy"].mean(),
            "balanced_accuracy_std": fold_df["balanced_accuracy"].std(ddof=1),
            "accuracy_mean": fold_df["accuracy"].mean(),
            "accuracy_std": fold_df["accuracy"].std(ddof=1),
            "roc_auc_mean": fold_df["roc_auc"].mean(skipna=True),
            "roc_auc_std": fold_df["roc_auc"].std(ddof=1),
            "f1_mean": fold_df["f1"].mean(),
            "f1_std": fold_df["f1"].std(ddof=1),
            "precision_mean": fold_df["precision"].mean(),
            "recall_mean": fold_df["recall"].mean(),
        }
        p_value, null = permutation_test_model(model, data, features, metrics["balanced_accuracy_mean"], n_perm)
        metrics["permutation_p"] = p_value
        if not null.empty:
            null["model"] = name
            all_null.append(null)
        summaries.append(metrics)
        all_predictions.append(pred_df)
    summary = pd.DataFrame(summaries)
    summary.to_csv(out_dir / "model_comparison.csv", index=False, encoding="utf-8-sig")
    if all_null:
        pd.concat(all_null, ignore_index=True).to_csv(out_dir / "permutation_null_distributions.csv", index=False, encoding="utf-8-sig")
    best = str(summary.sort_values(["balanced_accuracy_mean", "roc_auc_mean"], ascending=[False, False]).iloc[0]["model"])
    return best, summary, pd.concat(all_predictions, ignore_index=True)


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["baseline", "pleasure"])
    ax.set_yticklabels(["baseline", "pleasure"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Best model confusion matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_roc_curve(y_true: np.ndarray, score: np.ndarray, path: Path) -> float:
    auc = safe_roc_auc(y_true, score)
    if pd.isna(auc):
        return np.nan
    fpr, tpr, _ = roc_curve(y_true, score)
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.plot(fpr, tpr, color="#4C78A8", linewidth=2, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Best model ROC curve")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return auc


def save_feature_importance(best: str, model: Pipeline, data: pd.DataFrame, features: list[str], out_dir: Path) -> pd.DataFrame:
    x = data[features]
    y = data["label"].astype(int).to_numpy()
    if best in {"LR", "EN"}:
        coef = model.named_steps["classifier"].coef_[0]
        df = pd.DataFrame({"feature": features, "coefficient": coef})
        df["abs_coefficient"] = df["coefficient"].abs()
        df["direction"] = np.where(df["coefficient"] > 0, "larger_more_pleasure_like", "larger_more_baseline_like")
        df = df.sort_values("abs_coefficient", ascending=False)
    else:
        perm = permutation_importance(model, x, y, scoring="balanced_accuracy", n_repeats=30, random_state=RANDOM_STATE)
        df = pd.DataFrame({"feature": features, "importance": perm.importances_mean, "importance_std": perm.importances_std})
        df = df.sort_values("importance", ascending=False)
    df.to_csv(out_dir / "feature_importance_or_coefficients.csv", index=False, encoding="utf-8-sig")
    return df


def train_final_and_outputs(best: str, summary: pd.DataFrame, predictions: pd.DataFrame, data: pd.DataFrame, features: list[str], out_dir: Path) -> tuple[Pipeline, pd.DataFrame]:
    best_predictions = predictions.loc[predictions["model"] == best].copy()
    best_predictions.to_csv(out_dir / "best_model_predictions.csv", index=False, encoding="utf-8-sig")
    y_true = best_predictions["true_label"].astype(int).to_numpy()
    y_pred = best_predictions["pred_label"].astype(int).to_numpy()
    prob = best_predictions["pred_probability_pleasure"].astype(float).to_numpy()
    plot_confusion_matrix(y_true, y_pred, out_dir / "best_model_confusion_matrix.png")
    auc = plot_roc_curve(y_true, prob, out_dir / "best_model_roc_curve.png")
    model = clone(build_models()[best]).fit(data[features], data["label"].astype(int).to_numpy())
    joblib.dump(model, out_dir / f"best_model_{best}.joblib")
    importance = save_feature_importance(best, model, data, features, out_dir)
    return model, importance


def write_summary(
    out_dir: Path,
    best: str,
    model_summary: pd.DataFrame,
    importance: pd.DataFrame,
    data: pd.DataFrame,
    features: list[str],
    bin_seconds: float = BIN_SECONDS,
) -> None:
    row = model_summary.loc[model_summary["model"] == best].iloc[0]
    if "importance" in importance.columns:
        top = importance.head(5)[["feature", "importance"]].to_string(index=False)
    else:
        top = importance.head(5)[["feature", "coefficient"]].to_string(index=False)
    separable = "were separable above chance" if row["balanced_accuracy_mean"] > 0.5 else "were not clearly separable above chance"
    text = f"""Facial baseline vs pleasure ML summary

Best model: {best}
Leave-One-Mouse-Out balanced accuracy: {row['balanced_accuracy_mean']:.4f}
Leave-One-Mouse-Out ROC-AUC: {row['roc_auc_mean']:.4f}
Permutation p-value: {row['permutation_p'] if pd.notna(row['permutation_p']) else 'not run'}

Interpretation:
Baseline and pleasure facial features {separable} by the selected model.
This is a classifier of DLC-derived facial expression state, not a direct measure of subjective pleasure.

Top contributing features:
{top}

Caution:
Rows are {bin_seconds:g}-second bins, and bins from the same animal/video are repeated observations. Leave-One-Mouse-Out CV reduces mouse-level leakage, but biological interpretation should still be cautious.

Dataset:
Number of mice: {data['mouse_id'].nunique()}
Number of videos: {data['video_id'].nunique()}
Number of bins: {len(data)}
Number of baseline bins: {(data['label'] == 0).sum()}
Number of pleasure bins: {(data['label'] == 1).sum()}

Feature set used:
{chr(10).join(features)}
"""
    (out_dir / "summary.txt").write_text(text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DLC/BORIS baseline vs pleasure facial classifier.")
    parser.add_argument("--input-dir", default=INPUT_DIR)
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--label-file", default=DEFAULT_LABEL_FILE)
    parser.add_argument("--bin-seconds", type=float, default=BIN_SECONDS)
    parser.add_argument("--n-permutations", type=int, default=N_PERMUTATIONS)
    parser.add_argument("--use-raw-features", action="store_true")
    parser.add_argument("--use-z-features", action="store_true")
    return parser.parse_args()


def main() -> None:
    global BIN_SECONDS
    args = parse_args()
    BIN_SECONDS = float(args.bin_seconds)
    input_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir) if args.output_dir else input_dir / OUTPUT_DIR_NAME
    out_dir.mkdir(parents=True, exist_ok=True)

    _, binned = build_frame_and_bin_tables(input_dir, out_dir, args.label_file, bin_seconds=BIN_SECONDS)
    corrected, raw_features, bc_features, z_features = baseline_correct_bins(binned, out_dir)
    features, feature_table = choose_feature_set(corrected, raw_features, bc_features, z_features, args.use_raw_features, args.use_z_features)
    feature_table.to_csv(out_dir / "feature_set_used.csv", index=False, encoding="utf-8-sig")

    data = corrected.loc[corrected["label"].isin([0, 1])].copy()
    data["label"] = data["label"].astype(int)
    if data["label"].nunique() < 2:
        raise ValueError("Need both baseline and pleasure bins for classification.")

    best, model_summary, predictions = evaluate_models(data, features, out_dir, int(args.n_permutations))
    final_model, importance = train_final_and_outputs(best, model_summary, predictions, data, features, out_dir)
    write_summary(out_dir, best, model_summary, importance, data, features, BIN_SECONDS)

    best_row = model_summary.loc[model_summary["model"] == best].iloc[0]
    print(f"Best model: {best}")
    print("Selection reason: selected among RF, LR, SVM, and EN by highest Leave-One-Mouse-Out CV balanced accuracy")
    print(f"Best model CV balanced accuracy: {best_row['balanced_accuracy_mean']:.4f}")
    print(f"Best model CV ROC-AUC: {best_row['roc_auc_mean']:.4f}")
    print(f"Best model permutation p-value: {best_row['permutation_p']:.4f}" if pd.notna(best_row["permutation_p"]) else "Best model permutation p-value: not run")
    print()
    print("Model comparison:")
    print("Model    Balanced accuracy mean    Balanced accuracy std    ROC-AUC mean    F1 mean    Permutation p")
    for _, row in model_summary.iterrows():
        pp = f"{row['permutation_p']:.4f}" if pd.notna(row["permutation_p"]) else "NA"
        print(f"{row['model']:<8} {row['balanced_accuracy_mean']:<25.4f} {row['balanced_accuracy_std']:<24.4f} {row['roc_auc_mean']:<15.4f} {row['f1_mean']:<10.4f} {pp}")
    print(f"Number of mice: {data['mouse_id'].nunique()}")
    print(f"Number of videos: {data['video_id'].nunique()}")
    print(f"Number of bins: {len(data)}")
    print(f"Number of baseline bins: {(data['label'] == 0).sum()}")
    print(f"Number of pleasure bins: {(data['label'] == 1).sum()}")
    print("Feature set used:")
    for feature in features:
        print(f"  - {feature}")
    print(f"Results saved to: {out_dir}")


if __name__ == "__main__":
    main()
