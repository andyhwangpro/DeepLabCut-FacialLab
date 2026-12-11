r"""
DLC-aligned facial HOG vectors -> PCA -> 3D UMAP trajectory analysis.

This script reads synchronized videos, DeepLabCut tracking CSV files, and
BORIS-exported label files from ``--project-dir`` (containing ``videos/`` and
a label file such as ``stroking label.xlsx``).

The default pilot mode selects two mice per group (one video per mouse).
Use ``--all-videos`` after inspecting the generated ROI/HOG alignment QC panels.

Trajectory definition
---------------------
For every video, the analyzed trajectory is:
    stroking onset -> data-driven apex -> stroking end

The apex is the stroking frame with the largest smoothed distance from that
video's baseline centroid in PCA-reduced HOG space. It is not a manually labeled
"pleasure apex" and must not be interpreted as a pleasure score.

HOG is sensitive to edges from fur, lighting, the experimenter's hand, and
occlusion. The generated ROI/HOG QC panels must be inspected before biological
interpretation. PCA and UMAP are exploratory visualizations, not hypothesis
tests or classifiers.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from skimage.exposure import equalize_adapthist
from skimage.feature import hog


# ---------------------------------------------------------------------------
# User-editable defaults
# ---------------------------------------------------------------------------

PROJECT_DIR = Path("data/hog_umap_project")
VIDEO_DIR_NAME = "videos"
LABEL_FILE_NAME = "stroking label.xlsx"
OUTPUT_DIR_NAME = "HOG_UMAP_3D_pilot_results"
BASELINE_CORRECTED_OUTPUT_DIR_NAME = "HOG_UMAP_3D_baseline_corrected_results"

LIKELIHOOD_THRESHOLD = 0.60
MAX_INTERPOLATION_GAP_FRAMES = 5
DEFAULT_VIDEO_FPS = 30.0
SAMPLE_FPS = 3.0
ROI_SIZE = 160

# nose_tip and ear_base span the side-view face and provide translation,
# rotation, and scale normalization without using expression labels.
ALIGNMENT_EAR_POINT = "ear_base"
ALIGNMENT_NOSE_POINT = "nose_tip"
TARGET_EAR_XY = np.array([35.0, 80.0], dtype=np.float32)
TARGET_NOSE_XY = np.array([125.0, 80.0], dtype=np.float32)

HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)

PCA_COMPONENTS = 50
UMAP_N_NEIGHBORS = 30
UMAP_MIN_DIST = 0.10
UMAP_METRIC = "cosine"
RANDOM_STATE = 42

PILOT_MICE_PER_GROUP = 2
PILOT_VIDEOS_PER_MOUSE = 1

GROUP_COLORS = {
    "CTRL": "#2878B5",
    "EXP": "#D94E4E",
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
    "pupil_top",
    "pupil_back",
    "pupil_bottom",
]


@dataclass
class VideoExtraction:
    metadata: pd.DataFrame
    hog_vectors: np.ndarray


def normalize_name(value: object) -> str:
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    text = re.sub(r"[^a-z0-9_]+", "_", text)
    return re.sub(r"_+", "_", text).strip("_")


def video_stem(value: object) -> str:
    return Path(Path(str(value)).name).stem


def parse_group(video_id: str) -> str:
    if re.match(r"(?i)^ctrl_", video_id):
        return "CTRL"
    if re.match(r"(?i)^(exp|cko|treat|mutant)_", video_id):
        return "EXP"
    prefix = str(video_id).split("_", 1)[0].strip()
    if prefix:
        return prefix
    raise ValueError(
        f"Cannot infer group from video_id={video_id!r}. "
        "Expected names beginning with a group prefix such as ctrl_ or exp_."
    )


def parse_mouse_id(video_id: str) -> str:
    match = re.search(r"(?i)(M\d+)", video_id)
    if not match:
        raise ValueError(f"Cannot parse mouse ID from video_id={video_id!r}.")
    return f"{parse_group(video_id)}_{match.group(1).upper()}"


def read_label_table(label_path: Path) -> pd.DataFrame:
    if not label_path.exists():
        raise FileNotFoundError(f"Label file not found: {label_path}")
    if label_path.suffix.lower() in {".xlsx", ".xls"}:
        labels = pd.read_excel(label_path, sheet_name=0)
    else:
        labels = pd.read_csv(label_path, low_memory=False)

    required = ["Behavior", "Start (s)", "Stop (s)", "Subject"]
    missing = [column for column in required if column not in labels.columns]
    if missing:
        raise ValueError(f"Label table is missing required columns: {missing}")

    labels = labels.copy()
    labels["behavior"] = labels["Behavior"].map(normalize_name)
    labels = labels.loc[labels["behavior"].isin(["baseline", "stroking", "pleasure"])].copy()

    if "Observation id" in labels.columns:
        labels["video_id"] = labels["Observation id"].map(video_stem)
    elif "Media file name" in labels.columns:
        labels["video_id"] = labels["Media file name"].map(video_stem)
    else:
        labels["video_id"] = labels["Subject"].map(video_stem)

    labels["start_s"] = pd.to_numeric(labels["Start (s)"], errors="coerce")
    labels["stop_s"] = pd.to_numeric(labels["Stop (s)"], errors="coerce")
    if "FPS (frame/s)" in labels.columns:
        labels["label_fps"] = pd.to_numeric(labels["FPS (frame/s)"], errors="coerce")
    else:
        labels["label_fps"] = np.nan

    labels = labels.dropna(subset=["video_id", "start_s", "stop_s"])
    labels = labels.loc[labels["stop_s"] > labels["start_s"]].copy()
    if labels.empty:
        raise ValueError("No usable baseline/stroking/pleasure intervals were found.")
    return labels


def summarize_intervals(labels: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for video_id, group in labels.groupby("video_id", sort=True):
        row: dict[str, object] = {
            "video_id": video_id,
            "group": parse_group(video_id),
            "mouse_id": parse_mouse_id(video_id),
            "label_fps": float(group["label_fps"].dropna().median())
            if group["label_fps"].notna().any()
            else np.nan,
        }
        for behavior in ["baseline", "stroking", "pleasure"]:
            intervals = group.loc[group["behavior"] == behavior]
            row[f"{behavior}_start_s"] = (
                float(intervals["start_s"].min()) if not intervals.empty else np.nan
            )
            row[f"{behavior}_stop_s"] = (
                float(intervals["stop_s"].max()) if not intervals.empty else np.nan
            )
            row[f"{behavior}_n_intervals"] = int(len(intervals))
        rows.append(row)

    summary = pd.DataFrame(rows)
    required = [
        "baseline_start_s",
        "baseline_stop_s",
        "stroking_start_s",
        "stroking_stop_s",
    ]
    bad = summary[required].isna().any(axis=1)
    if bad.any():
        warnings.warn(
            "Videos without complete baseline and stroking labels will be excluded: "
            + ", ".join(summary.loc[bad, "video_id"].astype(str))
        )
        summary = summary.loc[~bad].copy()
    return summary


def find_dlc_csv(project_dir: Path, video_id: str) -> Path:
    matches = sorted(project_dir.glob(f"{video_id}DLC*.csv"))
    if not matches:
        matches = sorted(project_dir.rglob(f"{video_id}DLC*.csv"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one DLC CSV for {video_id}; found {len(matches)}: {matches}"
        )
    return matches[0]


def build_manifest(
    project_dir: Path,
    interval_summary: pd.DataFrame,
    all_videos: bool,
    requested_video_ids: list[str] | None,
    pilot_mice_per_group: int,
    videos_per_mouse: int,
) -> pd.DataFrame:
    video_dir = project_dir / VIDEO_DIR_NAME
    if not video_dir.exists():
        raise FileNotFoundError(f"Video directory not found: {video_dir}")

    available = interval_summary.copy().sort_values(["group", "mouse_id", "video_id"])
    if requested_video_ids:
        requested = {video_stem(item) for item in requested_video_ids}
        missing = requested - set(available["video_id"])
        if missing:
            raise ValueError(f"Requested video IDs not found in labels: {sorted(missing)}")
        selected = available.loc[available["video_id"].isin(requested)].copy()
    elif all_videos:
        selected = available.copy()
    else:
        selected_parts = []
        for _, group_table in available.groupby("group", sort=True):
            mice = sorted(group_table["mouse_id"].unique())[:pilot_mice_per_group]
            for mouse_id in mice:
                selected_parts.append(
                    group_table.loc[group_table["mouse_id"] == mouse_id]
                    .sort_values("video_id")
                    .head(videos_per_mouse)
                )
        selected = pd.concat(selected_parts, ignore_index=True)

    video_paths = []
    dlc_paths = []
    for video_id in selected["video_id"]:
        video_path = video_dir / f"{video_id}.mp4"
        if not video_path.exists():
            candidates = sorted(video_dir.glob(f"{video_id}.*"))
            if not candidates:
                raise FileNotFoundError(f"Video file not found for {video_id} in {video_dir}")
            video_path = candidates[0]
        video_paths.append(video_path)
        dlc_paths.append(find_dlc_csv(project_dir, video_id))

    selected = selected.copy()
    selected["video_path"] = [str(path) for path in video_paths]
    selected["dlc_csv_path"] = [str(path) for path in dlc_paths]
    return selected.reset_index(drop=True)


def read_dlc_coordinates(csv_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(csv_path, header=[0, 1, 2], low_memory=False)
    coords = pd.DataFrame(index=np.arange(len(raw)))
    lookup: dict[tuple[str, str], object] = {}

    for column in raw.columns:
        levels = [normalize_name(level) for level in column]
        coord_hits = [value for value in ["x", "y", "likelihood"] if value in levels]
        if not coord_hits:
            continue
        coordinate = coord_hits[-1]
        body_candidates = [
            value
            for value in levels
            if value not in {"scorer", "bodyparts", "coords", coordinate}
            and not value.startswith("unnamed")
        ]
        for bodypart in REQUIRED_BODY_PARTS:
            aliases = {normalize_name(bodypart)}
            if bodypart == "eye_bottom":
                aliases.add("eye_bottum")
            if bodypart == "pupil_front":
                aliases.add("pupil_fron")
            if aliases.intersection(body_candidates):
                lookup[(bodypart, coordinate)] = column
                break

    missing_bodyparts = []
    for bodypart in REQUIRED_BODY_PARTS:
        found = False
        for coordinate in ["x", "y", "likelihood"]:
            key = (bodypart, coordinate)
            output_column = f"{bodypart}_{coordinate}"
            if key in lookup:
                coords[output_column] = pd.to_numeric(raw[lookup[key]], errors="coerce")
                found = True
            else:
                coords[output_column] = np.nan
        if not found:
            missing_bodyparts.append(bodypart)

    if missing_bodyparts:
        raise ValueError(f"{csv_path.name} is missing bodyparts: {missing_bodyparts}")

    for bodypart in REQUIRED_BODY_PARTS:
        low_confidence = coords[f"{bodypart}_likelihood"] < LIKELIHOOD_THRESHOLD
        coords.loc[low_confidence, [f"{bodypart}_x", f"{bodypart}_y"]] = np.nan
        for coordinate in ["x", "y"]:
            coords[f"{bodypart}_{coordinate}"] = coords[f"{bodypart}_{coordinate}"].interpolate(
                method="linear",
                limit=MAX_INTERPOLATION_GAP_FRAMES,
                limit_direction="both",
            )
    return coords


def video_properties(video_path: Path) -> tuple[float, int, int, int]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise OSError(f"Could not open video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    n_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    if not np.isfinite(fps) or fps <= 0:
        fps = DEFAULT_VIDEO_FPS
    return fps, n_frames, width, height


def similarity_transform(
    source_ear: np.ndarray,
    source_nose: np.ndarray,
    target_ear: np.ndarray = TARGET_EAR_XY,
    target_nose: np.ndarray = TARGET_NOSE_XY,
) -> np.ndarray | None:
    source_vector = source_nose - source_ear
    target_vector = target_nose - target_ear
    source_length = float(np.linalg.norm(source_vector))
    if not np.isfinite(source_length) or source_length < 10.0:
        return None

    scale = float(np.linalg.norm(target_vector) / source_length)
    angle = math.atan2(target_vector[1], target_vector[0]) - math.atan2(
        source_vector[1], source_vector[0]
    )
    cosine = math.cos(angle) * scale
    sine = math.sin(angle) * scale
    rotation_scale = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float32)
    translation = target_ear - rotation_scale @ source_ear
    return np.column_stack([rotation_scale, translation]).astype(np.float32)


def align_face(frame_bgr: np.ndarray, coord_row: pd.Series) -> np.ndarray | None:
    values = np.array(
        [
            coord_row[f"{ALIGNMENT_EAR_POINT}_x"],
            coord_row[f"{ALIGNMENT_EAR_POINT}_y"],
            coord_row[f"{ALIGNMENT_NOSE_POINT}_x"],
            coord_row[f"{ALIGNMENT_NOSE_POINT}_y"],
        ],
        dtype=float,
    )
    if not np.all(np.isfinite(values)):
        return None

    source_ear = values[:2].astype(np.float32)
    source_nose = values[2:].astype(np.float32)
    matrix = similarity_transform(source_ear, source_nose)
    if matrix is None:
        return None

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    aligned = cv2.warpAffine(
        gray,
        matrix,
        (ROI_SIZE, ROI_SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    # CLAHE-like local normalization reduces slow brightness differences while
    # retaining the edge structure used by HOG.
    normalized = equalize_adapthist(aligned, clip_limit=0.02)
    return np.asarray(np.clip(normalized * 255.0, 0, 255), dtype=np.uint8)


def compute_hog(aligned_gray: np.ndarray, visualize: bool = False):
    return hog(
        aligned_gray,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm="L2-Hys",
        transform_sqrt=True,
        feature_vector=True,
        visualize=visualize,
    )


def interval_frame_indices(start_s: float, stop_s: float, fps: float, sample_fps: float) -> np.ndarray:
    step = max(1, int(round(fps / sample_fps)))
    start_frame = max(0, int(math.ceil(start_s * fps)))
    stop_frame = max(start_frame + 1, int(math.floor(stop_s * fps)))
    return np.arange(start_frame, stop_frame, step, dtype=int)


def extract_video_hog(row: pd.Series, sample_fps: float) -> VideoExtraction:
    video_path = Path(row["video_path"])
    dlc_path = Path(row["dlc_csv_path"])
    fps, n_video_frames, _, _ = video_properties(video_path)
    coords = read_dlc_coordinates(dlc_path)
    n_frames = min(n_video_frames, len(coords))

    requested: list[tuple[int, str, float]] = []
    for stage in ["baseline", "stroking"]:
        start_s = float(row[f"{stage}_start_s"])
        stop_s = float(row[f"{stage}_stop_s"])
        frame_indices = interval_frame_indices(start_s, stop_s, fps, sample_fps)
        for frame_index in frame_indices:
            if frame_index < n_frames:
                progress = (
                    (frame_index / fps - start_s) / (stop_s - start_s)
                    if stage == "stroking"
                    else np.nan
                )
                requested.append((int(frame_index), stage, float(progress)))
    requested.sort(key=lambda item: item[0])

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise OSError(f"Could not open video: {video_path}")

    metadata_rows: list[dict[str, object]] = []
    vectors: list[np.ndarray] = []
    invalid_alignment = 0
    for frame_index, stage, progress in requested:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok:
            continue
        aligned = align_face(frame, coords.iloc[frame_index])
        if aligned is None:
            invalid_alignment += 1
            continue
        vector = compute_hog(aligned, visualize=False)
        valid_bodyparts = sum(
            np.isfinite(coords.iloc[frame_index][f"{part}_x"])
            and np.isfinite(coords.iloc[frame_index][f"{part}_y"])
            for part in REQUIRED_BODY_PARTS
        )
        metadata_rows.append(
            {
                "video_id": row["video_id"],
                "mouse_id": row["mouse_id"],
                "group": row["group"],
                "frame_index": frame_index,
                "time_s": frame_index / fps,
                "stage": stage,
                "stroking_progress": progress,
                "valid_bodyparts": valid_bodyparts,
                "valid_bodypart_fraction": valid_bodyparts / len(REQUIRED_BODY_PARTS),
                "video_fps": fps,
            }
        )
        vectors.append(np.asarray(vector, dtype=np.float32))
    capture.release()

    if not vectors:
        raise ValueError(f"No valid aligned frames were extracted from {row['video_id']}.")
    print(
        f"  {row['video_id']}: kept {len(vectors)} sampled frames; "
        f"alignment failed for {invalid_alignment} sampled frames."
    )
    return VideoExtraction(pd.DataFrame(metadata_rows), np.vstack(vectors))


def extract_all_hog(manifest: pd.DataFrame, sample_fps: float) -> tuple[pd.DataFrame, np.ndarray]:
    metadata_parts = []
    vector_parts = []
    print("Extracting aligned facial HOG vectors...")
    for _, row in manifest.iterrows():
        result = extract_video_hog(row, sample_fps)
        metadata_parts.append(result.metadata)
        vector_parts.append(result.hog_vectors)
    metadata = pd.concat(metadata_parts, ignore_index=True)
    vectors = np.vstack(vector_parts).astype(np.float32)
    metadata.insert(0, "hog_row_id", np.arange(len(metadata), dtype=int))
    return metadata, vectors


def load_cached_hog(output_dir: Path, manifest: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    metadata_path = output_dir / "hog_frame_metadata.csv"
    vectors_path = output_dir / "hog_vectors.npz"
    if not metadata_path.exists() or not vectors_path.exists():
        raise FileNotFoundError(
            "--reuse-hog was requested, but hog_frame_metadata.csv or "
            f"hog_vectors.npz is missing from {output_dir}."
        )
    metadata = pd.read_csv(metadata_path, low_memory=False)
    with np.load(vectors_path) as archive:
        hog_vectors = np.asarray(archive["hog_vectors"], dtype=np.float32)
        cached_row_ids = np.asarray(archive["hog_row_id"], dtype=int)

    required_columns = {"hog_row_id", "video_id", "group", "stage", "time_s"}
    missing = required_columns - set(metadata.columns)
    if missing:
        raise ValueError(f"Cached HOG metadata is missing columns: {sorted(missing)}")
    if len(metadata) != len(hog_vectors) or len(metadata) != len(cached_row_ids):
        raise ValueError("Cached HOG vectors and metadata have different row counts.")
    if not np.array_equal(metadata["hog_row_id"].to_numpy(dtype=int), cached_row_ids):
        raise ValueError("Cached HOG row IDs do not match the metadata row order.")

    expected_videos = set(manifest["video_id"].astype(str))
    cached_videos = set(metadata["video_id"].astype(str))
    if expected_videos != cached_videos:
        raise ValueError(
            "Cached HOG videos do not match the current manifest. "
            f"Current={sorted(expected_videos)}, cached={sorted(cached_videos)}. "
            "Run without --reuse-hog to extract the requested videos."
        )
    print(f"Reusing {len(metadata)} cached HOG vectors from: {output_dir}")
    return metadata, hog_vectors


def load_compatible_umap():
    """Load UMAP 0.5.x with the renamed scikit-learn 1.8 validation argument."""
    try:
        from umap import UMAP
        import umap.distances as umap_distances
        import umap.umap_ as umap_module
        from sklearn.metrics import pairwise_distances as sklearn_pairwise_distances
        from sklearn.utils.validation import check_array as sklearn_check_array
    except ImportError as exc:
        raise ImportError(
            "umap-learn is required. Install it in the analysis environment with: "
            "pip install umap-learn"
        ) from exc

    def compatible_check_array(*args, **kwargs):
        if "force_all_finite" in kwargs and "ensure_all_finite" not in kwargs:
            kwargs["ensure_all_finite"] = kwargs.pop("force_all_finite")
        return sklearn_check_array(*args, **kwargs)

    def compatible_pairwise_distances(*args, **kwargs):
        if "force_all_finite" in kwargs and "ensure_all_finite" not in kwargs:
            kwargs["ensure_all_finite"] = kwargs.pop("force_all_finite")
        return sklearn_pairwise_distances(*args, **kwargs)

    # UMAP 0.5.5 stores imported sklearn functions as module globals. Replacing
    # only those local references avoids modifying sklearn itself.
    umap_module.check_array = compatible_check_array
    umap_module.pairwise_distances = compatible_pairwise_distances
    umap_distances.pairwise_distances = compatible_pairwise_distances
    return UMAP


def baseline_correct_hog_vectors(
    metadata: pd.DataFrame,
    hog_vectors: np.ndarray,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Subtract each video's own baseline HOG centroid from every sampled frame.

    This reduces static mouse/video identity effects in the UMAP input. The
    resulting delta_HOG vectors emphasize facial-image changes relative to the
    same video's baseline rather than raw facial appearance, imaging angle, or
    lighting.
    """
    corrected = np.asarray(hog_vectors, dtype=np.float32).copy()
    rows: list[dict[str, object]] = []
    for video_id, table in metadata.groupby("video_id", sort=False):
        video_indices = table.index.to_numpy(dtype=int)
        baseline_indices = table.loc[table["stage"] == "baseline"].index.to_numpy(dtype=int)
        if len(baseline_indices) == 0:
            raise ValueError(
                f"{video_id}: cannot baseline-correct HOG vectors because no "
                "baseline frames were sampled."
            )
        baseline_centroid = np.nanmean(hog_vectors[baseline_indices], axis=0)
        corrected[video_indices] = hog_vectors[video_indices] - baseline_centroid
        rows.append(
            {
                "video_id": video_id,
                "mouse_id": table["mouse_id"].iloc[0],
                "group": table["group"].iloc[0],
                "n_total_sampled_frames": int(len(video_indices)),
                "n_baseline_sampled_frames": int(len(baseline_indices)),
                "baseline_centroid_l2_norm": float(np.linalg.norm(baseline_centroid)),
            }
        )
    return corrected, pd.DataFrame(rows)


def run_dimensionality_reduction(
    hog_vectors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, PCA, object]:
    UMAP = load_compatible_umap()

    n_components = min(PCA_COMPONENTS, hog_vectors.shape[0] - 1, hog_vectors.shape[1])
    if n_components < 3:
        raise ValueError("At least four valid sampled frames are needed for PCA/UMAP.")
    print(f"Running PCA: {hog_vectors.shape} -> {n_components} components")
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=RANDOM_STATE)
    pca_scores = pca.fit_transform(hog_vectors)

    n_neighbors = min(UMAP_N_NEIGHBORS, max(2, len(pca_scores) - 1))
    print(
        f"Running 3D UMAP with n_neighbors={n_neighbors}, "
        f"min_dist={UMAP_MIN_DIST}, metric={UMAP_METRIC}"
    )
    reducer = UMAP(
        n_components=3,
        n_neighbors=n_neighbors,
        min_dist=UMAP_MIN_DIST,
        metric=UMAP_METRIC,
        random_state=RANDOM_STATE,
        low_memory=True,
    )
    embedding = reducer.fit_transform(pca_scores)
    return pca_scores, embedding, pca, reducer


def add_apex_labels(
    metadata: pd.DataFrame,
    pca_scores: np.ndarray,
    embedding: np.ndarray,
    sample_fps: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    result = metadata.copy()
    for index in range(min(10, pca_scores.shape[1])):
        result[f"PC{index + 1}"] = pca_scores[:, index]
    result[["UMAP1", "UMAP2", "UMAP3"]] = embedding
    result["distance_from_baseline_pca"] = np.nan
    result["distance_from_baseline_pca_smoothed"] = np.nan
    result["event_landmark"] = ""

    landmarks = []
    metrics = []
    pca_columns = [f"PC{i + 1}" for i in range(min(10, pca_scores.shape[1]))]
    smooth_window = max(3, int(round(sample_fps)))
    if smooth_window % 2 == 0:
        smooth_window += 1

    for video_id, video_table in result.groupby("video_id", sort=False):
        baseline = video_table.loc[video_table["stage"] == "baseline"]
        stroking = video_table.loc[video_table["stage"] == "stroking"].sort_values("time_s")
        if baseline.empty or len(stroking) < 3:
            warnings.warn(f"{video_id}: insufficient baseline or stroking samples; apex skipped.")
            continue

        baseline_centroid = baseline[pca_columns].mean(axis=0).to_numpy(dtype=float)
        distances = np.linalg.norm(
            stroking[pca_columns].to_numpy(dtype=float) - baseline_centroid,
            axis=1,
        )
        smoothed = (
            pd.Series(distances)
            .rolling(smooth_window, center=True, min_periods=1)
            .median()
            .to_numpy()
        )
        result.loc[stroking.index, "distance_from_baseline_pca"] = distances
        result.loc[stroking.index, "distance_from_baseline_pca_smoothed"] = smoothed

        onset_index = int(stroking.index[0])
        apex_index = int(stroking.index[int(np.nanargmax(smoothed))])
        end_index = int(stroking.index[-1])
        for label, index in [("onset", onset_index), ("apex", apex_index), ("end", end_index)]:
            result.loc[index, "event_landmark"] = label
            record = result.loc[index].to_dict()
            record["event_landmark"] = label
            landmarks.append(record)

        trajectory = stroking[["UMAP1", "UMAP2", "UMAP3"]].to_numpy(dtype=float)
        step_distances = np.linalg.norm(np.diff(trajectory, axis=0), axis=1)
        onset_xyz = result.loc[onset_index, ["UMAP1", "UMAP2", "UMAP3"]].to_numpy(dtype=float)
        apex_xyz = result.loc[apex_index, ["UMAP1", "UMAP2", "UMAP3"]].to_numpy(dtype=float)
        end_xyz = result.loc[end_index, ["UMAP1", "UMAP2", "UMAP3"]].to_numpy(dtype=float)
        onset_time = float(result.loc[onset_index, "time_s"])
        apex_time = float(result.loc[apex_index, "time_s"])
        end_time = float(result.loc[end_index, "time_s"])
        metrics.append(
            {
                "video_id": video_id,
                "mouse_id": result.loc[onset_index, "mouse_id"],
                "group": result.loc[onset_index, "group"],
                "latency_to_apex_s": apex_time - onset_time,
                "apex_stroking_progress": result.loc[apex_index, "stroking_progress"],
                "onset_to_apex_umap_distance": float(np.linalg.norm(apex_xyz - onset_xyz)),
                "apex_to_end_umap_distance": float(np.linalg.norm(end_xyz - apex_xyz)),
                "onset_to_end_umap_distance": float(np.linalg.norm(end_xyz - onset_xyz)),
                "total_umap_path_length": float(np.nansum(step_distances)),
                "mean_umap_speed_per_s": float(
                    np.nansum(step_distances) / max(end_time - onset_time, 1e-9)
                ),
                "apex_distance_from_baseline_pca": result.loc[
                    apex_index, "distance_from_baseline_pca_smoothed"
                ],
            }
        )
    return result, pd.DataFrame(landmarks), pd.DataFrame(metrics)


def interpolate_group_trajectories(
    coordinates: pd.DataFrame,
    grid: np.ndarray | None = None,
) -> pd.DataFrame:
    if grid is None:
        grid = np.linspace(0.0, 1.0, 101)
    rows = []
    for (group, video_id), table in coordinates.loc[
        coordinates["stage"] == "stroking"
    ].groupby(["group", "video_id"]):
        table = table.sort_values("stroking_progress")
        progress = table["stroking_progress"].to_numpy(dtype=float)
        keep = np.isfinite(progress)
        progress = progress[keep]
        if len(np.unique(progress)) < 2:
            continue
        record = {"group": group, "video_id": video_id}
        interpolated = {}
        for axis in ["UMAP1", "UMAP2", "UMAP3"]:
            values = table.loc[keep, axis].to_numpy(dtype=float)
            interpolated[axis] = np.interp(grid, progress, values)
        for grid_index, progress_value in enumerate(grid):
            rows.append(
                {
                    **record,
                    "stroking_progress": progress_value,
                    "UMAP1": interpolated["UMAP1"][grid_index],
                    "UMAP2": interpolated["UMAP2"][grid_index],
                    "UMAP3": interpolated["UMAP3"][grid_index],
                }
            )
    return pd.DataFrame(rows)


def style_3d_axis(axis, title: str) -> None:
    axis.set_title(title, fontsize=13, pad=14)
    axis.set_xlabel("UMAP 1")
    axis.set_ylabel("UMAP 2")
    axis.set_zlabel("UMAP 3")
    axis.grid(True, alpha=0.20)


def plot_individual_trajectories(coordinates: pd.DataFrame, output_path: Path) -> None:
    figure = plt.figure(figsize=(10, 8))
    axis = figure.add_subplot(111, projection="3d")
    for (group, video_id), table in coordinates.loc[
        coordinates["stage"] == "stroking"
    ].groupby(["group", "video_id"], sort=False):
        table = table.sort_values("time_s")
        color = GROUP_COLORS[group]
        axis.plot(
            table["UMAP1"],
            table["UMAP2"],
            table["UMAP3"],
            color=color,
            linewidth=1.2,
            alpha=0.55,
        )
        for landmark, marker, size in [("onset", "o", 55), ("apex", "*", 120), ("end", "s", 55)]:
            point = table.loc[table["event_landmark"] == landmark]
            if not point.empty:
                axis.scatter(
                    point["UMAP1"],
                    point["UMAP2"],
                    point["UMAP3"],
                    color=color,
                    marker=marker,
                    s=size,
                    edgecolor="black",
                    linewidth=0.5,
                    depthshade=False,
                )

    legend_items = [
        Line2D([0], [0], color=color, lw=2, label=group)
        for group, color in GROUP_COLORS.items()
    ]
    legend_items += [
        Line2D([0], [0], marker="o", color="black", linestyle="", label="stroking onset"),
        Line2D([0], [0], marker="*", color="black", linestyle="", markersize=11, label="HOG apex"),
        Line2D([0], [0], marker="s", color="black", linestyle="", label="stroking end"),
    ]
    axis.legend(handles=legend_items, frameon=False, loc="best")
    style_3d_axis(axis, "Individual facial HOG trajectories")
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_group_mean_trajectories(interpolated: pd.DataFrame, output_path: Path) -> None:
    figure = plt.figure(figsize=(10, 8))
    axis = figure.add_subplot(111, projection="3d")
    for group, table in interpolated.groupby("group", sort=False):
        mean_path = table.groupby("stroking_progress")[["UMAP1", "UMAP2", "UMAP3"]].mean()
        color = GROUP_COLORS[group]
        axis.plot(
            mean_path["UMAP1"],
            mean_path["UMAP2"],
            mean_path["UMAP3"],
            color=color,
            linewidth=3,
            label=group,
        )
        axis.scatter(
            mean_path.iloc[0]["UMAP1"],
            mean_path.iloc[0]["UMAP2"],
            mean_path.iloc[0]["UMAP3"],
            color=color,
            marker="o",
            s=70,
            edgecolor="black",
        )
        axis.scatter(
            mean_path.iloc[-1]["UMAP1"],
            mean_path.iloc[-1]["UMAP2"],
            mean_path.iloc[-1]["UMAP3"],
            color=color,
            marker="s",
            s=70,
            edgecolor="black",
        )
    axis.legend(frameon=False)
    style_3d_axis(axis, "Group mean HOG trajectory during stroking")
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def save_interactive_plot(coordinates: pd.DataFrame, output_path: Path) -> None:
    try:
        import plotly.graph_objects as go
    except ImportError:
        warnings.warn("plotly is not installed; interactive HTML output was skipped.")
        return

    figure = go.Figure()
    for (group, video_id), table in coordinates.loc[
        coordinates["stage"] == "stroking"
    ].groupby(["group", "video_id"], sort=False):
        table = table.sort_values("time_s")
        figure.add_trace(
            go.Scatter3d(
                x=table["UMAP1"],
                y=table["UMAP2"],
                z=table["UMAP3"],
                mode="lines",
                line={"color": GROUP_COLORS[group], "width": 3},
                opacity=0.55,
                name=f"{group}: {video_id}",
                text=[
                    f"{video_id}<br>t={time_s:.2f}s<br>progress={progress:.3f}"
                    for time_s, progress in zip(table["time_s"], table["stroking_progress"])
                ],
                hovertemplate="%{text}<extra></extra>",
            )
        )
    landmarks = coordinates.loc[coordinates["event_landmark"] != ""]
    marker_symbols = {"onset": "circle", "apex": "diamond", "end": "square"}
    for landmark, table in landmarks.groupby("event_landmark"):
        figure.add_trace(
            go.Scatter3d(
                x=table["UMAP1"],
                y=table["UMAP2"],
                z=table["UMAP3"],
                mode="markers",
                marker={
                    "size": 6 if landmark != "apex" else 8,
                    "symbol": marker_symbols[landmark],
                    "color": [GROUP_COLORS[group] for group in table["group"]],
                    "line": {"color": "black", "width": 1},
                },
                name=landmark,
                text=table["video_id"],
                hovertemplate="%{text}<extra></extra>",
            )
        )
    figure.update_layout(
        title="Facial HOG trajectories: stroking onset to apex to end",
        scene={
            "xaxis_title": "UMAP 1",
            "yaxis_title": "UMAP 2",
            "zaxis_title": "UMAP 3",
        },
        template="simple_white",
        width=1050,
        height=800,
    )
    figure.write_html(output_path, include_plotlyjs=True)


def read_aligned_frame(
    video_path: Path,
    dlc_path: Path,
    frame_index: int,
) -> np.ndarray | None:
    coords = read_dlc_coordinates(dlc_path)
    if frame_index < 0 or frame_index >= len(coords):
        return None
    capture = cv2.VideoCapture(str(video_path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        return None
    return align_face(frame, coords.iloc[frame_index])


def save_event_hog_qc(
    landmarks: pd.DataFrame,
    manifest: pd.DataFrame,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_lookup = manifest.set_index("video_id")
    for video_id, table in landmarks.groupby("video_id", sort=False):
        if video_id not in manifest_lookup.index:
            continue
        manifest_row = manifest_lookup.loc[video_id]
        ordered = []
        for landmark in ["onset", "apex", "end"]:
            point = table.loc[table["event_landmark"] == landmark]
            if not point.empty:
                ordered.append(point.iloc[0])
        if not ordered:
            continue

        figure, axes = plt.subplots(2, len(ordered), figsize=(4 * len(ordered), 7))
        if len(ordered) == 1:
            axes = np.asarray(axes).reshape(2, 1)
        for column, point in enumerate(ordered):
            aligned = read_aligned_frame(
                Path(manifest_row["video_path"]),
                Path(manifest_row["dlc_csv_path"]),
                int(point["frame_index"]),
            )
            if aligned is None:
                continue
            _, hog_image = compute_hog(aligned, visualize=True)
            axes[0, column].imshow(aligned, cmap="gray")
            axes[0, column].set_title(
                f"{point['event_landmark']}\n"
                f"frame {int(point['frame_index'])}, {point['time_s']:.2f} s"
            )
            axes[1, column].imshow(hog_image, cmap="gray")
            axes[1, column].set_title("HOG visualization")
            axes[0, column].axis("off")
            axes[1, column].axis("off")
        figure.suptitle(f"{video_id}: aligned ROI and HOG QC", fontsize=14)
        figure.tight_layout()
        figure.savefig(output_dir / f"{video_id}_onset_apex_end_HOG_QC.png", dpi=220)
        plt.close(figure)


def save_readme(
    output_dir: Path,
    manifest: pd.DataFrame,
    metadata: pd.DataFrame,
    pca: PCA,
    args: argparse.Namespace,
) -> None:
    hog_input_mode = "baseline-corrected delta_HOG" if args.baseline_correct_hog else "raw HOG"
    text = f"""HOG -> PCA -> 3D UMAP pilot analysis
=======================================

Project directory: {args.project_dir}
Videos analyzed: {len(manifest)}
Groups: {manifest.groupby('group')['video_id'].count().to_dict()}
Sampled valid frames: {len(metadata)}
Sampling rate: {args.sample_fps} frames/second
DLC likelihood threshold: {LIKELIHOOD_THRESHOLD}
ROI size: {ROI_SIZE} x {ROI_SIZE} pixels
Alignment anchors: {ALIGNMENT_EAR_POINT} -> {ALIGNMENT_NOSE_POINT}
HOG vector length: {metadata.attrs.get('hog_vector_length', 'see hog_vectors.npz')}
UMAP input: {hog_input_mode}
PCA components: {pca.n_components_}
PCA explained variance retained: {pca.explained_variance_ratio_.sum():.4f}
UMAP: 3 dimensions, n_neighbors={UMAP_N_NEIGHBORS}, min_dist={UMAP_MIN_DIST},
      metric={UMAP_METRIC}, random_state={RANDOM_STATE}

Interpretation
--------------
1. Each point is one sampled video frame represented by an aligned facial HOG
   vector. HOG describes local image-edge orientation; it is not a DLC feature
   vector and it is not a pleasure probability.
2. In the default baseline-corrected mode, the UMAP input is:
       delta_HOG(frame) = HOG(frame) - mean_HOG(video baseline)
   This reduces static mouse/video identity effects and emphasizes stroking-
   evoked facial-image changes. It does not completely eliminate all identity,
   lighting, or recording-angle effects.
3. The trajectory starts at the first sampled stroking frame and ends at the
   last sampled stroking frame from the BORIS labels.
4. The apex is data-driven: the stroking frame with the largest 1-second
   median-smoothed distance from that video's baseline centroid in PCA space.
5. PCA and UMAP are exploratory. UMAP distances and group-mean paths should not
   be used as standalone significance tests.
6. HOG can capture the experimenter's hand, fur edges, lighting, blur, and
   occlusion. Inspect every file in event_HOG_QC before interpreting a group
   difference as facial expression.
7. The default pilot uses a small deterministic subset. After QC, rerun with
   --all-videos for all labeled videos.

Important output files
----------------------
pilot_manifest.csv
    Exact videos, mice, groups, labels, DLC CSVs, and video paths used.
hog_frame_metadata.csv
    One row per valid sampled frame.
hog_vectors.npz
    Numeric HOG matrix. Row order matches hog_frame_metadata.csv by hog_row_id.
pca_umap_coordinates.csv
    Frame metadata, first 10 PCs, 3D UMAP coordinates, and apex-distance values.
baseline_hog_correction_summary.csv
    Per-video baseline-frame counts and baseline-centroid norms. Present only
    when --baseline-correct-hog is active.
event_landmarks_onset_apex_end.csv
    The onset, apex, and end frame selected for every video.
trajectory_metrics_by_video.csv
    Exploratory mouse/video-level trajectory distances, path length, and apex latency.
umap_3d_individual_trajectories.png
    Every video trajectory, colored by group.
umap_3d_group_mean_trajectory.png
    Group mean paths after interpolation to normalized stroking progress.
umap_3d_interactive.html
    Rotatable interactive trajectory plot.
event_HOG_QC/
    Aligned face ROI and HOG visualization at onset, apex, and end.
"""
    (output_dir / "README_HOG_UMAP_pilot.txt").write_text(text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DLC-aligned facial HOG vectors and 3D UMAP trajectory pilot."
    )
    parser.add_argument("--project-dir", type=Path, default=PROJECT_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--hog-cache-dir",
        type=Path,
        default=None,
        help=(
            "Optional directory containing hog_frame_metadata.csv and hog_vectors.npz "
            "to reuse. Useful when writing baseline-corrected results to a new folder."
        ),
    )
    parser.add_argument("--sample-fps", type=float, default=SAMPLE_FPS)
    parser.add_argument("--all-videos", action="store_true")
    parser.add_argument("--video-ids", nargs="*", default=None)
    parser.add_argument("--pilot-mice-per-group", type=int, default=PILOT_MICE_PER_GROUP)
    parser.add_argument("--videos-per-mouse", type=int, default=PILOT_VIDEOS_PER_MOUSE)
    parser.add_argument("--skip-interactive", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only validate labels/video/DLC matching and save pilot_manifest.csv.",
    )
    parser.add_argument(
        "--reuse-hog",
        action="store_true",
        help="Reuse existing hog_vectors.npz and hog_frame_metadata.csv, then rerun PCA/UMAP.",
    )
    parser.add_argument(
        "--raw-hog-umap",
        dest="baseline_correct_hog",
        action="store_false",
        help=(
            "Use raw aligned HOG vectors as UMAP input. By default the script uses "
            "baseline-corrected delta_HOG to reduce mouse/video identity effects."
        ),
    )
    parser.set_defaults(baseline_correct_hog=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_dir = args.project_dir.resolve()
    if args.output_dir is not None:
        output_dir = args.output_dir.resolve()
    elif args.baseline_correct_hog:
        output_dir = project_dir / BASELINE_CORRECTED_OUTPUT_DIR_NAME
    else:
        output_dir = project_dir / OUTPUT_DIR_NAME
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading BORIS-exported labels...")
    labels = read_label_table(project_dir / LABEL_FILE_NAME)
    interval_summary = summarize_intervals(labels)
    manifest = build_manifest(
        project_dir=project_dir,
        interval_summary=interval_summary,
        all_videos=args.all_videos,
        requested_video_ids=args.video_ids,
        pilot_mice_per_group=args.pilot_mice_per_group,
        videos_per_mouse=args.videos_per_mouse,
    )
    print("\nVideos selected:")
    print(manifest[["video_id", "mouse_id", "group"]].to_string(index=False))
    manifest.to_csv(output_dir / "pilot_manifest.csv", index=False)
    if args.dry_run:
        print("\nDry run complete. Labels, videos, and DLC CSV matching passed.")
        print(f"Manifest saved to: {output_dir / 'pilot_manifest.csv'}")
        return

    if args.reuse_hog:
        cache_dir = args.hog_cache_dir.resolve() if args.hog_cache_dir is not None else output_dir
        metadata, hog_vectors = load_cached_hog(cache_dir, manifest)
    else:
        metadata, hog_vectors = extract_all_hog(manifest, args.sample_fps)
        metadata.to_csv(output_dir / "hog_frame_metadata.csv", index=False)
        np.savez_compressed(
            output_dir / "hog_vectors.npz",
            hog_vectors=hog_vectors,
            hog_row_id=metadata["hog_row_id"].to_numpy(),
        )
    metadata.attrs["hog_vector_length"] = hog_vectors.shape[1]

    reduction_input = hog_vectors
    if args.baseline_correct_hog:
        print("Baseline-correcting HOG vectors within each video...")
        reduction_input, correction_summary = baseline_correct_hog_vectors(metadata, hog_vectors)
        correction_summary.to_csv(
            output_dir / "baseline_hog_correction_summary.csv",
            index=False,
        )

    pca_scores, embedding, pca, reducer = run_dimensionality_reduction(reduction_input)
    coordinates, landmarks, trajectory_metrics = add_apex_labels(
        metadata,
        pca_scores,
        embedding,
        args.sample_fps,
    )
    coordinates.to_csv(output_dir / "pca_umap_coordinates.csv", index=False)
    landmarks.to_csv(output_dir / "event_landmarks_onset_apex_end.csv", index=False)
    trajectory_metrics.to_csv(output_dir / "trajectory_metrics_by_video.csv", index=False)

    pca_summary = pd.DataFrame(
        {
            "component": np.arange(1, pca.n_components_ + 1),
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "cumulative_explained_variance_ratio": np.cumsum(pca.explained_variance_ratio_),
        }
    )
    pca_summary.to_csv(output_dir / "pca_explained_variance.csv", index=False)

    interpolated = interpolate_group_trajectories(coordinates)
    interpolated.to_csv(output_dir / "normalized_stroking_trajectories.csv", index=False)
    plot_individual_trajectories(
        coordinates,
        output_dir / "umap_3d_individual_trajectories.png",
    )
    plot_group_mean_trajectories(
        interpolated,
        output_dir / "umap_3d_group_mean_trajectory.png",
    )
    if not args.skip_interactive:
        save_interactive_plot(coordinates, output_dir / "umap_3d_interactive.html")
    save_event_hog_qc(landmarks, manifest, output_dir / "event_HOG_QC")

    settings = {
        "project_dir": str(project_dir),
        "output_dir": str(output_dir),
        "sample_fps": args.sample_fps,
        "likelihood_threshold": LIKELIHOOD_THRESHOLD,
        "roi_size": ROI_SIZE,
        "alignment_points": [ALIGNMENT_EAR_POINT, ALIGNMENT_NOSE_POINT],
        "hog_orientations": HOG_ORIENTATIONS,
        "hog_pixels_per_cell": HOG_PIXELS_PER_CELL,
        "hog_cells_per_block": HOG_CELLS_PER_BLOCK,
        "pca_components": int(pca.n_components_),
        "umap_n_neighbors": min(UMAP_N_NEIGHBORS, max(2, len(pca_scores) - 1)),
        "umap_min_dist": UMAP_MIN_DIST,
        "umap_metric": UMAP_METRIC,
        "random_state": RANDOM_STATE,
        "hog_input_mode": "baseline_corrected_delta_HOG"
        if args.baseline_correct_hog
        else "raw_HOG",
        "hog_cache_dir": str(args.hog_cache_dir.resolve()) if args.hog_cache_dir else None,
        "videos": manifest["video_id"].tolist(),
    }
    (output_dir / "analysis_settings.json").write_text(
        json.dumps(settings, indent=2),
        encoding="utf-8",
    )
    save_readme(output_dir, manifest, metadata, pca, args)

    print("\nHOG 3D UMAP pilot analysis complete.")
    print(f"Results saved to: {output_dir}")
    print("Inspect event_HOG_QC before interpreting trajectories.")


if __name__ == "__main__":
    main()
