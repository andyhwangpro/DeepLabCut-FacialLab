from __future__ import annotations

import base64
import io
import itertools
import json
import math
import os
import shutil
import tempfile
import traceback
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

# Isolate this app from stale/locked Numba caches created by other long-running
# analysis processes in the same Conda environment.
_default_cache_base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "DLC_FacialLab"
_numba_cache_dir = Path(
    os.environ.setdefault("NUMBA_CACHE_DIR", str(_default_cache_base / "numba_cache"))
)
_numba_cache_dir.mkdir(parents=True, exist_ok=True)
if os.environ.get("FACIAL_APP_DISABLE_UMAP_JIT", "0") == "1":
    os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

import joblib
import matplotlib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

import facial_classifier_gui_app as classifier_core
import stroking_baseline_pleasure_facial_ml as preprocessing_pipe
from facial_classifier_web import cross_stimulus_analysis as cross_stimulus_core


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


def default_output_root() -> Path:
    """Return a writable, user-specific default without machine-specific paths."""
    configured = os.environ.get("FACIAL_APP_OUTPUT_DIR", "").strip()
    if configured:
        return Path(configured).expanduser()
    documents = Path.home() / "Documents"
    if not documents.exists():
        documents = Path.home()
    return documents / "DLC_FacialLab_Outputs"


OUTPUT_ROOT = default_output_root()
LEGACY_DOCUMENTS_OUTPUT_ROOT = Path.home() / "Documents" / "DLC_FacialLab_Outputs"
FALLBACK_OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "facial_classifier_web_outputs"
MAX_WORKERS = int(os.environ.get("FACIAL_APP_MAX_WORKERS", "2"))
INSTANCE_ID = os.environ.get("FACIAL_APP_INSTANCE_ID", "")

app = FastAPI(title="Facial Parameter Classifier Web")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.exception_handler(PermissionError)
async def permission_error_handler(request: Request, exc: PermissionError) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={
            "detail": (
                "The analysis output folder is not writable. Close the current server and "
                "restart DLC FacialLab with the supplied launcher, or choose a writable "
                f"FACIAL_APP_OUTPUT_DIR. Current output folder: {OUTPUT_ROOT}"
            ),
            "path": str(getattr(exc, "filename", "") or OUTPUT_ROOT),
        },
    )

executor = ThreadPoolExecutor(max_workers=MAX_WORKERS)
TASKS: dict[str, dict[str, Any]] = {}


def output_roots() -> list[Path]:
    roots = [OUTPUT_ROOT, LEGACY_DOCUMENTS_OUTPUT_ROOT, FALLBACK_OUTPUT_ROOT]
    unique: list[Path] = []
    for root in roots:
        if root not in unique:
            unique.append(root)
    return unique


def make_output_dir(name: str) -> Path:
    last_error: Exception | None = None
    for root in output_roots():
        path = root / name
        try:
            path.mkdir(parents=True, exist_ok=True)
            test_path = path / f".write_test_{uuid.uuid4().hex}"
            test_path.write_text("ok", encoding="utf-8")
            test_path.unlink(missing_ok=True)
            return path
        except (PermissionError, OSError) as exc:
            last_error = exc
            continue
    if last_error is not None:
        raise last_error
    raise RuntimeError("No output root is available.")


def now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def new_task(kind: str) -> tuple[str, Path]:
    task_id = uuid.uuid4().hex[:12]
    folder_name = f"{kind}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{task_id}"
    task_dir = make_output_dir(folder_name)
    TASKS[task_id] = {
        "task_id": task_id,
        "kind": kind,
        "status": "queued",
        "created_at": now_text(),
        "updated_at": now_text(),
        "task_dir": str(task_dir),
        "message": "Queued",
        "progress": 0.0,
        "result": None,
        "error": None,
    }
    update_task(task_id)
    return task_id, task_dir


def update_task(task_id: str, **kwargs: Any) -> None:
    TASKS[task_id].update(kwargs)
    TASKS[task_id]["updated_at"] = now_text()
    task_dir = Path(TASKS[task_id]["task_dir"])
    status_payload = {k: v for k, v in TASKS[task_id].items() if k != "task_dir"}
    if status_payload.get("result") is not None:
        status_payload["result"] = "__see_result_json__"
    try:
        (task_dir / "task_status.json").write_text(
            json.dumps(status_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        pass


def recover_task_payload(task_id: str) -> dict[str, Any] | None:
    candidates = []
    for root in output_roots():
        candidates.extend(root.glob(f"*_{task_id}"))
    if not candidates:
        return None
    task_dir = candidates[0]
    status_path = task_dir / "task_status.json"
    if status_path.exists():
        payload = json.loads(status_path.read_text(encoding="utf-8"))
    else:
        payload = {
            "task_id": task_id,
            "status": "unknown",
            "created_at": "",
            "updated_at": "",
            "message": "Task folder found, but status file is missing.",
            "progress": 0.0,
            "result": None,
            "error": None,
        }
    result_path = task_dir / "result.json"
    if result_path.exists():
        payload["result"] = json.loads(result_path.read_text(encoding="utf-8"))
        payload["status"] = "complete"
        payload["progress"] = 100.0
    payload["task_id"] = task_id
    return payload


async def save_upload(upload: UploadFile, target_dir: Path) -> Path:
    filename = Path(upload.filename or f"upload_{uuid.uuid4().hex}").name
    path = target_dir / filename
    with path.open("wb") as f:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    return path


def zip_directory(source_dir: Path) -> Path:
    zip_path = source_dir.with_suffix(".zip")
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in source_dir.rglob("*"):
            if path.is_file():
                zf.write(path, path.relative_to(source_dir))
    return zip_path


def preprocess_worker(
    task_id: str,
    task_dir: Path,
    boris_path: Path,
    dlc_paths: list[Path],
    feature_mode: str,
    bin_seconds: float,
    pcutoff: float,
) -> None:
    try:
        if bin_seconds <= 0:
            raise ValueError("Window/bin length must be > 0 seconds.")
        if not 0.0 <= pcutoff <= 1.0:
            raise ValueError("pcutoff must be between 0 and 1.")
        update_task(task_id, status="running", message="Saving uploaded files", progress=5.0)
        input_dir = task_dir / "input_files"
        input_dir.mkdir(exist_ok=True)
        shutil.copy2(boris_path, input_dir / boris_path.name)
        for path in dlc_paths:
            shutil.copy2(path, input_dir / path.name)

        output_dir = task_dir / "preprocessing_outputs"
        output_dir.mkdir(exist_ok=True)
        update_task(task_id, message="Matching BORIS labels to DLC CSV files", progress=15.0)
        frame_metrics, binned = preprocessing_pipe.build_frame_and_bin_tables(
            input_dir,
            output_dir,
            label_file=boris_path.name,
            subject_pattern="",
            bin_seconds=bin_seconds,
            pcutoff=pcutoff,
        )
        update_task(task_id, message="Baseline-correcting binned parameter features", progress=75.0)
        corrected, raw_features, bc_features, z_features = preprocessing_pipe.baseline_correct_bins(
            binned,
            output_dir,
        )
        if feature_mode == "raw":
            parameter_csv = output_dir / "binned_features_raw.csv"
            parameter_df = binned
            parameter_features = raw_features
        else:
            parameter_csv = output_dir / "binned_features_baseline_corrected.csv"
            parameter_df = corrected
            parameter_features = bc_features

        result = {
            "parameter_csv": str(parameter_csv),
            "output_dir": str(output_dir),
            "n_rows": int(len(parameter_df)),
            "n_frame_rows": int(len(frame_metrics)),
            "n_parameter_columns": int(len(parameter_features)),
            "bin_seconds": float(bin_seconds),
            "pcutoff": float(pcutoff),
            "pcutoff_qc_csv": str(output_dir / "pcutoff_qc_by_video_bodypart.csv"),
            "columns": list(parameter_df.columns),
            "download_url": f"/api/tasks/{task_id}/download",
        }
        (task_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        update_task(task_id, message="Packaging preprocessing outputs", progress=95.0)
        zip_directory(task_dir)
        update_task(task_id, status="complete", message="Preprocessing complete", progress=100.0, result=result)
    except Exception as exc:
        update_task(
            task_id,
            status="failed",
            message="Preprocessing failed",
            progress=100.0,
            error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
        )


def classifier_worker(
    task_id: str,
    task_dir: Path,
    parameter_csv: Path,
    label_col: str,
    positive_class: str,
    group_col: str,
    feature_cols: list[str],
    model_names: list[str],
    n_permutations: int,
) -> None:
    try:
        update_task(task_id, status="running", message="Reading parameter CSV", progress=2.0)
        output_root = task_dir / "classifier_outputs"
        output_root.mkdir(exist_ok=True)
        df = pd.read_csv(parameter_csv, low_memory=False)

        def progress_callback(progress: float, message: str) -> None:
            update_task(
                task_id,
                status="running",
                progress=max(0.0, min(100.0, float(progress))),
                message=message,
            )

        result = classifier_core.analyze_dataframe(
            df=df,
            label_col=label_col,
            positive_class=positive_class,
            group_col=group_col,
            feature_cols=feature_cols,
            model_names=model_names,
            n_permutations=n_permutations,
            output_root=output_root,
            progress_callback=progress_callback,
        )
        result["download_url"] = f"/api/tasks/{task_id}/download"
        result["uploaded_parameter_csv"] = str(parameter_csv)
        (task_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        update_task(task_id, message="Packaging classifier outputs", progress=98.0)
        zip_directory(task_dir)
        update_task(task_id, status="complete", message="Classifier analysis complete", progress=100.0, result=result)
    except Exception as exc:
        update_task(
            task_id,
            status="failed",
            message="Classifier analysis failed",
            progress=100.0,
            error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
        )


def cross_stimulus_worker(
    task_id: str,
    task_dir: Path,
    music_input_dir: Path,
    music_label_filename: str,
    stroking_input_dir: Path,
    stroking_label_filename: str,
    music_baseline_seconds: float,
    music_response_seconds: float | None,
    feature_mode: str,
    bin_seconds: float,
    pcutoff: float,
    inference_unit: str,
    n_permutations: int,
) -> None:
    try:
        update_task(
            task_id,
            status="running",
            message="Preprocessing Music CTRL BORIS and DLC files",
            progress=5.0,
        )
        music_preprocessing_dir = task_dir / "01_music_preprocessing"
        music_frames, music_table, music_features, music_parameter_csv = prepare_dataset(
            music_input_dir,
            music_preprocessing_dir,
            music_label_filename,
            feature_mode,
            float(bin_seconds),
            response_behavior="music",
            analysis_mode="music",
            baseline_seconds=float(music_baseline_seconds),
            music_response_seconds=music_response_seconds,
            pcutoff=float(pcutoff),
        )
        update_task(
            task_id,
            message="Preprocessing Stroking CTRL BORIS and DLC files",
            progress=34.0,
        )
        stroking_preprocessing_dir = task_dir / "02_stroking_preprocessing"
        stroking_frames, stroking_table, stroking_features, stroking_parameter_csv = prepare_dataset(
            stroking_input_dir,
            stroking_preprocessing_dir,
            stroking_label_filename,
            feature_mode,
            float(bin_seconds),
            response_behavior="pleasure",
            analysis_mode="stroking",
            baseline_seconds=30.0,
            music_response_seconds=None,
            pcutoff=float(pcutoff),
        )
        output_dir = task_dir / "03_cross_stimulus_outputs"
        output_dir.mkdir(exist_ok=True)
        update_task(
            task_id,
            message="Computing shared and stimulus-specific facial changes",
            progress=66.0,
        )
        result = cross_stimulus_core.run_cross_stimulus_analysis(
            music_parameter_csv,
            stroking_parameter_csv,
            output_dir,
            inference_unit=inference_unit,
            n_permutations=n_permutations,
        )
        music_window_text = (
            f"the first {music_response_seconds:g} seconds after onset"
            if music_response_seconds is not None
            else "music onset to the end of each video"
        )
        result["interpretation_guardrail"] = (
            f"The Music response is defined as {music_window_text}. "
            "It is a music-associated response period, not assumed to be pleasure unless "
            "the change direction, representation similarity, and cross-stimulus decoding "
            "jointly support a shared pleasure-like facial pattern."
        )
        result["raw_input_workflow"] = {
            "music_boris_file": music_label_filename,
            "music_dlc_files": int(
                len(list(music_input_dir.glob("*DLC*.csv")))
            ),
            "stroking_boris_file": stroking_label_filename,
            "stroking_dlc_files": int(
                len(list(stroking_input_dir.glob("*DLC*.csv")))
            ),
            "music_baseline_seconds": float(music_baseline_seconds),
            "music_response_seconds": (
                float(music_response_seconds)
                if music_response_seconds is not None
                else None
            ),
            "feature_mode": feature_mode,
            "bin_seconds": float(bin_seconds),
            "pcutoff": float(pcutoff),
            "music_frame_rows": int(len(music_frames)),
            "music_parameter_rows": int(len(music_table)),
            "music_features": int(len(music_features)),
            "stroking_frame_rows": int(len(stroking_frames)),
            "stroking_parameter_rows": int(len(stroking_table)),
            "stroking_features": int(len(stroking_features)),
            "music_parameter_csv": str(music_parameter_csv),
            "stroking_parameter_csv": str(stroking_parameter_csv),
        }
        result["output_dir"] = str(output_dir)
        result["download_url"] = f"/api/tasks/{task_id}/download"
        (task_dir / "result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        update_task(
            task_id,
            message="Packaging cross-stimulus comparison outputs",
            progress=96.0,
        )
        zip_directory(task_dir)
        update_task(
            task_id,
            status="complete",
            message="Music vs Stroking CTRL comparison complete",
            progress=100.0,
            result=result,
        )
    except Exception as exc:
        update_task(
            task_id,
            status="failed",
            message="Cross-stimulus comparison failed",
            progress=100.0,
            error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
        )


def select_pipeline_features(
    table: pd.DataFrame,
    feature_mode: str,
    suggested_features: list[str],
) -> list[str]:
    if feature_mode == "baseline_corrected":
        preferred = [c for c in suggested_features if c.endswith("_bc")]
    elif feature_mode == "zscore":
        preferred = [c for c in suggested_features if c.endswith("_z")]
    else:
        preferred = [c for c in suggested_features if c in table.columns]
    usable = []
    for column in preferred:
        if column not in table.columns or classifier_core.is_leakage_column(column):
            continue
        values = pd.to_numeric(table[column], errors="coerce")
        if values.notna().any():
            usable.append(column)
    if not usable:
        raise ValueError(f"No usable numeric features were produced for mode {feature_mode!r}.")
    return usable


def build_classifier_training_table(
    table: pd.DataFrame,
    response_behavior: str,
    balance_one_to_one: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a reproducible per-video baseline:response training table.

    When balancing is enabled, each video contributes the same number of
    baseline and response windows.  The larger state is sampled at evenly
    spaced positions across its complete time range, rather than taking only
    the earliest windows or using a random subset.
    """
    required = {"video_id", "behavior"}
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(
            f"Classifier balancing requires columns: {sorted(missing)}"
        )
    response_behavior = str(response_behavior).strip().lower()
    work = table.reset_index(drop=True).copy()
    work["_source_row_index"] = np.arange(len(work), dtype=int)
    work["_behavior_norm"] = (
        work["behavior"].astype(str).str.strip().str.lower()
    )
    work = work.loc[
        work["_behavior_norm"].isin({"baseline", response_behavior})
    ].copy()
    if work.empty:
        raise ValueError(
            f"No baseline/{response_behavior} windows are available for classifier training."
        )

    def evenly_spaced_rows(frame: pd.DataFrame, count: int) -> pd.DataFrame:
        order_columns = [
            column
            for column in ["bin_start_s", "bin_stop_s", "_source_row_index"]
            if column in frame.columns
        ]
        ordered = frame.sort_values(order_columns, kind="mergesort")
        if len(ordered) <= count:
            return ordered.copy()
        positions = np.linspace(0, len(ordered) - 1, num=count, dtype=int)
        return ordered.iloc[positions].copy()

    selected: list[pd.DataFrame] = []
    summary_rows: list[dict[str, object]] = []
    for video_id, video_table in work.groupby("video_id", sort=True):
        baseline = video_table.loc[
            video_table["_behavior_norm"].eq("baseline")
        ]
        response = video_table.loc[
            video_table["_behavior_norm"].eq(response_behavior)
        ]
        if baseline.empty or response.empty:
            summary_rows.append(
                {
                    "video_id": video_id,
                    "mouse_id": (
                        str(video_table["mouse_id"].iloc[0])
                        if "mouse_id" in video_table.columns
                        else ""
                    ),
                    "response_behavior": response_behavior,
                    "baseline_available": int(len(baseline)),
                    "response_available": int(len(response)),
                    "baseline_selected": 0,
                    "response_selected": 0,
                    "balance_one_to_one": bool(balance_one_to_one),
                    "status": "excluded_missing_state",
                }
            )
            continue
        target = (
            min(len(baseline), len(response))
            if balance_one_to_one
            else None
        )
        selected_baseline = (
            evenly_spaced_rows(baseline, int(target))
            if target is not None
            else baseline.copy()
        )
        selected_response = (
            evenly_spaced_rows(response, int(target))
            if target is not None
            else response.copy()
        )
        selected.extend([selected_baseline, selected_response])
        summary_rows.append(
            {
                "video_id": video_id,
                "mouse_id": (
                    str(video_table["mouse_id"].iloc[0])
                    if "mouse_id" in video_table.columns
                    else ""
                ),
                "response_behavior": response_behavior,
                "baseline_available": int(len(baseline)),
                "response_available": int(len(response)),
                "baseline_selected": int(len(selected_baseline)),
                "response_selected": int(len(selected_response)),
                "balance_one_to_one": bool(balance_one_to_one),
                "status": "included",
            }
        )
    if not selected:
        raise ValueError(
            "No video contains both baseline and response windows for classifier training."
        )
    training = pd.concat(selected, ignore_index=True)
    training = training.sort_values(
        ["video_id", "_behavior_norm", "bin_start_s", "_source_row_index"],
        kind="mergesort",
    ).reset_index(drop=True)
    training = training.drop(columns=["_behavior_norm"])
    summary = pd.DataFrame(summary_rows)
    return training, summary


def run_parameter_umap(
    table: pd.DataFrame,
    feature_cols: list[str],
    output_dir: Path,
    label_col: str = "behavior",
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    view_mode: str = "both",
    analysis_mode: str = "stroking",
    baseline_seconds: float = 30.0,
    music_response_seconds: float | None = None,
) -> dict[str, Any]:
    UMAP = load_compatible_umap()
    output_dir.mkdir(parents=True, exist_ok=True)

    work = table.reset_index(drop=True).copy()
    visual_feature_cols = list(feature_cols)
    if len(work) < 4:
        raise ValueError("UMAP requires at least four valid parameter windows.")
    x = work[visual_feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x = imputer.fit_transform(x)
    x = scaler.fit_transform(x)
    effective_neighbors = min(max(2, int(n_neighbors)), len(work) - 1)
    reducer = UMAP(
        n_components=2,
        n_neighbors=effective_neighbors,
        min_dist=float(min_dist),
        metric="euclidean",
        n_epochs=300,
        init="random",
        low_memory=True,
        random_state=42,
    )
    embedding = reducer.fit_transform(x)
    transform_path = output_dir / "ctrl_reference_umap_transform.joblib"
    transform_bundle = {
        "feature_cols": visual_feature_cols,
        "imputer": imputer,
        "scaler": scaler,
        "umap": reducer,
    }

    metadata_cols = [
        c
        for c in [
            "video_id", "mouse_id", "trial_id", label_col, "label", "bin_start_s", "bin_stop_s",
            "behavior_event_id", "behavior_event_index", "event_start_s", "event_stop_s",
            "time_from_event_onset_s", "event_progress",
        ]
        if c in work.columns
    ]
    coordinates = work[metadata_cols].copy()
    coordinates.insert(0, "row_index", np.arange(len(coordinates)))
    coordinates["UMAP1"] = embedding[:, 0]
    coordinates["UMAP2"] = embedding[:, 1]
    coordinates_path = output_dir / "umap_window_coordinates_2d.csv"
    coordinates.to_csv(coordinates_path, index=False, encoding="utf-8-sig")

    groups = work[label_col].fillna("unlabelled").astype(str) if label_col in work.columns else pd.Series("all", index=work.index)
    groups = groups.replace({"pleasure": "immobility", "music": "immobility", "0": "baseline", "1": "immobility"})
    palette = ["#2563eb", "#e11d48", "#7c3aed", "#d97706", "#4f46e5", "#0891b2"]
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    for index, group in enumerate(sorted(groups.unique())):
        mask = groups == group
        ax.scatter(
            embedding[mask, 0],
            embedding[mask, 1],
            s=28,
            alpha=0.72,
            linewidth=0.25,
            edgecolor="white",
            color=palette[index % len(palette)],
            label=group,
        )
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title("Window-level facial-state UMAP")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, title=label_col, loc="best")
    fig.tight_layout()
    plot_path = output_dir / "umap_window_state_map_2d.png"
    plot_base64 = fig_to_base64_and_file(fig, plot_path)

    embedding_3d = None
    plot_3d = None
    coordinates_3d = None
    coordinates_3d_path = None
    if len(work) > 3:
        reducer_3d = UMAP(
            n_components=3,
            n_neighbors=effective_neighbors,
            min_dist=float(min_dist),
            metric="euclidean",
            n_epochs=300,
            init="random",
            low_memory=True,
            random_state=42,
        )
        embedding_3d = reducer_3d.fit_transform(x)
        transform_bundle["umap_3d"] = reducer_3d
        coordinates_3d = coordinates.drop(columns=["UMAP1", "UMAP2"]).copy()
        for index in range(3):
            coordinates_3d[f"UMAP{index + 1}"] = embedding_3d[:, index]
        coordinates_3d_path = output_dir / "umap_window_coordinates_3d.csv"
        coordinates_3d.to_csv(coordinates_3d_path, index=False, encoding="utf-8-sig")
        fig_3d = plt.figure(figsize=(7.0, 5.8))
        ax_3d = fig_3d.add_subplot(111, projection="3d")
        for index, group in enumerate(sorted(groups.unique())):
            mask = groups == group
            ax_3d.scatter(
                embedding_3d[mask, 0], embedding_3d[mask, 1], embedding_3d[mask, 2],
                s=32, alpha=0.78, depthshade=False,
                color=palette[index % len(palette)], label=group,
            )
        ax_3d.set_xlabel("UMAP 1")
        ax_3d.set_ylabel("UMAP 2")
        ax_3d.set_zlabel("UMAP 3")
        ax_3d.set_title("3D window-level UMAP")
        ax_3d.legend(frameon=False, title=label_col, loc="best")
        fig_3d.tight_layout()
        plot_3d = fig_to_base64_and_file(fig_3d, output_dir / "umap_window_state_map_3d.png")
    joblib.dump(transform_bundle, transform_path)
    temporal_plot_2d = None
    combined_plot = None
    per_mouse_plot = None
    comparison_plot = None
    music_continuous_trajectory: dict[str, Any] | None = None
    if coordinates_3d is not None and view_mode == "combined":
        combined_plot = plot_mouse_temporal_umap_3d(
            coordinates_3d,
            output_dir / "umap_all_mice_combined_3d.png",
        )
    if coordinates_3d is not None and view_mode == "per_mouse":
        per_mouse_plot = plot_per_mouse_umap_3d_scatter(
            coordinates_3d,
            output_dir / "umap_each_mouse_3d.png",
        )
    if coordinates_3d is not None and view_mode == "both":
        comparison_plot = plot_per_mouse_umap_3d_scatter(
            coordinates_3d,
            output_dir / "umap_individual_and_pooled_2x2_3d.png",
            include_combined=True,
        )
    if coordinates_3d is not None and str(analysis_mode).lower() == "music":
        music_continuous_trajectory = plot_music_mouse_trajectory_umap_3d(
            coordinates_3d,
            output_dir / "music_continuous_mouse_trajectory_umap_3d.png",
            baseline_seconds=float(baseline_seconds),
            response_seconds=music_response_seconds,
        )
    temporal_plot = comparison_plot or combined_plot or per_mouse_plot or temporal_plot_2d
    return {
        "n_samples": int(len(work)),
        "n_features": int(len(visual_feature_cols)),
        "n_source_features": int(len(feature_cols)),
        "n_neighbors": effective_neighbors,
        "min_dist": float(min_dist),
        "label_col": label_col,
        "group_counts": {str(k): int(v) for k, v in groups.value_counts().items()},
        "coordinates_csv": str(coordinates_path),
        "coordinates_3d_csv": str(coordinates_3d_path) if coordinates_3d_path else None,
        "transform_model": str(transform_path),
        "plot": plot_base64,
        "plot_3d": plot_3d,
        "temporal_plot": temporal_plot,
        "combined_plot": combined_plot,
        "per_mouse_plot": per_mouse_plot,
        "comparison_plot": comparison_plot,
        "music_continuous_trajectory": music_continuous_trajectory,
        "view_mode": view_mode,
        "temporal_plot_2d": temporal_plot_2d,
        "time_logic": "Each point is one observed window. Marker shape encodes baseline versus immobility and color encodes time; no trajectory lines are drawn.",
    }


def load_compatible_umap():
    """Load UMAP 0.5.x with the scikit-learn 1.8 argument rename patched locally."""
    try:
        from umap import UMAP
        import umap.distances as umap_distances
        import umap.umap_ as umap_module
        from sklearn.metrics import pairwise_distances as sklearn_pairwise_distances
        from sklearn.utils.validation import check_array as sklearn_check_array
    except ImportError as exc:
        raise RuntimeError("UMAP dependency is missing. Install umap-learn.") from exc

    def compatible_check_array(*args, **kwargs):
        if "force_all_finite" in kwargs and "ensure_all_finite" not in kwargs:
            kwargs["ensure_all_finite"] = kwargs.pop("force_all_finite")
        return sklearn_check_array(*args, **kwargs)

    def compatible_pairwise_distances(*args, **kwargs):
        if "force_all_finite" in kwargs and "ensure_all_finite" not in kwargs:
            kwargs["ensure_all_finite"] = kwargs.pop("force_all_finite")
        return sklearn_pairwise_distances(*args, **kwargs)

    umap_module.check_array = compatible_check_array
    umap_module.pairwise_distances = compatible_pairwise_distances
    umap_distances.pairwise_distances = compatible_pairwise_distances
    return UMAP


def _plot_legacy_segmented_immobility_umap(coordinates: pd.DataFrame, path: Path) -> str | None:
    required = {"UMAP1", "UMAP2", "behavior_event_id", "time_from_event_onset_s"}
    if not required.issubset(coordinates.columns):
        return None
    states = coordinates.get("behavior", coordinates.get("label", pd.Series("unknown", index=coordinates.index))).astype(str)
    states = states.replace({"pleasure": "immobility", "music": "immobility", "0": "baseline", "1": "immobility"})
    plot_df = coordinates.copy()
    plot_df["state"] = states
    immobility = plot_df.loc[plot_df["state"] == "immobility"].copy()
    baseline = plot_df.loc[plot_df["state"] == "baseline"].copy()
    if immobility.empty:
        return None

    fig, ax = plt.subplots(figsize=(7.0, 5.4))
    if not baseline.empty:
        ax.scatter(
            baseline["UMAP1"], baseline["UMAP2"], s=22, alpha=0.28,
            color="#2563eb", edgecolor="none", label="baseline",
        )
    progress = pd.to_numeric(immobility.get("event_progress"), errors="coerce").clip(0, 1)
    if progress.isna().all():
        elapsed = pd.to_numeric(immobility["time_from_event_onset_s"], errors="coerce").fillna(0)
        progress = elapsed / max(float(elapsed.max()), 1e-9)
    points = ax.scatter(
        immobility["UMAP1"], immobility["UMAP2"], c=progress, cmap="plasma",
        vmin=0, vmax=1, s=25, alpha=0.42, edgecolor="none", label="immobility windows",
    )
    immobility["progress_bin"] = pd.cut(
        progress,
        bins=[-0.001, 0.2, 0.4, 0.6, 0.8, 1.001],
        labels=["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"],
    )
    centroids = (
        immobility.dropna(subset=["progress_bin"])
        .groupby("progress_bin", observed=True)[["UMAP1", "UMAP2"]]
        .mean()
        .reset_index()
    )
    if len(centroids) > 1:
        ax.plot(centroids["UMAP1"], centroids["UMAP2"], color="#172554", linewidth=2.2, alpha=0.9)
    for index, row in centroids.iterrows():
        marker = "*" if index == 0 else ("s" if index == len(centroids) - 1 else "o")
        ax.scatter(
            row["UMAP1"], row["UMAP2"], marker=marker, s=100 if marker == "*" else 52,
            color="#ffffff", edgecolor="#172554", linewidth=1.4, zorder=5,
        )
        ax.annotate(str(row["progress_bin"]), (row["UMAP1"], row["UMAP2"]), xytext=(5, 5), textcoords="offset points", fontsize=7)
    colorbar = fig.colorbar(points, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Normalized progress within each immobility interval")
    ax.plot([], [], color="#172554", linewidth=2.2, label="progress-bin centroid path")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title("Stroking–Immobility module: summarized temporal UMAP")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig_to_base64_and_file(fig, path)


def plot_segmented_immobility_umap(
    coordinates: pd.DataFrame,
    path: Path,
    dataset_name: str = "Experimental",
) -> str | None:
    """Plot one time-ordered UMAP trajectory per mouse without hiding interval gaps."""
    required = {"UMAP1", "UMAP2", "mouse_id", "bin_start_s", "behavior_event_id"}
    if not required.issubset(coordinates.columns):
        return None
    plot_df = coordinates.copy()
    states = plot_df.get(
        "behavior",
        plot_df.get("label", pd.Series("unknown", index=plot_df.index)),
    ).astype(str)
    plot_df["state"] = states.replace(
        {"pleasure": "immobility", "music": "immobility", "0": "baseline", "1": "immobility"}
    )
    plot_df["bin_start_s"] = pd.to_numeric(plot_df["bin_start_s"], errors="coerce")
    plot_df = plot_df.dropna(subset=["bin_start_s", "UMAP1", "UMAP2"])
    mice = sorted(plot_df["mouse_id"].dropna().astype(str).unique())
    if not mice:
        return None

    ncols = min(3, len(mice))
    nrows = int(np.ceil(len(mice) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(5.1 * ncols, 4.5 * nrows),
        squeeze=False,
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    axes_flat = axes.ravel()
    prepared: dict[str, pd.DataFrame] = {}
    all_aligned_times: list[np.ndarray] = []
    for mouse in mice:
        sub = plot_df.loc[plot_df["mouse_id"].astype(str) == mouse].sort_values("bin_start_s").copy()
        baseline = sub.loc[sub["state"] == "baseline"]
        transition = (
            float(baseline["bin_start_s"].max())
            if not baseline.empty
            else float(sub["bin_start_s"].min())
        )
        sub["time_from_transition_s"] = sub["bin_start_s"] - transition
        prepared[mouse] = sub
        all_aligned_times.append(sub["time_from_transition_s"].to_numpy(dtype=float))
    combined_times = np.concatenate(all_aligned_times)
    vmin = float(np.nanmin(combined_times))
    vmax = float(np.nanmax(combined_times))
    if np.isclose(vmin, vmax):
        vmax = vmin + 1.0
    norm = plt.Normalize(vmin, vmax)
    cmap = plt.get_cmap("coolwarm")
    points = None
    for ax, mouse in zip(axes_flat, mice):
        sub = prepared[mouse]
        previous_last = None
        for _, event in sub.groupby("behavior_event_id", sort=False):
            event = event.sort_values("bin_start_s")
            smoothing_window = min(5, len(event))
            smooth = event[["UMAP1", "UMAP2"]].rolling(
                window=smoothing_window,
                center=True,
                min_periods=1,
            ).mean()
            if previous_last is not None:
                ax.plot(
                    [previous_last["UMAP1"], smooth.iloc[0]["UMAP1"]],
                    [previous_last["UMAP2"], smooth.iloc[0]["UMAP2"]],
                    color="#94a3b8",
                    linestyle="--",
                    linewidth=1.0,
                    alpha=0.75,
                )
            if len(event) > 1:
                ax.plot(
                    smooth["UMAP1"],
                    smooth["UMAP2"],
                    color="#1e3a8a",
                    linewidth=2.2,
                    alpha=0.92,
                )
            previous_last = smooth.iloc[-1]
        points = ax.scatter(
            sub["UMAP1"],
            sub["UMAP2"],
            c=sub["time_from_transition_s"],
            cmap=cmap,
            norm=norm,
            s=np.where(sub["state"].eq("baseline"), 28, 40),
            alpha=0.55,
            edgecolor="none",
            zorder=3,
        )
        first = sub.iloc[0]
        last = sub.iloc[-1]
        ax.scatter(
            first["UMAP1"], first["UMAP2"], marker="s", s=70,
            facecolor="white", edgecolor="#1e3a8a", linewidth=1.4, zorder=5,
        )
        ax.scatter(
            last["UMAP1"], last["UMAP2"], marker="*", s=120,
            facecolor="#d62728", edgecolor="white", linewidth=0.7, zorder=5,
        )
        ax.set_title(f"Mouse {mouse}")
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes_flat[len(mice):]:
        ax.axis("off")
    if points is not None:
        colorbar = fig.colorbar(points, ax=axes_flat[:len(mice)].tolist(), fraction=0.025, pad=0.02)
        colorbar.set_label("Time relative to last baseline window (s): before < 0, after > 0")
    axes_flat[0].plot([], [], color="#1e3a8a", linewidth=2.2, label="smoothed path within one BORIS interval")
    axes_flat[0].plot([], [], color="#94a3b8", linestyle="--", linewidth=1.0, label="gap between intervals")
    axes_flat[0].scatter([], [], marker="s", s=55, facecolor="white", edgecolor="#1e3a8a", label="trajectory start")
    axes_flat[0].scatter([], [], marker="*", s=80, facecolor="#d62728", edgecolor="white", label="trajectory end")
    axes_flat[0].legend(frameon=False, fontsize=7, loc="best")
    fig.suptitle(
        f"{dataset_name}: per-mouse facial-state trajectories",
        y=1.02,
    )
    return fig_to_base64_and_file(fig, path)


def plot_mouse_temporal_umap_3d(coordinates: pd.DataFrame, path: Path) -> str | None:
    required = {"UMAP1", "UMAP2", "UMAP3", "mouse_id", "bin_start_s", "behavior_event_id"}
    if not required.issubset(coordinates.columns):
        return None
    plot_df = coordinates.copy()
    states = plot_df.get(
        "behavior",
        plot_df.get("label", pd.Series("unknown", index=plot_df.index)),
    ).astype(str)
    plot_df["state"] = states.replace(
        {"pleasure": "immobility", "music": "immobility", "0": "baseline", "1": "immobility"}
    )
    plot_df["bin_start_s"] = pd.to_numeric(plot_df["bin_start_s"], errors="coerce")
    plot_df = plot_df.dropna(subset=["bin_start_s", "UMAP1", "UMAP2", "UMAP3"])
    mice = sorted(plot_df["mouse_id"].dropna().astype(str).unique())
    if not mice:
        return None

    prepared: dict[str, pd.DataFrame] = {}
    aligned_times: list[np.ndarray] = []
    for mouse in mice:
        sub = plot_df.loc[plot_df["mouse_id"].astype(str) == mouse].sort_values("bin_start_s").copy()
        baseline = sub.loc[sub["state"] == "baseline"]
        transition = (
            float(baseline["bin_start_s"].max())
            if not baseline.empty
            else float(sub["bin_start_s"].min())
        )
        sub["time_from_transition_s"] = sub["bin_start_s"] - transition
        prepared[mouse] = sub
        aligned_times.append(sub["time_from_transition_s"].to_numpy(dtype=float))
    times = np.concatenate(aligned_times)
    vmin = float(np.nanmin(times))
    vmax = float(np.nanmax(times))
    if np.isclose(vmin, vmax):
        vmax = vmin + 1.0
    norm = plt.Normalize(vmin, vmax)
    cmap = plt.get_cmap("coolwarm")

    fig = plt.figure(figsize=(9.0, 7.2), layout="constrained")
    ax = fig.add_subplot(111, projection="3d")
    for mouse in mice:
        sub = prepared[mouse]
        for state, marker, color in [
            ("baseline", "o", "#2563eb"),
            ("immobility", "^", "#dc2626"),
        ]:
            state_points = sub.loc[sub["state"] == state]
            if state_points.empty:
                continue
            time_fraction = norm(state_points["time_from_transition_s"].to_numpy(dtype=float))
            point_sizes = 28.0 + 46.0 * time_fraction
            ax.scatter(
                state_points["UMAP1"], state_points["UMAP2"], state_points["UMAP3"],
                color=color, marker=marker, s=point_sizes, alpha=0.68,
                edgecolor="white", linewidth=0.45, depthshade=False,
            )
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_zlabel("UMAP 3")
    ax.view_init(elev=23, azim=-58)
    ax.scatter([], [], [], marker="o", s=42, color="#2563eb", edgecolor="white", label="baseline window")
    ax.scatter([], [], [], marker="^", s=52, color="#dc2626", edgecolor="white", label="immobility window")
    ax.scatter([], [], [], marker="o", s=28, color="#64748b", alpha=0.55, label="earlier window (smaller)")
    ax.scatter([], [], [], marker="o", s=74, color="#64748b", alpha=0.75, label="later window (larger)")
    ax.legend(frameon=False, fontsize=8, loc="best")
    ax.set_title("Combined 3D facial states over time: all mice")
    return fig_to_base64_and_file(fig, path)


def plot_per_mouse_umap_3d_scatter(
    coordinates: pd.DataFrame,
    path: Path,
    include_combined: bool = False,
) -> str | None:
    required = {"UMAP1", "UMAP2", "UMAP3", "mouse_id", "bin_start_s"}
    if not required.issubset(coordinates.columns):
        return None
    plot_df = coordinates.copy()
    states = plot_df.get(
        "behavior",
        plot_df.get("label", pd.Series("unknown", index=plot_df.index)),
    ).astype(str)
    plot_df["state"] = states.replace(
        {"pleasure": "immobility", "music": "immobility", "0": "baseline", "1": "immobility"}
    )
    plot_df["bin_start_s"] = pd.to_numeric(plot_df["bin_start_s"], errors="coerce")
    plot_df = plot_df.dropna(subset=["bin_start_s", "UMAP1", "UMAP2", "UMAP3"])
    mice = sorted(plot_df["mouse_id"].dropna().astype(str).unique())
    if not mice:
        return None

    prepared: dict[str, pd.DataFrame] = {}
    aligned_times: list[np.ndarray] = []
    for mouse in mice:
        sub = plot_df.loc[plot_df["mouse_id"].astype(str) == mouse].sort_values("bin_start_s").copy()
        baseline = sub.loc[sub["state"] == "baseline"]
        transition = (
            float(baseline["bin_start_s"].max())
            if not baseline.empty
            else float(sub["bin_start_s"].min())
        )
        sub["time_from_transition_s"] = sub["bin_start_s"] - transition
        prepared[mouse] = sub
        aligned_times.append(sub["time_from_transition_s"].to_numpy(dtype=float))
    times = np.concatenate(aligned_times)
    vmin = float(np.nanmin(times))
    vmax = float(np.nanmax(times))
    if np.isclose(vmin, vmax):
        vmax = vmin + 1.0
    norm = plt.Normalize(vmin, vmax)

    panel_names = list(mice) + (["All CTRL mice"] if include_combined else [])
    panel_data = {mouse: prepared[mouse] for mouse in mice}
    if include_combined:
        panel_data["All CTRL mice"] = pd.concat(prepared.values(), ignore_index=True)
    ncols = 2 if include_combined else min(3, len(panel_names))
    nrows = int(np.ceil(len(panel_names) / ncols))
    fig = plt.figure(figsize=(5.3 * ncols, 4.8 * nrows), layout="constrained")
    axes = [fig.add_subplot(nrows, ncols, index + 1, projection="3d") for index in range(len(panel_names))]
    xlim = (float(plot_df["UMAP1"].min()), float(plot_df["UMAP1"].max()))
    ylim = (float(plot_df["UMAP2"].min()), float(plot_df["UMAP2"].max()))
    zlim = (float(plot_df["UMAP3"].min()), float(plot_df["UMAP3"].max()))
    for ax, panel_name in zip(axes, panel_names):
        sub = panel_data[panel_name]
        for state, marker, color in [
            ("baseline", "o", "#2563eb"),
            ("immobility", "^", "#dc2626"),
        ]:
            state_points = sub.loc[sub["state"] == state]
            if state_points.empty:
                continue
            time_fraction = norm(state_points["time_from_transition_s"].to_numpy(dtype=float))
            sizes = 28.0 + 46.0 * time_fraction
            ax.scatter(
                state_points["UMAP1"], state_points["UMAP2"], state_points["UMAP3"],
                color=color, marker=marker, s=sizes, alpha=0.72,
                edgecolor="white", linewidth=0.45, depthshade=False,
            )
        ax.set_title(panel_name if panel_name == "All CTRL mice" else f"Mouse {panel_name}")
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        ax.set_zlabel("UMAP 3")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_zlim(*zlim)
        ax.view_init(elev=23, azim=-58)
    axes[0].scatter([], [], [], marker="o", s=42, color="#2563eb", edgecolor="white", label="baseline window")
    axes[0].scatter([], [], [], marker="^", s=52, color="#dc2626", edgecolor="white", label="immobility window")
    axes[0].scatter([], [], [], marker="o", s=28, color="#64748b", alpha=0.55, label="earlier window (smaller)")
    axes[0].scatter([], [], [], marker="o", s=74, color="#64748b", alpha=0.75, label="later window (larger)")
    axes[0].legend(frameon=False, fontsize=7, loc="best")
    fig.suptitle(
        "Shared 3D Z-score UMAP: individual mice and pooled CTRL"
        if include_combined
        else "Shared 3D Z-score UMAP: each mouse shown separately"
    )
    return fig_to_base64_and_file(fig, path)


def plot_music_mouse_trajectory_umap_3d(
    coordinates: pd.DataFrame,
    path: Path,
    baseline_seconds: float,
    response_seconds: float | None,
) -> dict[str, Any]:
    """Plot one continuous baseline-to-music trajectory for every mouse."""
    required = {
        "video_id",
        "mouse_id",
        "behavior",
        "event_progress",
        "UMAP1",
        "UMAP2",
        "UMAP3",
    }
    missing = sorted(required.difference(coordinates.columns))
    if missing:
        return {"plot": "", "reason": "Missing columns: " + ", ".join(missing)}

    work = coordinates.copy()
    work["behavior_norm"] = (
        work["behavior"].astype(str).str.strip().str.lower()
    )
    work = work.loc[work["behavior_norm"].isin(["baseline", "music"])].copy()
    dimensions = ["UMAP1", "UMAP2", "UMAP3"]
    for column in ["event_progress", *dimensions]:
        work[column] = pd.to_numeric(work[column], errors="coerce")
    work = work.dropna(
        subset=["video_id", "mouse_id", "event_progress", *dimensions]
    )
    if work.empty:
        return {"plot": "", "reason": "No valid baseline/music UMAP windows."}

    phase_grid = {
        "baseline": np.linspace(0.0, 1.0, 31),
        "music": np.linspace(0.0, 1.0, 61),
    }

    def interpolate_phase(
        phase_table: pd.DataFrame,
        target: np.ndarray,
    ) -> np.ndarray | None:
        ordered = (
            phase_table.groupby("event_progress", as_index=False)[dimensions]
            .mean()
            .sort_values("event_progress")
        )
        source_progress = ordered["event_progress"].to_numpy(dtype=float)
        values = ordered[dimensions].to_numpy(dtype=float)
        finite = np.isfinite(source_progress) & np.isfinite(values).all(axis=1)
        source_progress = source_progress[finite]
        values = values[finite]
        if len(source_progress) == 0:
            return None
        if len(source_progress) == 1:
            return np.repeat(values, len(target), axis=0)
        return np.column_stack(
            [
                np.interp(
                    target,
                    source_progress,
                    values[:, dimension_index],
                )
                for dimension_index in range(len(dimensions))
            ]
        )

    trajectory_rows: list[dict[str, object]] = []
    for mouse_id, mouse_table in work.groupby("mouse_id", sort=True):
        video_trajectories: dict[str, list[np.ndarray]] = {
            "baseline": [],
            "music": [],
        }
        for _, video_table in mouse_table.groupby("video_id", sort=True):
            interpolated: dict[str, np.ndarray] = {}
            for phase in ["baseline", "music"]:
                phase_table = video_table.loc[
                    video_table["behavior_norm"].eq(phase)
                ]
                phase_values = interpolate_phase(
                    phase_table,
                    phase_grid[phase],
                )
                if phase_values is not None:
                    interpolated[phase] = phase_values
            if {"baseline", "music"}.issubset(interpolated):
                for phase in ["baseline", "music"]:
                    video_trajectories[phase].append(interpolated[phase])
        if not all(video_trajectories.values()):
            continue
        for phase in ["baseline", "music"]:
            mouse_values = np.nanmean(
                np.stack(video_trajectories[phase], axis=0),
                axis=0,
            )
            timeline = (
                np.linspace(-1.0, 0.0, len(mouse_values))
                if phase == "baseline"
                else np.linspace(0.0, 1.0, len(mouse_values))
            )
            for index, values in enumerate(mouse_values):
                trajectory_rows.append(
                    {
                        "mouse_id": str(mouse_id),
                        "phase": phase,
                        "phase_progress": float(phase_grid[phase][index]),
                        "timeline": float(timeline[index]),
                        "n_videos": int(len(video_trajectories[phase])),
                        **{
                            dimension: float(values[dimension_index])
                            for dimension_index, dimension in enumerate(dimensions)
                        },
                    }
                )
    trajectory = pd.DataFrame(trajectory_rows)
    if trajectory.empty:
        return {
            "plot": "",
            "reason": "No mouse had both usable baseline and music windows.",
        }
    trajectory_path = path.with_name("music_continuous_umap_mouse_trajectories.csv")
    trajectory.to_csv(trajectory_path, index=False, encoding="utf-8-sig")

    from matplotlib.lines import Line2D
    from scipy.ndimage import gaussian_filter1d

    mice = sorted(trajectory["mouse_id"].unique())
    palette = plt.get_cmap("tab10")
    fig = plt.figure(figsize=(12.0, 6.5))
    timeline_ax = fig.add_axes([0.08, 0.88, 0.84, 0.08])
    timeline_ax.set_xlim(0, 1)
    timeline_ax.set_ylim(0, 1)
    timeline_ax.axis("off")
    onset_x = 0.34
    timeline_y = 0.45
    timeline_ax.plot(
        [0.04, onset_x],
        [timeline_y, timeline_y],
        color="#64748b",
        linestyle="--",
        linewidth=2.0,
    )
    timeline_ax.plot(
        [onset_x, 0.96],
        [timeline_y, timeline_y],
        color="#111827",
        linewidth=2.6,
    )
    timeline_ax.scatter(
        [0.04, onset_x, 0.65, 0.96],
        [timeline_y] * 4,
        s=[22, 40, 22, 28],
        color=["#64748b", "#111827", "#111827", "#111827"],
        zorder=3,
    )
    response_label = (
        f"{response_seconds:g} s"
        if response_seconds is not None
        else "selected music end"
    )
    timeline_ax.text(
        0.04,
        0.08,
        f"baseline start\n−{baseline_seconds:g} s",
        ha="center",
        va="top",
        fontsize=8,
    )
    timeline_ax.text(
        onset_x,
        0.08,
        "music onset\n0 s",
        ha="center",
        va="top",
        fontsize=8,
        weight="bold",
    )
    timeline_ax.text(
        0.65,
        0.08,
        "music 50%",
        ha="center",
        va="top",
        fontsize=8,
    )
    timeline_ax.text(
        0.96,
        0.08,
        response_label,
        ha="center",
        va="top",
        fontsize=8,
    )

    fig.text(
        0.31,
        0.80,
        "Continuous baseline-to-music facial-state trajectory\n"
        "one trajectory per mouse",
        ha="center",
        va="center",
        fontsize=11,
    )
    ax = fig.add_axes([0.03, 0.05, 0.57, 0.70], projection="3d")
    time_ax = fig.add_axes([0.66, 0.15, 0.30, 0.52])
    mouse_handles: list[Line2D] = []
    for mouse_index, mouse_id in enumerate(mice):
        color = palette(mouse_index % 10)
        mouse = trajectory.loc[trajectory["mouse_id"].eq(mouse_id)]
        baseline = mouse.loc[mouse["phase"].eq("baseline")].sort_values(
            "phase_progress"
        )
        music = mouse.loc[mouse["phase"].eq("music")].sort_values(
            "phase_progress"
        )
        if baseline.empty or music.empty:
            continue
        baseline_values = gaussian_filter1d(
            baseline[dimensions].to_numpy(dtype=float),
            sigma=1.2,
            axis=0,
            mode="nearest",
        )
        music_values = gaussian_filter1d(
            music[dimensions].to_numpy(dtype=float),
            sigma=1.8,
            axis=0,
            mode="nearest",
        )
        ax.plot(
            baseline_values[:, 0],
            baseline_values[:, 1],
            baseline_values[:, 2],
            color=color,
            linestyle="--",
            linewidth=1.6,
            alpha=0.75,
        )
        connected = np.vstack([baseline_values[-1], music_values])
        ax.plot(
            connected[:, 0],
            connected[:, 1],
            connected[:, 2],
            color=color,
            linewidth=2.2,
            alpha=0.92,
        )
        ax.scatter(
            [baseline_values[0, 0], music_values[0, 0], music_values[-1, 0]],
            [baseline_values[0, 1], music_values[0, 1], music_values[-1, 1]],
            [baseline_values[0, 2], music_values[0, 2], music_values[-1, 2]],
            s=[18, 28, 34],
            color=[color, color, color],
            edgecolor="white",
            linewidth=0.5,
            depthshade=False,
        )
        baseline_center = np.mean(baseline_values, axis=0)
        baseline_distance = np.sqrt(
            np.square(baseline_values - baseline_center).sum(axis=1)
        )
        music_distance = np.sqrt(
            np.square(music_values - baseline_center).sum(axis=1)
        )
        baseline_time = np.linspace(-1.0, 0.0, len(baseline_distance))
        music_time = np.linspace(0.0, 1.0, len(music_distance))
        time_ax.plot(
            baseline_time,
            baseline_distance,
            color=color,
            linestyle="--",
            linewidth=1.3,
            alpha=0.72,
        )
        time_ax.plot(
            np.r_[baseline_time[-1], music_time],
            np.r_[baseline_distance[-1], music_distance],
            color=color,
            linewidth=1.9,
            alpha=0.90,
        )
        mouse_handles.append(
            Line2D([0], [0], color=color, linewidth=2.2, label=str(mouse_id))
        )
    style_handles = [
        Line2D(
            [0],
            [0],
            color="#64748b",
            linestyle="--",
            linewidth=1.8,
            label="baseline",
        ),
        Line2D(
            [0],
            [0],
            color="#111827",
            linewidth=2.2,
            label="music",
        ),
    ]
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_zlabel("UMAP 3")
    ax.view_init(elev=23, azim=-58)
    ax.grid(True, alpha=0.15)
    time_ax.axvline(0, color="#111827", linestyle=":", linewidth=1.0)
    time_ax.set_xlim(-1.0, 1.0)
    time_ax.set_xticks(
        [-1.0, 0.0, 0.5, 1.0],
        [
            f"−{baseline_seconds:g} s",
            "music\nonset",
            "music\n50%",
            "music\nend",
        ],
    )
    time_ax.set_xlabel("Normalized event time")
    time_ax.set_ylabel("UMAP distance from each mouse's baseline center")
    time_ax.set_title("Time-resolved facial-state displacement", fontsize=10)
    time_ax.spines[["top", "right"]].set_visible(False)
    time_ax.grid(axis="y", alpha=0.16)
    time_ax.legend(
        handles=mouse_handles + style_handles,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.02),
        frameon=False,
        fontsize=7,
    )
    plot = fig_to_base64_and_file(fig, path)
    return {
        "plot": plot,
        "trajectory_csv": str(trajectory_path),
        "n_mice": int(len(mice)),
        "n_points_per_mouse": int(31 + 61),
        "baseline_seconds": float(baseline_seconds),
        "response_seconds": (
            float(response_seconds) if response_seconds is not None else None
        ),
        "time_logic": (
            "Each mouse is averaged across its videos after phase-wise time "
            "interpolation. Baseline is dashed and music is solid."
        ),
    }


def prepare_dataset(
    input_dir: Path,
    output_dir: Path,
    label_filename: str,
    feature_mode: str,
    bin_seconds: float,
    response_behavior: str = "pleasure",
    analysis_mode: str = "stroking",
    baseline_seconds: float = 30.0,
    music_response_seconds: float | None = None,
    pcutoff: float = preprocessing_pipe.LIKELIHOOD_THRESHOLD,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], Path]:
    # Independent test runs are nested below a run-specific directory.  The
    # intermediate ``04_test_preprocessing`` folder may not exist yet when a
    # completed CTRL model is reused, so create the complete path.
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_metrics, binned = preprocessing_pipe.build_frame_and_bin_tables(
        input_dir,
        output_dir,
        label_file=label_filename,
        subject_pattern="",
        bin_seconds=float(bin_seconds),
        response_behavior=response_behavior,
        analysis_mode=analysis_mode,
        baseline_seconds=float(baseline_seconds),
        music_response_seconds=music_response_seconds,
        pcutoff=float(pcutoff),
    )
    corrected, raw_features, bc_features, z_features = preprocessing_pipe.baseline_correct_bins(
        binned,
        output_dir,
    )
    if feature_mode == "raw":
        parameter_table, suggested = corrected, raw_features
        parameter_csv = output_dir / "binned_features_baseline_corrected.csv"
    elif feature_mode == "zscore":
        parameter_table, suggested = corrected, z_features
        parameter_csv = output_dir / "binned_features_baseline_corrected.csv"
    else:
        parameter_table, suggested = corrected, bc_features
        parameter_csv = output_dir / "binned_features_baseline_corrected.csv"
    feature_cols = select_pipeline_features(parameter_table, feature_mode, suggested)
    pd.DataFrame({"feature": feature_cols}).to_csv(
        output_dir / "pipeline_feature_set.csv", index=False, encoding="utf-8-sig"
    )
    return frame_metrics, parameter_table, feature_cols, parameter_csv


def _dlc_frame_count(csv_path: Path) -> int:
    """Count DLC data rows without loading the full coordinate table twice."""
    with csv_path.open("rb") as handle:
        line_count = sum(1 for line in handle if line.strip())
    frame_count = max(0, line_count - 3)
    if frame_count <= 0:
        raise ValueError(f"No DLC coordinate frames were found in {csv_path.name}.")
    return frame_count


def create_unlabeled_continuous_boris(
    dlc_paths: list[Path],
    output_path: Path,
    baseline_seconds: float,
    fps: float,
    video_metadata: pd.DataFrame | None = None,
) -> Path:
    """Create internal intervals for full-video inference without true labels.

    The generated table is only an implementation bridge into the established
    preprocessing code.  Its post-baseline interval is explicitly named
    ``continuous_unlabeled`` and must never be used as ground truth.
    """
    baseline_seconds = float(baseline_seconds)
    fps = float(fps)
    if not np.isfinite(baseline_seconds) or baseline_seconds <= 0:
        raise ValueError("Unlabeled-video baseline duration must be greater than 0 seconds.")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Unlabeled-video FPS must be greater than 0.")

    metadata_by_video: dict[str, tuple[str, str]] = {}
    if video_metadata is not None and "video_id" in video_metadata.columns:
        metadata_cols = [
            column
            for column in ["video_id", "mouse_id", "trial_id"]
            if column in video_metadata.columns
        ]
        for _, row in video_metadata[metadata_cols].drop_duplicates("video_id").iterrows():
            video_id = str(row["video_id"])
            metadata_by_video[video_id] = (
                str(row.get("mouse_id", video_id)),
                str(row.get("trial_id", "")),
            )

    rows: list[dict[str, Any]] = []
    for csv_path in dlc_paths:
        video_id = preprocessing_pipe.dlc_video_stem(csv_path)
        frame_count = _dlc_frame_count(csv_path)
        duration_s = frame_count / fps
        if duration_s <= baseline_seconds:
            raise ValueError(
                f"{video_id}: video duration is {duration_s:.2f} s, which is not longer "
                f"than the requested {baseline_seconds:g} s baseline. Check FPS or shorten baseline."
            )
        if video_id in metadata_by_video:
            mouse_id, trial_id = metadata_by_video[video_id]
        else:
            mouse_id, trial_id = preprocessing_pipe.parse_mouse_trial(video_id)
        subject = f"{mouse_id}_{trial_id}" if trial_id and trial_id not in mouse_id else mouse_id
        common = {
            "Observation id": video_id,
            "Media file name": f"{video_id}.mp4",
            "Subject": subject,
            "FPS (frame/s)": fps,
        }
        rows.extend(
            [
                {
                    **common,
                    "Behavior": "baseline",
                    "Start (s)": 0.0,
                    "Stop (s)": baseline_seconds,
                },
                {
                    **common,
                    "Behavior": "continuous_unlabeled",
                    "Start (s)": baseline_seconds,
                    "Stop (s)": duration_s,
                },
            ]
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path


def prepare_unlabeled_continuous_dataset(
    input_dir: Path,
    output_dir: Path,
    dlc_paths: list[Path],
    feature_mode: str,
    bin_seconds: float,
    baseline_seconds: float,
    fps: float,
    pcutoff: float,
    video_metadata: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], Path, Path]:
    """Run the normal feature pipeline on an entire video without BORIS labels."""
    synthetic_boris = create_unlabeled_continuous_boris(
        dlc_paths,
        input_dir / "internal_unlabeled_continuous_intervals.csv",
        baseline_seconds,
        fps,
        video_metadata=video_metadata,
    )
    frame_metrics, parameter_table, feature_cols, parameter_csv = prepare_dataset(
        input_dir,
        output_dir,
        synthetic_boris.name,
        feature_mode,
        bin_seconds,
        response_behavior="continuous_unlabeled",
        analysis_mode="stroking",
        baseline_seconds=baseline_seconds,
        music_response_seconds=None,
        pcutoff=pcutoff,
    )
    parameter_table["annotation_available"] = False
    parameter_table["analysis_phase"] = np.where(
        parameter_table["behavior"].astype(str).eq("baseline"),
        "baseline_reference",
        "unlabeled_video",
    )
    parameter_table.to_csv(parameter_csv, index=False, encoding="utf-8-sig")
    return frame_metrics, parameter_table, feature_cols, parameter_csv, synthetic_boris


def resolve_locked_test_settings(
    source_analysis_mode: str,
    requested_test_analysis_mode: str,
    response_behavior: str,
    source_baseline_seconds: float,
    source_music_response_seconds: float | None,
    requested_baseline_seconds: float | None,
    requested_music_response_seconds: float | None,
) -> dict[str, Any]:
    """Resolve preprocessing settings for a frozen model's independent test set."""
    source_mode = str(source_analysis_mode).strip().lower()
    if source_mode not in {"stroking", "music"}:
        raise ValueError("Source analysis mode must be stroking or music.")
    requested_mode = str(requested_test_analysis_mode or "same").strip().lower()
    test_mode = source_mode if requested_mode in {"", "same"} else requested_mode
    if test_mode not in {"stroking", "music"}:
        raise ValueError("Test stimulus type must be same, stroking, or music.")

    if test_mode == "music":
        resolved_response = "music"
        baseline_seconds = (
            float(requested_baseline_seconds)
            if requested_baseline_seconds is not None
            else float(source_baseline_seconds if source_mode == "music" else 30.0)
        )
        if not np.isfinite(baseline_seconds) or baseline_seconds <= 0:
            raise ValueError("Music test baseline duration must be greater than 0 seconds.")
        response_seconds = requested_music_response_seconds
        if response_seconds is None and source_mode == "music":
            response_seconds = source_music_response_seconds
        if response_seconds is not None:
            response_seconds = float(response_seconds)
            if not np.isfinite(response_seconds) or response_seconds <= 0:
                response_seconds = None
    else:
        resolved_response = str(response_behavior).strip().lower()
        if resolved_response not in {"pleasure", "stroking"}:
            raise ValueError(
                "A Stroking test set must use a BORIS response label of pleasure or stroking."
            )
        baseline_seconds = float(source_baseline_seconds)
        response_seconds = None

    return {
        "source_analysis_mode": source_mode,
        "test_analysis_mode": test_mode,
        "response_behavior": resolved_response,
        "baseline_seconds": baseline_seconds,
        "music_response_seconds": response_seconds,
        "cross_stimulus": bool(test_mode != source_mode),
    }


def plot_binary_confusion_matrix(
    cm: np.ndarray,
    path: Path,
    title: str,
    response_label: str = "immobility",
    predicted_response_label: str | None = None,
) -> str:
    predicted_response_label = predicted_response_label or response_label
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    image = ax.imshow(cm, cmap="Blues")
    for row in range(2):
        for column in range(2):
            ax.text(column, row, str(int(cm[row, column])), ha="center", va="center", fontsize=14)
    ax.set_xticks([0, 1], ["baseline", predicted_response_label])
    ax.set_yticks([0, 1], ["baseline", response_label])
    ax.set_xlabel("Predicted CTRL-defined state")
    ax.set_ylabel("BORIS label")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig_to_base64_and_file(fig, path)


def plot_test_probability_curve(
    predictions: pd.DataFrame,
    path: Path,
    response_label: str = "immobility",
    dataset_name: str = "Experimental",
    model_state_label: str | None = None,
) -> tuple[str, pd.DataFrame]:
    model_state_label = model_state_label or response_label
    plot_df = predictions.copy()
    if "time_from_event_onset_s" in plot_df.columns:
        relative = pd.to_numeric(plot_df["time_from_event_onset_s"], errors="coerce")
        duration = pd.to_numeric(plot_df.get("event_stop_s"), errors="coerce") - pd.to_numeric(
            plot_df.get("event_start_s"), errors="coerce"
        )
        plot_df["aligned_segment_time_s"] = np.where(
            plot_df["true_label"] == 1,
            relative,
            relative - duration,
        )
    else:
        plot_df["aligned_segment_time_s"] = np.nan
        for _, indices in plot_df.groupby("video_id", sort=False).groups.items():
            sub = plot_df.loc[indices]
            immobile_times = pd.to_numeric(
                sub.loc[sub["true_label"] == 1, "bin_start_s"], errors="coerce"
            ).dropna()
            onset = float(immobile_times.min()) if len(immobile_times) else float(
                pd.to_numeric(sub["bin_start_s"], errors="coerce").min()
            )
            plot_df.loc[indices, "aligned_segment_time_s"] = pd.to_numeric(
                sub["bin_start_s"], errors="coerce"
            ) - onset

    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    line_group = "behavior_event_id" if "behavior_event_id" in plot_df.columns else "video_id"
    for _, sub in plot_df.groupby(line_group, sort=True):
        sub = sub.sort_values("aligned_segment_time_s")
        ax.plot(
            sub["aligned_segment_time_s"],
            sub["probability_immobility"],
            color="#93a4bd",
            linewidth=0.8,
            alpha=0.28,
        )
    aggregate = (
        plot_df.dropna(subset=["aligned_segment_time_s"])
        .assign(time_key=lambda x: x["aligned_segment_time_s"].round(6))
        .groupby("time_key")["probability_immobility"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .sort_values("time_key")
    )
    if not aggregate.empty:
        x = aggregate["time_key"].to_numpy(dtype=float)
        mean = aggregate["mean"].to_numpy(dtype=float)
        error = (aggregate["std"] / np.sqrt(aggregate["count"].clip(lower=1))).fillna(0).to_numpy(dtype=float)
        ax.plot(x, mean, color="#2563eb", linewidth=2.4, label=f"{dataset_name} mean ± SEM")
        ax.fill_between(x, mean - error, mean + error, color="#2563eb", alpha=0.18)
    ax.axvline(0, color="#d97706", linestyle="--", linewidth=1.4, label=f"aligned {response_label} onset")
    ax.axhline(0.5, color="#64756f", linestyle=":", linewidth=1.0, label="decision threshold")
    ax.set_xlabel(f"Segment-aligned time (baseline < 0; {response_label} ≥ 0, s)")
    ax.set_ylabel(f"P(CTRL-defined {model_state_label} state)")
    ax.set_title(f"{dataset_name}: CTRL-defined state probability")
    ax.set_ylim(-0.03, 1.03)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    plot_base64 = fig_to_base64_and_file(fig, path)
    return plot_base64, plot_df


def load_ctrl_oof_predictions(
    classifier_result: dict[str, Any],
    ctrl_umap_result: dict[str, Any],
    selected_model: str,
) -> pd.DataFrame:
    """Recover leakage-free CTRL probabilities with the original window metadata."""
    prediction_path = (
        Path(classifier_result["output_dir"])
        / f"predictions_{classifier_core.safe_name(selected_model)}.csv"
    )
    metadata_path = Path(
        ctrl_umap_result.get("coordinates_3d_csv")
        or ctrl_umap_result["coordinates_csv"]
    )
    predictions = pd.read_csv(prediction_path, low_memory=False)
    metadata = pd.read_csv(metadata_path, low_memory=False)
    if "row_index" not in metadata.columns:
        metadata = metadata.reset_index().rename(columns={"index": "row_index"})

    # Classifier prediction row_index is positional within the balanced
    # classifier table. It is not the source row index in the full parameter
    # table/UMAP coordinates. Recover the original row through the manifest;
    # otherwise 1:1 sampling silently assigns OOF probabilities to the wrong
    # windows and can omit later mice entirely.
    manifest_path = (
        Path(classifier_result["output_dir"]).parent
        / "classifier_training_window_manifest.csv"
    )
    prediction_keep = predictions[
        ["row_index", "pred_probability_positive"]
    ].rename(columns={"row_index": "classifier_row_index"})
    prediction_keep["classifier_row_index"] = pd.to_numeric(
        prediction_keep["classifier_row_index"], errors="raise"
    ).astype(int)
    legacy_direct_mapping = False
    if manifest_path.is_file():
        manifest = pd.read_csv(manifest_path, low_memory=False)
        if "_source_row_index" not in manifest.columns:
            raise ValueError(
                "Classifier training-window manifest lacks _source_row_index; "
                "CTRL OOF probabilities cannot be matched safely."
            )
        if "classifier_row_index" not in manifest.columns:
            # Backward compatibility for workflows whose manifests predate the
            # explicit classifier-row column.
            manifest.insert(0, "classifier_row_index", np.arange(len(manifest)))
        manifest["classifier_row_index"] = pd.to_numeric(
            manifest["classifier_row_index"], errors="raise"
        ).astype(int)
        manifest["_source_row_index"] = pd.to_numeric(
            manifest["_source_row_index"], errors="raise"
        ).astype(int)
        mapped = manifest.merge(
            prediction_keep,
            on="classifier_row_index",
            how="inner",
            validate="one_to_one",
        )
        if len(mapped) != len(predictions):
            raise ValueError(
                "CTRL OOF predictions could not be matched one-to-one with the "
                "classifier training-window manifest."
            )
    else:
        # Legacy workflows (before the optional 1:1 sampler was introduced)
        # trained and evaluated every parameter row in its original order.
        # Direct row mapping is safe only when both tables have the same unique
        # row-index set; sampled legacy runs still fail closed.
        metadata_indices = pd.to_numeric(
            metadata["row_index"], errors="raise"
        ).astype(int)
        prediction_indices = prediction_keep["classifier_row_index"]
        safe_direct_mapping = (
            len(prediction_keep) == len(metadata)
            and prediction_indices.is_unique
            and metadata_indices.is_unique
            and set(prediction_indices.tolist()) == set(metadata_indices.tolist())
        )
        if not safe_direct_mapping:
            raise FileNotFoundError(
                "Classifier training-window manifest is missing and this legacy "
                "task does not contain a one-to-one full-window row mapping; "
                f"OOF probabilities cannot be recovered safely: {manifest_path}"
            )
        if "true_binary" in predictions.columns and "label" in metadata.columns:
            label_check = pd.DataFrame(
                {
                    "row_index": metadata_indices,
                    "metadata_label": pd.to_numeric(
                        metadata["label"], errors="coerce"
                    ),
                }
            ).merge(
                predictions[["row_index", "true_binary"]].assign(
                    row_index=lambda frame: pd.to_numeric(
                        frame["row_index"], errors="raise"
                    ).astype(int),
                    true_binary=lambda frame: pd.to_numeric(
                        frame["true_binary"], errors="coerce"
                    ),
                ),
                on="row_index",
                how="inner",
                validate="one_to_one",
            )
            comparable = label_check[["metadata_label", "true_binary"]].dropna()
            if len(comparable) != len(predictions) or not np.array_equal(
                comparable["metadata_label"].to_numpy(dtype=int),
                comparable["true_binary"].to_numpy(dtype=int),
            ):
                raise ValueError(
                    "Legacy CTRL OOF row labels do not match the UMAP metadata; "
                    "direct row recovery was refused."
                )
        mapped = prediction_keep.rename(
            columns={"classifier_row_index": "_source_row_index"}
        )
        legacy_direct_mapping = True
    merged = metadata.merge(
        mapped[["_source_row_index", "pred_probability_positive"]],
        left_on="row_index",
        right_on="_source_row_index",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(predictions):
        raise ValueError("CTRL OOF predictions could not be matched one-to-one with CTRL windows.")
    merged["probability_immobility"] = pd.to_numeric(
        merged["pred_probability_positive"], errors="coerce"
    )
    merged["true_state"] = merged.get(
        "behavior", pd.Series("unknown", index=merged.index)
    ).astype(str).replace(
        {"pleasure": "immobility", "music": "immobility", "0": "baseline", "1": "immobility"}
    )
    merged["dataset_group"] = "CTRL"
    merged["prediction_source"] = (
        "CTRL leave-one-mouse-out OOF (legacy full-window row recovery)"
        if legacy_direct_mapping
        else "CTRL leave-one-mouse-out OOF"
    )
    return merged


def score_continuous_ctrl_lomo(
    continuous_ctrl_table: pd.DataFrame,
    ctrl_parameter_table: pd.DataFrame,
    feature_cols: list[str],
    model_name: str,
    response_behavior: str,
    balance_training_one_to_one: bool,
    output_dir: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Score every CTRL video window with a model that did not see that mouse."""
    if model_name not in classifier_core.MODEL_SPECS:
        raise ValueError(f"Unsupported frozen model for continuous CTRL scoring: {model_name}")
    missing = [column for column in feature_cols if column not in continuous_ctrl_table.columns]
    if missing:
        raise ValueError(
            "Continuous CTRL table is missing frozen-model features: "
            + ", ".join(missing[:20])
        )
    training_table, _ = build_classifier_training_table(
        ctrl_parameter_table,
        response_behavior=response_behavior,
        balance_one_to_one=bool(balance_training_one_to_one),
    )
    training_table = training_table.drop(columns=["_source_row_index"], errors="ignore")
    if "mouse_id" not in training_table.columns or "mouse_id" not in continuous_ctrl_table.columns:
        raise ValueError("Mouse IDs are required for leakage-free continuous CTRL scoring.")
    training_table["mouse_id"] = training_table["mouse_id"].astype(str)
    work = continuous_ctrl_table.copy()
    work["mouse_id"] = work["mouse_id"].astype(str)
    training_mice = set(training_table["mouse_id"].dropna().astype(str))
    continuous_mice = set(work["mouse_id"].dropna().astype(str))
    unmatched = sorted(continuous_mice - training_mice)
    if unmatched:
        raise ValueError(
            "Continuous CTRL video mouse IDs do not match the locked model's training mice: "
            + ", ".join(unmatched[:20])
        )
    if len(training_mice) < 2:
        raise ValueError("At least two CTRL mice are required for continuous leave-one-mouse-out scoring.")

    prediction_parts: list[pd.DataFrame] = []
    for mouse_id in sorted(continuous_mice):
        train = training_table.loc[training_table["mouse_id"] != mouse_id].copy()
        target = work.loc[work["mouse_id"] == mouse_id].copy()
        y_train = (
            train["behavior"].astype(str).str.strip().str.lower()
            == str(response_behavior).strip().lower()
        ).astype(int).to_numpy()
        if len(np.unique(y_train)) != 2:
            raise ValueError(
                f"The LOMO training fold excluding {mouse_id} does not contain both classes."
            )
        x_train = train[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        x_target = target[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        fold_model = clone(classifier_core.MODEL_SPECS[model_name]())
        fold_model.fit(x_train, y_train)
        target["predicted_label"] = np.asarray(fold_model.predict(x_target), dtype=int)
        target["probability_immobility"] = positive_probability(fold_model, x_target)
        target["prediction_source"] = f"CTRL LOMO full-video fold; held out {mouse_id}"
        prediction_parts.append(target)

    predictions = pd.concat(prediction_parts, ignore_index=True, sort=False)
    predictions["dataset_group"] = "CTRL"
    predictions["annotation_available"] = False
    predictions["true_state"] = predictions.get(
        "analysis_phase", pd.Series("unlabeled_video", index=predictions.index)
    )
    predictions_path = output_dir / "ctrl_continuous_lomo_predictions.csv"
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(predictions_path, index=False, encoding="utf-8-sig")
    return predictions, {
        "method": "leave-one-mouse-out full-video scoring",
        "n_mice": int(predictions["mouse_id"].nunique()),
        "n_videos": int(predictions["video_id"].nunique()),
        "predictions_csv": str(predictions_path),
        "training_balance_one_to_one": bool(balance_training_one_to_one),
    }


def find_original_boris_file(input_dir: Path) -> Path:
    """Find the user-uploaded annotation file, excluding internal interval files."""
    candidates = sorted(
        path
        for pattern in ("*.xlsx", "*.xls", "*.csv")
        for path in input_dir.glob(pattern)
        if "DLC" not in path.name
        and not path.name.lower().startswith("internal_unlabeled_")
    )
    if not candidates:
        raise FileNotFoundError(f"No original BORIS annotation file was found in {input_dir}.")
    preferred = [
        path
        for path in candidates
        if "boris" in path.name.lower() or "label" in path.name.lower()
    ]
    return (preferred or candidates)[0]


def extract_stimulus_markers_from_boris(
    boris_path: Path,
    full_video_predictions: pd.DataFrame,
    stimulus_behavior: str = "stroking",
) -> pd.DataFrame:
    """Extract per-video stimulus start/end and their normalized video times."""
    annotations = preprocessing_pipe.read_annotation_table(boris_path).copy()
    required = {"Behavior", "Start (s)"}
    missing = sorted(required - set(annotations.columns))
    if missing:
        raise ValueError(
            f"BORIS file {boris_path.name} is missing columns: {', '.join(missing)}"
        )
    if "Observation id" in annotations.columns:
        annotations["video_id"] = annotations["Observation id"].map(
            preprocessing_pipe.video_stem
        )
    elif "Media file name" in annotations.columns:
        annotations["video_id"] = annotations["Media file name"].map(
            preprocessing_pipe.video_stem
        )
    else:
        raise ValueError("BORIS file lacks Observation id and Media file name.")
    annotations["behavior_norm"] = annotations["Behavior"].map(
        preprocessing_pipe.normalize_name
    )
    stimulus_behavior = preprocessing_pipe.normalize_name(stimulus_behavior)
    stimulus = annotations.loc[
        annotations["behavior_norm"].eq(stimulus_behavior)
    ].copy()
    if stimulus.empty:
        return pd.DataFrame(
            columns=[
                "video_id", "stimulus_behavior", "stimulus_start_s", "stimulus_end_s",
                "video_duration_s", "stimulus_start_normalized", "stimulus_end_normalized",
            ]
        )
    stimulus["start_s"] = pd.to_numeric(stimulus["Start (s)"], errors="coerce")
    stimulus["stop_s"] = pd.to_numeric(
        stimulus.get("Stop (s)", pd.Series(np.nan, index=stimulus.index)),
        errors="coerce",
    )

    predictions = full_video_predictions.copy()
    predictions["bin_stop_numeric"] = pd.to_numeric(
        predictions["bin_stop_s"], errors="coerce"
    )
    if "event_stop_s" in predictions.columns:
        predictions["duration_candidate"] = pd.to_numeric(
            predictions["event_stop_s"], errors="coerce"
        )
        predictions["duration_candidate"] = predictions[
            ["duration_candidate", "bin_stop_numeric"]
        ].max(axis=1)
    else:
        predictions["duration_candidate"] = predictions["bin_stop_numeric"]
    durations = (
        predictions.groupby("video_id", as_index=False)["duration_candidate"]
        .max()
        .rename(columns={"duration_candidate": "video_duration_s"})
    )
    grouped = (
        stimulus.groupby("video_id", as_index=False)
        .agg(stimulus_start_s=("start_s", "min"), stimulus_end_s=("stop_s", "max"))
        .merge(durations, on="video_id", how="inner", validate="one_to_one")
    )
    grouped = grouped.dropna(subset=["stimulus_start_s", "video_duration_s"])
    grouped = grouped.loc[grouped["video_duration_s"] > 0].copy()
    grouped["stimulus_end_s"] = grouped["stimulus_end_s"].fillna(
        grouped["stimulus_start_s"]
    )
    grouped["stimulus_start_normalized"] = (
        grouped["stimulus_start_s"] / grouped["video_duration_s"]
    ).clip(0, 1)
    grouped["stimulus_end_normalized"] = (
        grouped["stimulus_end_s"] / grouped["video_duration_s"]
    ).clip(0, 1)
    grouped.insert(1, "stimulus_behavior", stimulus_behavior)
    return grouped


def plot_full_video_probability_comparison(
    ctrl_predictions: pd.DataFrame,
    test_predictions: pd.DataFrame,
    output_dir: Path,
    experimental_name: str,
    model_state_label: str,
    baseline_seconds: float,
    normalize_video_time: bool = False,
    ctrl_stimulus_markers: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Plot raw frozen-model probability across absolute video time."""
    required = {"video_id", "bin_start_s", "bin_stop_s", "probability_immobility"}
    for name, frame in [("CTRL", ctrl_predictions), (experimental_name, test_predictions)]:
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"{name} full-video predictions are missing: {', '.join(missing)}")

    ctrl = ctrl_predictions.copy()
    test = test_predictions.copy()
    ctrl["dataset_group"] = "CTRL"
    test["dataset_group"] = experimental_name
    combined = pd.concat([ctrl, test], ignore_index=True, sort=False)
    combined["video_time_s"] = (
        pd.to_numeric(combined["bin_start_s"], errors="coerce")
        + pd.to_numeric(combined["bin_stop_s"], errors="coerce")
    ) / 2.0
    combined["probability_immobility"] = pd.to_numeric(
        combined["probability_immobility"], errors="coerce"
    )
    combined = combined.dropna(subset=["video_time_s", "probability_immobility"])
    combined_path = output_dir / "ctrl_and_test_full_video_probability_windows.csv"
    combined.to_csv(combined_path, index=False, encoding="utf-8-sig")

    if "event_stop_s" in combined.columns:
        combined["duration_candidate"] = pd.to_numeric(
            combined["event_stop_s"], errors="coerce"
        )
        combined["duration_candidate"] = combined[
            ["duration_candidate", "bin_stop_s"]
        ].apply(pd.to_numeric, errors="coerce").max(axis=1)
    else:
        combined["duration_candidate"] = pd.to_numeric(
            combined["bin_stop_s"], errors="coerce"
        )
    combined["video_duration_s"] = combined.groupby(
        ["dataset_group", "video_id"]
    )["duration_candidate"].transform("max")
    combined["video_time_normalized"] = (
        combined["video_time_s"] / combined["video_duration_s"]
    ).clip(0, 1)
    combined.to_csv(combined_path, index=False, encoding="utf-8-sig")

    if normalize_video_time:
        normalized_grid = np.linspace(0.0, 1.0, 101)
        per_video_rows: list[dict[str, Any]] = []
        for (group_name, video_id), sub in combined.groupby(
            ["dataset_group", "video_id"], sort=True
        ):
            source = (
                sub[["video_time_normalized", "probability_immobility"]]
                .dropna()
                .groupby("video_time_normalized", as_index=False)
                .mean()
                .sort_values("video_time_normalized")
            )
            if source.empty:
                continue
            x_source = source["video_time_normalized"].to_numpy(dtype=float)
            y_source = source["probability_immobility"].to_numpy(dtype=float)
            if len(source) == 1:
                interpolated = np.full(len(normalized_grid), np.nan)
                nearest = int(np.argmin(np.abs(normalized_grid - x_source[0])))
                interpolated[nearest] = y_source[0]
            else:
                interpolated = np.interp(normalized_grid, x_source, y_source)
                interpolated[
                    (normalized_grid < x_source.min()) | (normalized_grid > x_source.max())
                ] = np.nan
            per_video_rows.extend(
                {
                    "dataset_group": group_name,
                    "video_id": video_id,
                    "normalized_video_time": float(time_value),
                    "probability_immobility": float(probability),
                }
                for time_value, probability in zip(normalized_grid, interpolated)
                if np.isfinite(probability)
            )
        per_video = pd.DataFrame(per_video_rows)
        time_column = "normalized_video_time"
    else:
        per_video = (
            combined.assign(time_key=lambda frame: frame["video_time_s"].round(6))
            .groupby(["dataset_group", "video_id", "time_key"], as_index=False)[
                "probability_immobility"
            ]
            .mean()
            .rename(columns={"time_key": "video_time_s"})
        )
        time_column = "video_time_s"
    group_grid = (
        per_video.groupby(["dataset_group", time_column])["probability_immobility"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .sort_values(["dataset_group", time_column])
    )
    group_grid["sem"] = (
        group_grid["std"] / np.sqrt(group_grid["count"].clip(lower=1))
    ).fillna(0.0)
    per_video_path = output_dir / "full_video_probability_by_video.csv"
    group_path = output_dir / "full_video_probability_group_mean.csv"
    per_video.to_csv(per_video_path, index=False, encoding="utf-8-sig")
    group_grid.to_csv(group_path, index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    colors = {"CTRL": "#2563eb", experimental_name: "#dc2626"}
    marker_summary: dict[str, Any] = {
        "available": False,
        "reason": "No CTRL stimulus markers were available.",
    }
    if normalize_video_time and ctrl_stimulus_markers is not None and not ctrl_stimulus_markers.empty:
        marker_path = output_dir / "ctrl_stimulus_start_end_by_video.csv"
        ctrl_stimulus_markers.to_csv(marker_path, index=False, encoding="utf-8-sig")
        marker_start = float(
            pd.to_numeric(
                ctrl_stimulus_markers["stimulus_start_normalized"], errors="coerce"
            ).median()
        )
        marker_end = float(
            pd.to_numeric(
                ctrl_stimulus_markers["stimulus_end_normalized"], errors="coerce"
            ).median()
        )
        stimulus_name = str(ctrl_stimulus_markers["stimulus_behavior"].iloc[0])
        if np.isfinite(marker_start) and np.isfinite(marker_end):
            ax.axvspan(
                marker_start,
                marker_end,
                color="#f59e0b",
                alpha=0.10,
                label=f"CTRL {stimulus_name} period",
            )
            ax.axvline(
                marker_start,
                color="#111827",
                linestyle="--",
                linewidth=1.35,
                label=f"CTRL {stimulus_name} start",
            )
            ax.axvline(
                marker_end,
                color="#111827",
                linestyle="-.",
                linewidth=1.35,
                label=f"CTRL {stimulus_name} end",
            )
            marker_summary = {
                "available": True,
                "stimulus_behavior": stimulus_name,
                "median_start_normalized": marker_start,
                "median_end_normalized": marker_end,
                "n_ctrl_videos_with_markers": int(len(ctrl_stimulus_markers)),
                "markers_csv": str(marker_path),
                "method": "Median normalized start/end from the original CTRL BORIS labels.",
            }
    elif not normalize_video_time:
        ax.axvspan(0, float(baseline_seconds), color="#94a3b8", alpha=0.12)
    for group_name in ["CTRL", experimental_name]:
        sub = group_grid.loc[group_grid["dataset_group"] == group_name]
        if sub.empty:
            continue
        x = sub[time_column].to_numpy(dtype=float)
        mean = sub["mean"].to_numpy(dtype=float)
        sem = sub["sem"].to_numpy(dtype=float)
        color = colors[group_name]
        n_videos = int(per_video.loc[per_video["dataset_group"] == group_name, "video_id"].nunique())
        ax.plot(x, mean, color=color, linewidth=2.2, label=f"{group_name} (n={n_videos} videos)")
        ax.fill_between(x, mean - sem, mean + sem, color=color, alpha=0.16, linewidth=0)
    if not normalize_video_time:
        ax.axvline(
            float(baseline_seconds),
            color="#475569",
            linestyle="--",
            linewidth=1.2,
            label="baseline reference end",
        )
    ax.axhline(0.5, color="#64748b", linestyle=":", linewidth=1.0, label="decision threshold")
    ax.set_xlabel(
        "Normalized video time (0 = video start, 1 = video end)"
        if normalize_video_time
        else "Time from video start (s)"
    )
    ax.set_ylabel(f"P(CTRL-defined {model_state_label})")
    ax.set_title(
        f"Normalized full-video probability: CTRL vs {experimental_name}"
        if normalize_video_time
        else f"Full-video probability timecourse: CTRL vs {experimental_name}"
    )
    if normalize_video_time:
        ax.set_xlim(0, 1)
    ax.set_ylim(-0.03, 1.03)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    plot = fig_to_base64_and_file(fig, output_dir / "ctrl_vs_test_full_video_probability.png")
    return {
        "plot": plot,
        "windows_csv": str(combined_path),
        "per_video_csv": str(per_video_path),
        "group_mean_csv": str(group_path),
        "baseline_seconds": float(baseline_seconds),
        "probability_scale": "raw model probability",
        "time_alignment": (
            "each video independently normalized from 0 (start) to 1 (end)"
            if normalize_video_time
            else "absolute time from each video start"
        ),
        "normalized_video_time": bool(normalize_video_time),
        "ctrl_stimulus_markers": marker_summary,
        "n_ctrl_videos": int(ctrl["video_id"].nunique()),
        "n_test_videos": int(test["video_id"].nunique()),
    }


def normalized_event_probability_trajectory(
    predictions: pd.DataFrame,
    output_dir: Path,
    experimental_name: str = "Experimental",
    response_label: str = "immobility",
    reference_name: str = "CTRL",
    model_state_label: str | None = None,
) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    """Equal-weight event -> video -> mouse probability trajectories."""
    model_state_label = model_state_label or response_label
    grid_by_state = {
        "baseline": np.linspace(-1.0, 0.0, 21),
        "immobility": np.linspace(0.0, 1.0, 21),
    }
    rows: list[dict[str, Any]] = []
    work = predictions.copy()
    baseline_reference = (
        work.loc[work["true_state"] == "baseline"]
        .groupby(["dataset_group", "video_id"], as_index=False)["probability_immobility"]
        .mean()
        .rename(columns={"probability_immobility": "video_baseline_mean_probability"})
    )
    work = work.merge(
        baseline_reference,
        on=["dataset_group", "video_id"],
        how="left",
        validate="many_to_one",
    )
    work["delta_probability_from_video_baseline"] = (
        pd.to_numeric(work["probability_immobility"], errors="coerce")
        - pd.to_numeric(work["video_baseline_mean_probability"], errors="coerce")
    )
    baseline_reference.to_csv(
        output_dir / "probability_video_baseline_references.csv",
        index=False,
        encoding="utf-8-sig",
    )
    if "behavior_event_id" not in work.columns:
        work["behavior_event_id"] = work["video_id"].astype(str) + "::" + work["true_state"].astype(str)
    for keys, event in work.groupby(
        ["dataset_group", "mouse_id", "video_id", "true_state", "behavior_event_id"],
        dropna=False,
        sort=False,
    ):
        group, mouse_id, video_id, state, event_id = keys
        state = str(state)
        if state not in grid_by_state:
            continue
        progress = pd.to_numeric(event.get("event_progress"), errors="coerce")
        values = pd.to_numeric(event["delta_probability_from_video_baseline"], errors="coerce")
        raw_values = pd.to_numeric(event["probability_immobility"], errors="coerce")
        valid = progress.notna() & values.notna() & raw_values.notna()
        progress = progress.loc[valid].clip(0, 1).to_numpy(dtype=float)
        values_np = values.loc[valid].to_numpy(dtype=float)
        raw_values_np = raw_values.loc[valid].to_numpy(dtype=float)
        if len(values_np) == 0:
            continue
        order = np.argsort(progress)
        progress, values_np, raw_values_np = progress[order], values_np[order], raw_values_np[order]
        unique_progress, unique_index = np.unique(progress, return_index=True)
        values_np = values_np[unique_index]
        raw_values_np = raw_values_np[unique_index]
        target = grid_by_state[state]
        target_progress = target + 1.0 if state == "baseline" else target
        if len(unique_progress) == 1:
            interpolated = np.full(len(target), values_np[0], dtype=float)
            raw_interpolated = np.full(len(target), raw_values_np[0], dtype=float)
        else:
            interpolated = np.interp(target_progress, unique_progress, values_np)
            raw_interpolated = np.interp(target_progress, unique_progress, raw_values_np)
        for time_value, probability, raw_probability in zip(target, interpolated, raw_interpolated):
            rows.append(
                {
                    "dataset_group": str(group),
                    "mouse_id": str(mouse_id),
                    "video_id": str(video_id),
                    "state": state,
                    "behavior_event_id": str(event_id),
                    "normalized_segment_time": float(time_value),
                    "delta_probability_from_video_baseline": float(probability),
                    "raw_probability_immobility": float(raw_probability),
                }
            )
    event_grid = pd.DataFrame(rows)
    if event_grid.empty:
        return "", event_grid, pd.DataFrame()
    video_grid = (
        event_grid.groupby(
            ["dataset_group", "mouse_id", "video_id", "state", "normalized_segment_time"],
            as_index=False,
        )[["delta_probability_from_video_baseline", "raw_probability_immobility"]].mean()
    )
    mouse_grid = (
        video_grid.groupby(
            ["dataset_group", "mouse_id", "state", "normalized_segment_time"],
            as_index=False,
        )[["delta_probability_from_video_baseline", "raw_probability_immobility"]].mean()
    )
    delta_group_grid = (
        mouse_grid.groupby(["dataset_group", "state", "normalized_segment_time"])[
            "delta_probability_from_video_baseline"
        ]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    delta_group_grid["sem"] = delta_group_grid["std"] / np.sqrt(delta_group_grid["count"].clip(lower=1))
    raw_group_grid = (
        mouse_grid.groupby(["dataset_group", "state", "normalized_segment_time"])[
            "raw_probability_immobility"
        ]
        .agg(raw_mean="mean", raw_std="std", raw_count="count")
        .reset_index()
    )
    raw_group_grid["raw_sem"] = raw_group_grid["raw_std"] / np.sqrt(
        raw_group_grid["raw_count"].clip(lower=1)
    )
    group_grid = delta_group_grid.merge(
        raw_group_grid, on=["dataset_group", "state", "normalized_segment_time"], how="left"
    )
    event_grid.to_csv(output_dir / "probability_trajectory_event_grid.csv", index=False, encoding="utf-8-sig")
    mouse_grid.to_csv(output_dir / "probability_trajectory_mouse_grid.csv", index=False, encoding="utf-8-sig")
    group_grid.to_csv(output_dir / "probability_trajectory_group_mean.csv", index=False, encoding="utf-8-sig")

    colors = {"CTRL": "#2563eb", "Experimental": "#dc2626"}
    display_labels = {"CTRL": reference_name, "Experimental": experimental_name}
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    for group in ["CTRL", "Experimental"]:
        for state, linestyle in [("baseline", "--"), ("immobility", "-")]:
            sub = group_grid.loc[
                (group_grid["dataset_group"] == group) & (group_grid["state"] == state)
            ].sort_values("normalized_segment_time")
            if sub.empty:
                continue
            x = sub["normalized_segment_time"].to_numpy(dtype=float)
            mean = sub["raw_mean"].to_numpy(dtype=float)
            error = sub["raw_sem"].fillna(0).to_numpy(dtype=float)
            label = display_labels[group] if state == "immobility" else None
            ax.plot(x, mean, color=colors[group], linestyle=linestyle, linewidth=2.3, label=label)
            ax.fill_between(x, mean - error, mean + error, color=colors[group], alpha=0.14)
    ax.axvline(0, color="#111827", linestyle=":", linewidth=1.2)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(f"Normalized segment time (baseline -1 to 0; {response_label} 0 to 1)")
    ax.set_ylabel(f"Raw P(CTRL-defined {model_state_label} state)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    plot = fig_to_base64_and_file(fig, output_dir / "ctrl_vs_experimental_probability_timecourse.png")
    return plot, mouse_grid, group_grid


def probability_group_permutation(
    predictions: pd.DataFrame,
    output_dir: Path,
    max_permutations: int = 10000,
    experimental_name: str = "Experimental",
    reference_name: str = "CTRL",
) -> dict[str, Any]:
    """Mouse-level CTRL-minus-experimental permutation of baseline-corrected probability."""
    per_mouse = (
        predictions.groupby(["dataset_group", "mouse_id", "true_state"])["probability_immobility"]
        .mean()
        .unstack("true_state")
        .reset_index()
    )
    if not {"baseline", "immobility"}.issubset(per_mouse.columns):
        return {"plot": "", "p_value": None, "observed_ctrl_minus_experimental": None}
    per_mouse["delta_probability"] = per_mouse["immobility"] - per_mouse["baseline"]
    per_mouse = per_mouse.dropna(subset=["delta_probability"])
    ctrl = per_mouse.loc[per_mouse["dataset_group"] == "CTRL", "delta_probability"].to_numpy(dtype=float)
    experimental = per_mouse.loc[
        per_mouse["dataset_group"] == "Experimental", "delta_probability"
    ].to_numpy(dtype=float)
    if len(ctrl) == 0 or len(experimental) == 0:
        return {"plot": "", "p_value": None, "observed_ctrl_minus_experimental": None}
    observed = float(np.mean(ctrl) - np.mean(experimental))
    values = per_mouse["delta_probability"].to_numpy(dtype=float)
    n_ctrl = len(ctrl)
    total_combinations = math.comb(len(values), n_ctrl)
    if total_combinations <= max_permutations:
        selections = itertools.combinations(range(len(values)), n_ctrl)
        null = []
        all_indices = np.arange(len(values))
        for selected in selections:
            ctrl_idx = np.asarray(selected, dtype=int)
            exp_idx = np.setdiff1d(all_indices, ctrl_idx, assume_unique=True)
            null.append(float(values[ctrl_idx].mean() - values[exp_idx].mean()))
        method = "exact mouse-label permutation"
    else:
        rng = np.random.default_rng(42)
        null = []
        for _ in range(max_permutations):
            order = rng.permutation(len(values))
            null.append(float(values[order[:n_ctrl]].mean() - values[order[n_ctrl:]].mean()))
        method = f"Monte Carlo mouse-label permutation ({max_permutations})"
    null_arr = np.asarray(null, dtype=float)
    p_value = float((np.sum(np.abs(null_arr) >= abs(observed)) + 1) / (len(null_arr) + 1))
    per_mouse.to_csv(output_dir / "probability_delta_by_mouse.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"permuted_ctrl_minus_experimental": null_arr}).to_csv(
        output_dir / "probability_group_permutation_null.csv", index=False, encoding="utf-8-sig"
    )
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    ax.hist(null_arr, bins=min(35, max(8, int(np.sqrt(len(null_arr))))), color="#93c5fd", edgecolor="white")
    ax.axvline(observed, color="#dc2626", linewidth=2.5, label=f"observed = {observed:.3f}")
    ax.set_xlabel(
        f"Permuted {reference_name} - {experimental_name} delta probability"
    )
    ax.set_ylabel("Count")
    ax.set_title(f"Mouse-level probability permutation, p = {p_value:.4g}")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    plot = fig_to_base64_and_file(fig, output_dir / "probability_ctrl_minus_experimental_permutation.png")
    summary = {
        "metric": "immobility_minus_baseline_probability",
        "observed_ctrl_minus_experimental": observed,
        "reference_name": reference_name,
        "comparison_name": experimental_name,
        "p_value_two_sided": p_value,
        "n_ctrl_mice": int(len(ctrl)),
        "n_experimental_mice": int(len(experimental)),
        "n_permutations": int(len(null_arr)),
        "method": method,
    }
    (output_dir / "probability_group_permutation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return {**summary, "plot": plot}


def probability_summary_figure(
    predictions: pd.DataFrame,
    probability_group_grid: pd.DataFrame,
    output_dir: Path,
    inference_unit: str = "video",
    response_behavior: str = "pleasure",
    experimental_name: str = "Experimental",
    reference_name: str = "CTRL",
    model_response_behavior: str | None = None,
) -> dict[str, Any]:
    """Three-panel probability summary with traceable video/mouse-level statistics."""
    inference_unit = inference_unit if inference_unit in {"video", "mouse"} else "video"
    work = predictions.copy()
    work["probability_immobility"] = pd.to_numeric(
        work["probability_immobility"], errors="coerce"
    )
    work["event_progress"] = pd.to_numeric(work.get("event_progress"), errors="coerce")
    work = work.dropna(subset=["probability_immobility", "true_state"])

    baseline_reference = (
        work.loc[work["true_state"] == "baseline"]
        .groupby(["dataset_group", "mouse_id", "video_id"])["probability_immobility"]
        .mean()
        .rename("baseline_probability")
        .reset_index()
    )
    work = work.merge(
        baseline_reference,
        on=["dataset_group", "mouse_id", "video_id"],
        how="left",
    )
    work["baseline_corrected_probability"] = (
        work["probability_immobility"] - work["baseline_probability"]
    )

    video_delta = (
        work.groupby(
            ["dataset_group", "mouse_id", "video_id", "true_state"], as_index=False
        )["probability_immobility"]
        .mean()
        .pivot(index=["dataset_group", "mouse_id", "video_id"], columns="true_state", values="probability_immobility")
        .reset_index()
    )
    if not {"baseline", "immobility"}.issubset(video_delta.columns):
        return {"plot": "", "reason": "Baseline and response probabilities were both required."}
    video_delta["delta_probability"] = video_delta["immobility"] - video_delta["baseline"]

    response = work.loc[work["true_state"] == "immobility"].copy()
    auc_rows: list[dict[str, Any]] = []
    event_keys = ["dataset_group", "mouse_id", "video_id", "behavior_event_id"]
    if "behavior_event_id" not in response.columns:
        response["behavior_event_id"] = response["video_id"].astype(str) + "::response"
    for keys, event in response.groupby(event_keys, dropna=False, sort=False):
        event = event.dropna(subset=["event_progress", "baseline_corrected_probability"]).sort_values("event_progress")
        if event.empty:
            continue
        x = event["event_progress"].clip(0, 1).to_numpy(dtype=float)
        y = event["baseline_corrected_probability"].to_numpy(dtype=float)
        unique_x, unique_index = np.unique(x, return_index=True)
        y = y[unique_index]
        normalized_auc = float(y[0]) if len(unique_x) == 1 else float(np.trapz(y, unique_x))
        auc_rows.append({
            "dataset_group": str(keys[0]), "mouse_id": str(keys[1]),
            "video_id": str(keys[2]), "behavior_event_id": str(keys[3]),
            "baseline_corrected_normalized_auc": normalized_auc,
        })
    event_auc = pd.DataFrame(auc_rows)
    if event_auc.empty:
        return {"plot": "", "reason": "No response event had valid probability progress values."}
    video_auc = event_auc.groupby(
        ["dataset_group", "mouse_id", "video_id"], as_index=False
    )["baseline_corrected_normalized_auc"].mean()
    video_values = video_delta.merge(
        video_auc, on=["dataset_group", "mouse_id", "video_id"], how="inner"
    )
    if inference_unit == "mouse":
        unit_values = video_values.groupby(
            ["dataset_group", "mouse_id"], as_index=False
        )[["delta_probability", "baseline_corrected_normalized_auc"]].mean()
        unit_values["unit_id"] = unit_values["mouse_id"].astype(str)
    else:
        unit_values = video_values.copy()
        unit_values["unit_id"] = unit_values["video_id"].astype(str)
    unit_values.to_csv(
        output_dir / "probability_summary_unit_values.csv", index=False, encoding="utf-8-sig"
    )
    event_auc.to_csv(
        output_dir / "probability_summary_event_auc.csv", index=False, encoding="utf-8-sig"
    )

    statistics: dict[str, Any] = {}
    for metric in ["delta_probability", "baseline_corrected_normalized_auc"]:
        ctrl = unit_values.loc[unit_values["dataset_group"] == "CTRL", metric].to_numpy(dtype=float)
        experimental = unit_values.loc[
            unit_values["dataset_group"] == "Experimental", metric
        ].to_numpy(dtype=float)
        observed, p_value = _mouse_label_permutation(ctrl, experimental)
        statistics[metric] = {
            "ctrl_minus_experimental": observed,
            "permutation_p": p_value,
            "significance": _significance_stars(p_value),
            "n_ctrl": int(np.isfinite(ctrl).sum()),
            "n_experimental": int(np.isfinite(experimental).sum()),
        }

    colors = {"CTRL": "#2563eb", "Experimental": "#dc2626"}
    display_labels = {"CTRL": reference_name, "Experimental": experimental_name}
    display_response = str(response_behavior).strip().lower()
    display_model_response = str(
        model_response_behavior or response_behavior
    ).strip().lower()
    fig = plt.figure(figsize=(12.0, 4.25))
    grid_spec = fig.add_gridspec(1, 3, width_ratios=[2.45, 1.0, 1.0], wspace=0.32)
    ax_time = fig.add_subplot(grid_spec[0, 0])
    for group in ["CTRL", "Experimental"]:
        for state, linestyle in [("baseline", "--"), ("immobility", "-")]:
            sub = probability_group_grid.loc[
                (probability_group_grid["dataset_group"] == group)
                & (probability_group_grid["state"] == state)
            ].sort_values("normalized_segment_time")
            if sub.empty:
                continue
            x = sub["normalized_segment_time"].to_numpy(dtype=float)
            mean_column = "raw_mean" if "raw_mean" in sub.columns else "mean"
            sem_column = "raw_sem" if "raw_sem" in sub.columns else "sem"
            mean = sub[mean_column].to_numpy(dtype=float)
            sem = sub[sem_column].fillna(0).to_numpy(dtype=float)
            ax_time.plot(
                x, mean, color=colors[group], linestyle=linestyle, linewidth=2.0,
                label=display_labels[group] if state == "immobility" else None,
            )
            ax_time.fill_between(x, mean - sem, mean + sem, color=colors[group], alpha=0.14)
    ax_time.axvline(0, color="#111827", linestyle=":", linewidth=1.0)
    ax_time.set_ylim(-0.02, 1.02)
    ax_time.set_title(f"Raw CTRL-defined {display_model_response}-like probability")
    ax_time.set_xlabel(f"Normalized segment time (baseline −1–0; {display_response} 0–1)")
    ax_time.set_ylabel("Raw probability")
    ax_time.legend(frameon=False, loc="upper left")
    ax_time.spines[["top", "right"]].set_visible(False)

    rng = np.random.default_rng(42)
    panel_specs = [
        ("delta_probability", "Δ probability"),
        ("baseline_corrected_normalized_auc", "Baseline-corrected\nnormalized AUC"),
    ]
    for panel_index, (metric, title) in enumerate(panel_specs, start=1):
        ax = fig.add_subplot(grid_spec[0, panel_index])
        all_metric_values = pd.to_numeric(unit_values[metric], errors="coerce")
        finite_values = all_metric_values[np.isfinite(all_metric_values)]
        data_min = float(finite_values.min()) if len(finite_values) else -0.1
        data_max = float(finite_values.max()) if len(finite_values) else 0.1
        span = max(data_max - data_min, 0.1)
        for x_pos, group in enumerate(["CTRL", "Experimental"]):
            values = pd.to_numeric(
                unit_values.loc[unit_values["dataset_group"] == group, metric], errors="coerce"
            ).dropna().to_numpy(dtype=float)
            jitter = rng.uniform(-0.075, 0.075, size=len(values))
            ax.scatter(
                np.full(len(values), x_pos) + jitter, values, s=30,
                color=colors[group], alpha=0.70, edgecolor="#111827", linewidth=0.45, zorder=3,
            )
            if len(values):
                mean = float(np.mean(values))
                sem = float(np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0
                ax.errorbar(
                    x_pos, mean, yerr=sem, fmt="none", color="#111827",
                    capsize=5, linewidth=1.4, zorder=4,
                )
                ax.hlines(mean, x_pos - 0.16, x_pos + 0.16, color="#111827", linewidth=1.8, zorder=4)
        stat = statistics[metric]
        bracket_y = data_max + 0.18 * span
        tick = 0.04 * span
        ax.plot([0, 0, 1, 1], [bracket_y - tick, bracket_y, bracket_y, bracket_y - tick], color="#111827", linewidth=0.9)
        p_value = stat["permutation_p"]
        p_text = "p = n/a" if p_value is None else f"p = {p_value:.3g}"
        ax.text(0.5, bracket_y + 0.025 * span, f"{stat['significance']}\n{p_text}", ha="center", va="bottom", fontsize=8)
        ax.axhline(0, color="#9ca3af", linestyle="--", linewidth=0.8)
        ax.set_xlim(-0.45, 1.45)
        ax.set_ylim(data_min - 0.14 * span, bracket_y + 0.24 * span)
        ax.set_xticks([0, 1], [reference_name, experimental_name])
        ax.set_ylabel(title)
        ax.set_title(title.replace("\n", " "), fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        f"Probability response summary: {reference_name} vs {experimental_name}",
        fontsize=12, y=1.01,
    )
    fig.subplots_adjust(top=0.84, bottom=0.18, left=0.07, right=0.99)
    plot = _save_nature_figure(fig, output_dir / "probability_response_summary", tiff_dpi=600)
    summary = {
        "inference_unit": inference_unit,
        "response_behavior": response_behavior,
        "model_response_behavior": display_model_response,
        "reference_name": reference_name,
        "comparison_name": experimental_name,
        "center": "mean",
        "error_bar": "SEM",
        "test": f"two-sided exact/Monte Carlo {inference_unit}-label permutation",
        "multiple_comparison_correction": "none",
        "statistics": statistics,
    }
    (output_dir / "probability_response_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return {"plot": plot, **summary}


def baseline_aligned_group_umap_trajectory(
    ctrl_coordinates: pd.DataFrame,
    test_coordinates: pd.DataFrame,
    output_dir: Path,
    experimental_name: str = "Experimental",
) -> dict[str, Any]:
    """Create equal-mouse-weighted CTRL and experimental UMAP response paths.

    Facial features were already corrected by each video's baseline before UMAP.
    Here, each video's CTRL-space UMAP coordinates are additionally translated by
    its own baseline centroid for visualization only.  Discontinuous immobility
    bouts are interpolated separately, then averaged event -> video -> mouse ->
    group, so no artificial line is drawn between two real bouts.
    """
    ctrl = ctrl_coordinates.copy()
    test = test_coordinates.copy()
    ctrl["dataset_group"] = "CTRL"
    test["dataset_group"] = "Experimental"
    combined = pd.concat([ctrl, test], ignore_index=True, sort=False)
    # Use the binary analysis label as the canonical state.  In exploratory
    # runs the experimental positive behavior may be named ``stroking`` while
    # the frozen CTRL positive class is named ``pleasure``/``immobility``.
    # Mapping through label keeps both in the same CTRL-defined state space.
    if "label" in combined.columns:
        numeric_label = pd.to_numeric(combined["label"], errors="coerce")
        combined["state"] = np.where(
            numeric_label.eq(1), "immobility", np.where(numeric_label.eq(0), "baseline", "unknown")
        )
    else:
        combined["state"] = combined.get(
            "behavior", pd.Series("unknown", index=combined.index)
        ).astype(str).replace(
            {
                "pleasure": "immobility",
                "stroking": "immobility",
                "music": "immobility",
                "0": "baseline",
                "1": "immobility",
            }
        )
    dimensions = [column for column in ["UMAP1", "UMAP2", "UMAP3"] if column in combined.columns]
    if len(dimensions) < 3:
        return {"plot": "", "reason": "Three UMAP dimensions were not available."}

    aligned_parts = []
    baseline_rows = []
    for (group, video_id), video in combined.groupby(["dataset_group", "video_id"], sort=False):
        video = video.copy()
        baseline = video.loc[video["state"] == "baseline", dimensions]
        if baseline.empty:
            continue
        centroid = baseline.apply(pd.to_numeric, errors="coerce").mean().to_numpy(dtype=float)
        for dim_index, dimension in enumerate(dimensions):
            video[f"{dimension}_baseline_aligned"] = (
                pd.to_numeric(video[dimension], errors="coerce") - centroid[dim_index]
            )
        aligned_parts.append(video)
        baseline_rows.append(
            {
                "dataset_group": group,
                "video_id": video_id,
                **{f"baseline_centroid_{dimension}": centroid[i] for i, dimension in enumerate(dimensions)},
            }
        )
    if not aligned_parts:
        return {"plot": "", "reason": "No video contained baseline coordinates."}
    aligned = pd.concat(aligned_parts, ignore_index=True, sort=False)
    aligned_dimensions = [f"{dimension}_baseline_aligned" for dimension in dimensions]
    aligned.to_csv(output_dir / "umap_coordinates_baseline_aligned.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(baseline_rows).to_csv(
        output_dir / "umap_baseline_centroids_before_alignment.csv", index=False, encoding="utf-8-sig"
    )

    event_rows: list[dict[str, Any]] = []
    phase_specs = [
        ("baseline", np.linspace(-1.0, 0.0, 11)),
        ("immobility", np.linspace(0.0, 1.0, 21)),
    ]
    for phase, display_grid in phase_specs:
        phase_rows = aligned.loc[aligned["state"] == phase].copy()
        if phase_rows.empty:
            continue
        if "behavior_event_id" not in phase_rows.columns:
            phase_rows["behavior_event_id"] = (
                phase_rows["video_id"].astype(str) + f"::{phase}"
            )
        for keys, event in phase_rows.groupby(
            ["dataset_group", "mouse_id", "video_id", "behavior_event_id"],
            dropna=False,
            sort=False,
        ):
            group, mouse_id, video_id, event_id = keys
            progress = pd.to_numeric(event.get("event_progress"), errors="coerce")
            valid = progress.notna()
            for dimension in aligned_dimensions:
                valid &= pd.to_numeric(event[dimension], errors="coerce").notna()
            if not valid.any():
                continue
            progress_np = progress.loc[valid].clip(0, 1).to_numpy(dtype=float)
            order = np.argsort(progress_np)
            progress_np = progress_np[order]
            unique_progress, unique_index = np.unique(progress_np, return_index=True)
            target_progress = np.linspace(0.0, 1.0, len(display_grid))
            interpolated: dict[str, np.ndarray] = {}
            for dimension in aligned_dimensions:
                values = pd.to_numeric(
                    event.loc[valid, dimension], errors="coerce"
                ).to_numpy(dtype=float)[order]
                values = values[unique_index]
                interpolated[dimension] = (
                    np.full(len(display_grid), values[0], dtype=float)
                    if len(unique_progress) == 1
                    else np.interp(target_progress, unique_progress, values)
                )
            for grid_index, normalized_time in enumerate(display_grid):
                event_rows.append(
                    {
                        "dataset_group": str(group),
                        "mouse_id": str(mouse_id),
                        "video_id": str(video_id),
                        "behavior_event_id": str(event_id),
                        "phase": phase,
                        "normalized_segment_time": float(normalized_time),
                        **{
                            dimension: float(interpolated[dimension][grid_index])
                            for dimension in aligned_dimensions
                        },
                    }
                )
    event_grid = pd.DataFrame(event_rows)
    if event_grid.empty:
        return {"plot": "", "reason": "No baseline/immobility trajectory could be interpolated."}
    video_grid = event_grid.groupby(
        ["dataset_group", "mouse_id", "video_id", "phase", "normalized_segment_time"],
        as_index=False,
    )[aligned_dimensions].mean()
    mouse_grid = video_grid.groupby(
        ["dataset_group", "mouse_id", "phase", "normalized_segment_time"],
        as_index=False,
    )[aligned_dimensions].mean()
    group_grid = mouse_grid.groupby(
        ["dataset_group", "phase", "normalized_segment_time"],
        as_index=False,
    )[aligned_dimensions].mean()
    event_grid.to_csv(output_dir / "umap_trajectory_event_grid.csv", index=False, encoding="utf-8-sig")
    mouse_grid.to_csv(output_dir / "umap_trajectory_mouse_grid.csv", index=False, encoding="utf-8-sig")
    group_grid.to_csv(output_dir / "umap_trajectory_group_mean.csv", index=False, encoding="utf-8-sig")

    colors = {"CTRL": "#2563eb", "Experimental": "#dc2626"}
    display_labels = {"CTRL": "CTRL", "Experimental": experimental_name}
    fig = plt.figure(figsize=(7.2, 6.0))
    ax = fig.add_subplot(111, projection="3d")
    for group in ["CTRL", "Experimental"]:
        for phase, linestyle, linewidth in [
            ("baseline", "--", 2.2),
            ("immobility", "-", 3.0),
        ]:
            path = group_grid.loc[
                group_grid["dataset_group"].eq(group)
                & group_grid["phase"].eq(phase)
            ].sort_values("normalized_segment_time")
            if path.empty:
                continue
            ax.plot(
                path[aligned_dimensions[0]],
                path[aligned_dimensions[1]],
                path[aligned_dimensions[2]],
                color=colors[group],
                linestyle=linestyle,
                linewidth=linewidth,
                label=f"{display_labels[group]} {phase}",
            )
            marker_rows = path.iloc[::5]
            ax.scatter(
                marker_rows[aligned_dimensions[0]],
                marker_rows[aligned_dimensions[1]],
                marker_rows[aligned_dimensions[2]],
                color=colors[group],
                marker="D" if phase == "baseline" else "o",
                s=25,
                depthshade=False,
            )
    ax.set_xlabel("UMAP 1 (baseline aligned)")
    ax.set_ylabel("UMAP 2 (baseline aligned)")
    ax.set_zlabel("UMAP 3 (baseline aligned)")
    ax.set_title(f"Baseline-aligned trajectories: CTRL vs {experimental_name}")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.18)
    fig.tight_layout()
    plot = fig_to_base64_and_file(fig, output_dir / "umap_ctrl_vs_experimental_group_mean_3d.png")
    method = {
        "feature_input": "per-video baseline-corrected facial parameters",
        "embedding": "UMAP fit on CTRL only; experimental data transformed into frozen CTRL space",
        "display_alignment": "subtract each video's baseline UMAP centroid while retaining the baseline time trajectory",
        "averaging": "baseline and immobility bouts interpolated separately, then event -> video -> mouse -> group",
        "inference_warning": "UMAP trajectory is exploratory; probability permutation is the inferential comparison",
    }
    (output_dir / "umap_group_trajectory_method.json").write_text(
        json.dumps(method, indent=2), encoding="utf-8"
    )
    counts = mouse_grid.groupby("dataset_group")["mouse_id"].nunique().to_dict()
    return {"plot": plot, "n_mice": counts, "method": method}


def project_test_to_ctrl_umap(
    test_table: pd.DataFrame,
    reference_umap_result: dict[str, Any],
    output_dir: Path,
    experimental_name: str = "Experimental",
) -> dict[str, Any]:
    transform_bundle = joblib.load(reference_umap_result["transform_model"])
    feature_cols = transform_bundle["feature_cols"]
    x = test_table[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    x = transform_bundle["imputer"].transform(x)
    x = transform_bundle["scaler"].transform(x)
    def transform_compatible(reducer: Any, values: np.ndarray) -> np.ndarray:
        try:
            return reducer.transform(values)
        except TypeError as exc:
        # Older umap-learn releases call sklearn.check_array with the former
        # force_all_finite keyword.  Newer scikit-learn renamed it to
        # ensure_all_finite.  Patch only this compatibility boundary so a
        # frozen CTRL UMAP can still transform an independent test set.
            if "force_all_finite" not in str(exc):
                raise
            import umap.umap_ as umap_module
            from sklearn.utils.validation import check_array as sklearn_check_array

            def compatible_check_array(*args: Any, **kwargs: Any) -> Any:
                if "force_all_finite" in kwargs and "ensure_all_finite" not in kwargs:
                    kwargs["ensure_all_finite"] = kwargs.pop("force_all_finite")
                return sklearn_check_array(*args, **kwargs)

            umap_module.check_array = compatible_check_array
            return reducer.transform(values)

    embedding = transform_compatible(transform_bundle["umap"], x)

    test_meta_cols = [
        c for c in [
            "video_id", "mouse_id", "trial_id", "behavior", "label", "bin_start_s", "bin_stop_s",
            "behavior_event_id", "behavior_event_index", "event_start_s", "event_stop_s",
            "time_from_event_onset_s", "event_progress",
        ]
        if c in test_table.columns
    ]
    test_coordinates = test_table[test_meta_cols].reset_index(drop=True).copy()
    test_coordinates.insert(0, "row_index", np.arange(len(test_coordinates)))
    for dimension_index in range(min(3, embedding.shape[1])):
        test_coordinates[f"UMAP{dimension_index + 1}"] = embedding[:, dimension_index]
    test_coordinates_3d = test_coordinates.copy()
    if "umap_3d" in transform_bundle:
        embedding_3d = transform_compatible(transform_bundle["umap_3d"], x)
        for dimension_index in range(min(3, embedding_3d.shape[1])):
            test_coordinates_3d[f"UMAP{dimension_index + 1}"] = embedding_3d[:, dimension_index]
    test_coordinates["dataset"] = "test"
    if "label" in test_coordinates.columns:
        numeric_label = pd.to_numeric(test_coordinates["label"], errors="coerce")
        test_coordinates["state"] = np.where(
            numeric_label.eq(1), "immobility", np.where(numeric_label.eq(0), "baseline", "unknown")
        )
    else:
        test_coordinates["state"] = test_coordinates.get("behavior", "unknown").astype(str).replace(
            {
                "pleasure": "immobility",
                "stroking": "immobility",
                "music": "immobility",
                "0": "baseline",
                "1": "immobility",
            }
        )

    ctrl_coordinates = pd.read_csv(reference_umap_result["coordinates_csv"])
    ctrl_coordinates["dataset"] = "CTRL training"
    if "label" in ctrl_coordinates.columns:
        numeric_label = pd.to_numeric(ctrl_coordinates["label"], errors="coerce")
        ctrl_coordinates["state"] = np.where(
            numeric_label.eq(1), "immobility", np.where(numeric_label.eq(0), "baseline", "unknown")
        )
    else:
        ctrl_coordinates["state"] = ctrl_coordinates.get("behavior", "unknown").astype(str).replace(
            {"pleasure": "immobility", "0": "baseline", "1": "immobility"}
        )
    combined = pd.concat([ctrl_coordinates, test_coordinates], ignore_index=True, sort=False)
    coordinates_path = output_dir / "ctrl_reference_umap_with_test.csv"
    combined.to_csv(coordinates_path, index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(6.8, 5.3))
    colors = {"baseline": "#2563eb", "immobility": "#e11d48"}
    markers = {"CTRL training": "o", "test": "^"}
    dataset_labels = {"CTRL training": "CTRL training", "test": experimental_name}
    for (dataset, state), sub in combined.groupby(["dataset", "state"], sort=True):
        ax.scatter(
            sub["UMAP1"],
            sub["UMAP2"],
            s=32 if dataset == "test" else 24,
            alpha=0.72 if dataset == "test" else 0.42,
            color=colors.get(state, "#64756f"),
            marker=markers.get(dataset, "o"),
            edgecolor="white",
            linewidth=0.3,
            label=f"{dataset_labels.get(dataset, dataset)} · {state}",
        )
    ax.set_xlabel("CTRL reference UMAP 1")
    ax.set_ylabel("CTRL reference UMAP 2")
    ax.set_title(f"{experimental_name} projected into frozen CTRL UMAP")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    plot_path = output_dir / "ctrl_reference_umap_with_test.png"
    test_temporal_plot = plot_segmented_immobility_umap(
        test_coordinates,
        output_dir / "test_segmented_temporal_umap_in_ctrl_reference.png",
        dataset_name=experimental_name,
    )
    ctrl_coordinates_3d = pd.read_csv(
        reference_umap_result.get("coordinates_3d_csv")
        or reference_umap_result["coordinates_csv"]
    )
    group_mean_trajectory = baseline_aligned_group_umap_trajectory(
        ctrl_coordinates_3d,
        test_coordinates_3d,
        output_dir,
        experimental_name=experimental_name,
    )
    return {
        "n_test_samples": int(len(test_table)),
        "coordinates_csv": str(coordinates_path),
        "plot": fig_to_base64_and_file(fig, plot_path),
        "test_temporal_plot": test_temporal_plot,
        "group_mean_baseline_aligned": group_mean_trajectory,
    }


def event_locked_full_stroking_umap(
    ctrl_frame_csv: Path,
    ctrl_boris_path: Path,
    test_frame_csv: Path,
    test_boris_path: Path,
    reference_umap_result: dict[str, Any],
    output_dir: Path,
    experimental_name: str,
    pre_seconds: float = 5.0,
    stimulus_behavior: str = "stroking",
    response_seconds: float | None = None,
    ctrl_pre_seconds: float | None = None,
    test_pre_seconds: float | None = None,
    ctrl_stimulus_behavior: str | None = None,
    test_stimulus_behavior: str | None = None,
    ctrl_response_seconds: float | None = None,
    test_response_seconds: float | None = None,
) -> dict[str, Any]:
    """Plot pre-stimulus baseline through a complete sustained stimulus."""
    from facial_classifier_web.plot_event_locked_stroking_umap_trial import (
        build_event_grid,
        smooth,
    )
    from scipy.ndimage import gaussian_filter1d
    stimulus_behavior = str(stimulus_behavior).strip().lower()
    ctrl_stimulus = str(ctrl_stimulus_behavior or stimulus_behavior).strip().lower()
    test_stimulus = str(test_stimulus_behavior or stimulus_behavior).strip().lower()
    ctrl_pre = float(ctrl_pre_seconds if ctrl_pre_seconds is not None else pre_seconds)
    test_pre = float(test_pre_seconds if test_pre_seconds is not None else pre_seconds)
    ctrl_response = (
        ctrl_response_seconds
        if ctrl_response_seconds is not None
        else response_seconds
    )
    test_response = (
        test_response_seconds
        if test_response_seconds is not None
        else response_seconds
    )
    stimulus_label = (
        ctrl_stimulus
        if ctrl_stimulus == test_stimulus
        else f"{ctrl_stimulus} vs {test_stimulus}"
    )

    ctrl_grid, ctrl_features = build_event_grid(
        ctrl_frame_csv,
        ctrl_boris_path,
        "CTRL",
        ctrl_pre,
        41,
        stimulus_behavior=ctrl_stimulus,
        response_seconds=ctrl_response,
    )
    test_grid, test_features = build_event_grid(
        test_frame_csv,
        test_boris_path,
        "Experimental",
        test_pre,
        41,
        stimulus_behavior=test_stimulus,
        response_seconds=test_response,
    )
    if ctrl_grid.empty or test_grid.empty:
        return {
            "plot": "",
            "reason": (
                f"No matching CTRL {ctrl_stimulus} / test {test_stimulus} onset "
                "with a usable pre-stimulus interval."
            ),
        }

    combined = pd.concat([ctrl_grid, test_grid], ignore_index=True, sort=False)
    transform_bundle = joblib.load(reference_umap_result["transform_model"])
    expected_features = list(transform_bundle["feature_cols"])
    available_features = set(ctrl_features).intersection(test_features)
    projection_table = pd.DataFrame(index=combined.index)
    missing: list[str] = []
    for expected in expected_features:
        source = expected[:-3] if expected.endswith("_bc") else expected
        if source not in available_features:
            missing.append(expected)
            continue
        projection_table[expected] = pd.to_numeric(combined[source], errors="coerce")
    if missing:
        return {
            "plot": "",
            "reason": f"Event-locked {stimulus_label} data are missing frozen UMAP features: "
            + ", ".join(missing[:10]),
        }

    x = transform_bundle["imputer"].transform(
        projection_table[expected_features].to_numpy(dtype=float)
    )
    x = transform_bundle["scaler"].transform(x)
    reducer = transform_bundle.get("umap_3d") or transform_bundle["umap"]
    try:
        embedding = reducer.transform(x)
    except TypeError as exc:
        if "force_all_finite" not in str(exc):
            raise
        import umap.umap_ as umap_module
        from sklearn.utils.validation import check_array as sklearn_check_array

        def compatible_check_array(*args: Any, **kwargs: Any) -> Any:
            if "force_all_finite" in kwargs and "ensure_all_finite" not in kwargs:
                kwargs["ensure_all_finite"] = kwargs.pop("force_all_finite")
            return sklearn_check_array(*args, **kwargs)

        umap_module.check_array = compatible_check_array
        embedding = reducer.transform(x)
    if embedding.shape[1] < 3:
        return {"plot": "", "reason": "Frozen CTRL UMAP does not contain three dimensions."}

    dimensions = ["UMAP1", "UMAP2", "UMAP3"]
    for index, dimension in enumerate(dimensions):
        combined[dimension] = embedding[:, index]
    aligned_parts = []
    for (_, _), video in combined.groupby(["dataset_group", "video_id"], sort=False):
        video = video.copy()
        baseline_center = (
            video.loc[video["phase"].eq("pre5"), dimensions]
            .apply(pd.to_numeric, errors="coerce")
            .mean()
            .to_numpy(dtype=float)
        )
        video[dimensions] = video[dimensions].to_numpy(dtype=float) - baseline_center
        aligned_parts.append(video)
    aligned = pd.concat(aligned_parts, ignore_index=True)
    aligned_path = output_dir / "event_locked_pre5_full_stroking_umap_points.csv"
    aligned.to_csv(aligned_path, index=False, encoding="utf-8-sig")

    mouse_grid = aligned.groupby(
        ["dataset_group", "mouse_id", "phase", "phase_progress", "timeline"],
        as_index=False,
    )[dimensions].mean()
    group_grid = mouse_grid.groupby(
        ["dataset_group", "phase", "phase_progress", "timeline"],
        as_index=False,
    )[dimensions].mean()
    mouse_path = output_dir / "event_locked_pre5_full_stroking_mouse_grid.csv"
    group_path = output_dir / "event_locked_pre5_full_stroking_group_grid.csv"
    mouse_grid.to_csv(mouse_path, index=False, encoding="utf-8-sig")
    group_grid.to_csv(group_path, index=False, encoding="utf-8-sig")

    colors = {"CTRL": "#2563eb", "Experimental": "#dc2626"}
    labels = {"CTRL": "CTRL", "Experimental": experimental_name}
    counts = mouse_grid.groupby("dataset_group")["mouse_id"].nunique().to_dict()
    fig = plt.figure(figsize=(10.0, 5.1))
    layout = fig.add_gridspec(1, 2, width_ratios=[1.62, 1.0], wspace=0.12)
    ax3d = fig.add_subplot(layout[0, 0], projection="3d")
    ax_distance = fig.add_subplot(layout[0, 1])
    trajectory_arrays: dict[str, dict[str, np.ndarray]] = {}

    for group in ["CTRL", "Experimental"]:
        color = colors[group]
        pre = group_grid.loc[
            group_grid["dataset_group"].eq(group) & group_grid["phase"].eq("pre5")
        ].sort_values("phase_progress")
        stroke = group_grid.loc[
            group_grid["dataset_group"].eq(group) & group_grid["phase"].eq("stroking")
        ].sort_values("phase_progress")
        if pre.empty or stroke.empty:
            continue
        pre_smooth = smooth(pre[dimensions].to_numpy(dtype=float), sigma=0.55)
        stroke_smooth = smooth(stroke[dimensions].to_numpy(dtype=float), sigma=1.15)
        trajectory_arrays[group] = {
            "pre5": pre_smooth,
            "stroking": stroke_smooth,
        }
        ax3d.plot(
            pre_smooth[:, 0],
            pre_smooth[:, 1],
            pre_smooth[:, 2],
            color="#94a3b8",
            linestyle="--",
            linewidth=1.8,
        )
        ax3d.scatter(
            pre_smooth[:, 0],
            pre_smooth[:, 1],
            pre_smooth[:, 2],
            marker="D",
            s=28,
            facecolor="white",
            edgecolor=color,
            linewidth=0.9,
            depthshade=False,
        )
        ax3d.plot(
            np.r_[pre_smooth[-1, 0], stroke_smooth[:, 0]],
            np.r_[pre_smooth[-1, 1], stroke_smooth[:, 1]],
            np.r_[pre_smooth[-1, 2], stroke_smooth[:, 2]],
            color=color,
            linewidth=2.8,
        )
        sparse_markers = stroke_smooth[::10]
        ax3d.scatter(
            sparse_markers[:, 0],
            sparse_markers[:, 1],
            sparse_markers[:, 2],
            s=30,
            facecolor=color,
            edgecolor="white",
            linewidth=0.5,
            depthshade=False,
        )
        ax3d.text(
            stroke_smooth[-1, 0],
            stroke_smooth[-1, 1],
            stroke_smooth[-1, 2],
            f"  {labels[group]}",
            color=color,
            fontsize=9,
            weight="bold",
        )

        mouse = mouse_grid.loc[mouse_grid["dataset_group"].eq(group)].copy()
        mouse["distance"] = np.sqrt(np.square(mouse[dimensions]).sum(axis=1))
        summary = (
            mouse.groupby(["phase", "phase_progress", "timeline"])["distance"]
            .agg(mean="mean", sem="sem")
            .reset_index()
        )
        pre_distance = summary.loc[summary["phase"].eq("pre5")].sort_values("phase_progress")
        stroke_distance = summary.loc[summary["phase"].eq("stroking")].sort_values("phase_progress")
        pre_x = pre_distance["timeline"].to_numpy(dtype=float)
        stroke_x = stroke_distance["timeline"].to_numpy(dtype=float)
        pre_mean = gaussian_filter1d(
            pre_distance["mean"].to_numpy(dtype=float), 0.55, mode="nearest"
        )
        stroke_mean = gaussian_filter1d(
            stroke_distance["mean"].to_numpy(dtype=float), 1.15, mode="nearest"
        )
        ax_distance.plot(pre_x, pre_mean, color=color, linewidth=1.7, alpha=0.65)
        ax_distance.plot(
            np.r_[pre_x[-1], stroke_x],
            np.r_[pre_mean[-1], stroke_mean],
            color=color,
            linewidth=2.5,
            label=f"{labels[group]} (n={counts.get(group, 0)} mice)",
        )
        ax_distance.fill_between(
            stroke_x,
            np.maximum(
                0,
                stroke_mean
                - stroke_distance["sem"].fillna(0).to_numpy(dtype=float),
            ),
            stroke_mean + stroke_distance["sem"].fillna(0).to_numpy(dtype=float),
            color=color,
            alpha=0.10,
            linewidth=0,
        )

    ax3d.plot(
        [],
        [],
        [],
        color="#94a3b8",
        linestyle="--",
        marker="D",
        markerfacecolor="white",
        label="Pre-stimulus baseline (normalized to onset)",
    )
    ax3d.set_xlabel("UMAP 1")
    ax3d.set_ylabel("UMAP 2")
    ax3d.set_zlabel("UMAP 3")
    ax3d.set_title("a  Event-locked UMAP trajectory", loc="left", weight="bold")
    ax3d.view_init(elev=23, azim=-58)
    ax3d.grid(True, alpha=0.14)
    ax3d.legend(loc="upper left", fontsize=7)

    ax_distance.axvline(0, color="#111827", linestyle=":", linewidth=1.0)
    ax_distance.set_xlim(-1.02, 1.02)
    ax_distance.set_xticks(
        [-1, 0, 1],
        ["baseline start", "stimulus onset", "stimulus end"],
    )
    ax_distance.set_xlabel("Event-locked time")
    ax_distance.set_ylabel("Distance from pre-stimulus baseline")
    ax_distance.set_title("b  Facial-state displacement", loc="left", weight="bold")
    ax_distance.legend(loc="upper left")
    ax_distance.grid(axis="y", alpha=0.18)
    fig.suptitle(
        f"CTRL {ctrl_stimulus} (baseline {ctrl_pre:g}s) vs "
        f"{experimental_name} {test_stimulus} (baseline {test_pre:g}s)",
        fontsize=12,
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    plot_path = output_dir / (
        f"event_locked_pre_to_full_{classifier_core.safe_name(stimulus_label)}_umap.png"
    )
    plot = fig_to_base64_and_file(fig, plot_path)

    separation_view_plot = ""
    selected_view: dict[str, float] | None = None
    if {"CTRL", "Experimental"}.issubset(trajectory_arrays):
        from matplotlib.lines import Line2D
        from mpl_toolkits.mplot3d import proj3d

        view_fig = plt.figure(figsize=(11.2, 5.8))
        view_fig.suptitle(
            f"Continuous facial-state trajectory: CTRL vs {experimental_name}",
            fontsize=11,
            y=0.985,
        )
        timeline_ax = view_fig.add_axes([0.16, 0.80, 0.68, 0.11])
        timeline_ax.set_xlim(0, 1)
        timeline_ax.set_ylim(0, 1)
        timeline_ax.axis("off")
        start_x, onset_x, middle_x, end_x = 0.08, 0.31, 0.61, 0.92
        timeline_y = 0.43
        timeline_ax.plot(
            [start_x, onset_x],
            [timeline_y, timeline_y],
            color="#94a3b8",
            linestyle="--",
            linewidth=1.6,
        )
        timeline_ax.plot(
            [onset_x, end_x],
            [timeline_y, timeline_y],
            color="#111827",
            linewidth=1.7,
        )
        timeline_ax.scatter(
            start_x, timeline_y, marker="D", s=28,
            facecolor="white", edgecolor="#64748b", linewidth=0.9, zorder=3,
        )
        timeline_ax.scatter(
            onset_x, timeline_y, marker="o", s=34,
            facecolor="white", edgecolor="#111827", linewidth=1.0, zorder=3,
        )
        timeline_ax.scatter(
            middle_x, timeline_y, marker="s", s=30,
            color="#64748b", edgecolor="white", linewidth=0.5, zorder=3,
        )
        timeline_ax.scatter(
            end_x, timeline_y, marker="^", s=38,
            color="#111827", edgecolor="white", linewidth=0.5, zorder=3,
        )
        shared_stimulus = ctrl_stimulus == test_stimulus
        timeline_ax.text(
            (start_x + onset_x) / 2,
            0.72,
            f"pre-{stimulus_label} baseline" if shared_stimulus else "pre-stimulus baseline",
            ha="center",
            fontsize=7,
        )
        timeline_ax.text(
            (onset_x + end_x) / 2,
            0.72,
            f"complete {stimulus_label} period" if shared_stimulus else "normalized stimulus period",
            ha="center",
            fontsize=7,
        )
        timeline_ax.text(
            start_x,
            0.18,
            f"−{ctrl_pre:g} s" if shared_stimulus else "baseline\nstart",
            ha="center",
            va="top",
            fontsize=7,
        )
        timeline_ax.text(onset_x, 0.18, "onset\n0 s", ha="center", va="top", fontsize=7)
        timeline_ax.text(middle_x, 0.18, "50%", ha="center", va="top", fontsize=7)
        timeline_ax.text(end_x, 0.18, "end\n100%", ha="center", va="top", fontsize=7)

        original_ax = view_fig.add_axes([0.02, 0.05, 0.47, 0.70], projection="3d")
        separation_ax = view_fig.add_axes([0.51, 0.05, 0.47, 0.70], projection="3d")
        hero_axes = [original_ax, separation_ax]
        for group in ["CTRL", "Experimental"]:
            color = colors[group]
            pre_smooth = trajectory_arrays[group]["pre5"]
            stroke_smooth = trajectory_arrays[group]["stroking"]
            for hero in hero_axes:
                hero.plot(
                    pre_smooth[:, 0], pre_smooth[:, 1], pre_smooth[:, 2],
                    color=color, linestyle="--", linewidth=1.2, alpha=0.42,
                )
                hero.plot(
                    np.r_[pre_smooth[-1, 0], stroke_smooth[:, 0]],
                    np.r_[pre_smooth[-1, 1], stroke_smooth[:, 1]],
                    np.r_[pre_smooth[-1, 2], stroke_smooth[:, 2]],
                    color=color, linewidth=2.5,
                )
                for marker_index, marker, size in [
                    (0, "o", 30),
                    (len(stroke_smooth) // 2, "s", 32),
                    (len(stroke_smooth) - 1, "^", 38),
                ]:
                    hero.scatter(
                        *stroke_smooth[marker_index],
                        color=color,
                        marker=marker,
                        s=size,
                        edgecolor="white",
                        linewidth=0.6,
                        depthshade=False,
                        zorder=5,
                    )

        all_points = np.vstack(
            [
                trajectory_arrays[group][phase]
                for group in ["CTRL", "Experimental"]
                for phase in ["pre5", "stroking"]
            ]
        )
        limits = []
        for dimension_index in range(3):
            low = float(np.min(all_points[:, dimension_index]))
            high = float(np.max(all_points[:, dimension_index]))
            padding = max((high - low) * 0.08, 0.05)
            limits.append((low - padding, high + padding))
        for hero in hero_axes:
            hero.set_xlim(*limits[0])
            hero.set_ylim(*limits[1])
            hero.set_zlim(*limits[2])
            hero.set_xlabel("UMAP 1")
            hero.set_ylabel("UMAP 2")
            hero.set_zlabel("UMAP 3")
            hero.set_box_aspect((1.15, 1.15, 0.95))
            hero.grid(False)
            for axis in (hero.xaxis, hero.yaxis, hero.zaxis):
                axis.pane.set_facecolor((0.97, 0.97, 0.97, 0.55))
                axis.pane.set_edgecolor((1, 1, 1, 0))
        original_ax.view_init(elev=23, azim=-58)
        original_ax.set_title("a  Initial view", loc="left", fontsize=9, weight="bold")
        separation_ax.set_title(
            "b  Separation-oriented view",
            loc="left",
            fontsize=9,
            weight="bold",
        )
        view_fig.canvas.draw()

        ctrl_stroke = trajectory_arrays["CTRL"]["stroking"]
        experimental_stroke = trajectory_arrays["Experimental"]["stroking"]
        best_score = -np.inf
        best_elev, best_azim = 15.0, -67.0
        for candidate_elev in (10, 15, 20, 25, 30):
            for candidate_azim in range(-170, 11, 5):
                separation_ax.view_init(elev=candidate_elev, azim=candidate_azim)
                projection = separation_ax.get_proj()
                ctrl_x, ctrl_y, _ = proj3d.proj_transform(
                    ctrl_stroke[:, 0],
                    ctrl_stroke[:, 1],
                    ctrl_stroke[:, 2],
                    projection,
                )
                exp_x, exp_y, _ = proj3d.proj_transform(
                    experimental_stroke[:, 0],
                    experimental_stroke[:, 1],
                    experimental_stroke[:, 2],
                    projection,
                )
                pointwise_distance = np.sqrt(
                    np.square(ctrl_x - exp_x) + np.square(ctrl_y - exp_y)
                )
                all_x = np.r_[ctrl_x, exp_x]
                all_y = np.r_[ctrl_y, exp_y]
                projected_span = max(
                    float(np.ptp(all_x)),
                    float(np.ptp(all_y)),
                    1e-9,
                )
                score = float(np.mean(pointwise_distance) / projected_span)
                if score > best_score:
                    best_score = score
                    best_elev = float(candidate_elev)
                    best_azim = float(candidate_azim)
        separation_ax.view_init(elev=best_elev, azim=best_azim)
        selected_view = {
            "elevation_degrees": best_elev,
            "azimuth_degrees": best_azim,
            "projected_separation_score": float(best_score),
        }
        condition_handles = [
            Line2D([0], [0], color=colors[group], linewidth=2.5, label=labels[group])
            for group in ["CTRL", "Experimental"]
        ]
        marker_handles = [
            Line2D([0], [0], marker="o", linestyle="none", color="#475569", label=f"{stimulus_label} onset"),
            Line2D([0], [0], marker="s", linestyle="none", color="#475569", label="50%"),
            Line2D([0], [0], marker="^", linestyle="none", color="#475569", label=f"{stimulus_label} end"),
        ]
        condition_legend = original_ax.legend(
            handles=condition_handles,
            loc="upper left",
            bbox_to_anchor=(0.01, 0.99),
            fontsize=7,
        )
        original_ax.add_artist(condition_legend)
        separation_ax.legend(
            handles=marker_handles,
            loc="upper right",
            bbox_to_anchor=(0.99, 0.99),
            fontsize=6.5,
        )
        view_fig.text(
            0.5,
            0.012,
            "Both panels use identical UMAP coordinates and axis limits. "
            f"Only the camera angle changes; dashed = baseline, solid = {stimulus_label}.",
            ha="center",
            fontsize=6.5,
            color="#475569",
        )
        separation_view_plot = _save_nature_figure(
            view_fig,
            output_dir / f"event_locked_{stimulus_label}_umap_separation_view",
            tiff_dpi=600,
        )

    method = {
        "pre_stimulus_baseline": f"{pre_seconds:g} seconds immediately before {stimulus_label} onset",
        "stimulus_time": f"complete {stimulus_label} period normalized from onset to end",
        "embedding": "exact transform into the frozen CTRL UMAP space",
        "feature_correction": f"subtract each video's pre-{stimulus_label} feature centroid",
        "display_alignment": f"subtract each video's pre-{stimulus_label} UMAP centroid",
        "averaging": "video -> mouse -> group; equal mouse weight",
        "display_points": f"five baseline diamonds and five {stimulus_label} progress markers per group",
        "separation_view": selected_view,
        "separation_view_note": (
            "Camera angle selected to increase projected group-trajectory separation; "
            "UMAP coordinates and all statistics are unchanged."
        ),
        "inference": "exploratory visualization; not a significance test",
    }
    (output_dir / f"event_locked_pre_full_{stimulus_label}_method.json").write_text(
        json.dumps(method, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {
        "plot": plot,
        "separation_view_plot": separation_view_plot,
        "n_mice": counts,
        "coordinates_csv": str(aligned_path),
        "mouse_grid_csv": str(mouse_path),
        "group_grid_csv": str(group_path),
        "method": method,
    }


def _finite_float(value: Any) -> float | None:
    """Return a finite float for plotting, otherwise None."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _significance_stars(p_value: float | None) -> str:
    p_value = _finite_float(p_value)
    if p_value is None:
        return "n/a"
    if p_value < 0.0001:
        return "****"
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"


def _mouse_label_permutation(
    ctrl_values: np.ndarray, experimental_values: np.ndarray
) -> tuple[float | None, float | None]:
    ctrl_values = np.asarray(ctrl_values, dtype=float)
    experimental_values = np.asarray(experimental_values, dtype=float)
    ctrl_values = ctrl_values[np.isfinite(ctrl_values)]
    experimental_values = experimental_values[np.isfinite(experimental_values)]
    if not len(ctrl_values) or not len(experimental_values):
        return None, None
    observed = float(ctrl_values.mean() - experimental_values.mean())
    combined = np.concatenate([ctrl_values, experimental_values])
    n_ctrl = len(ctrl_values)
    n_total = len(combined)
    combinations = math.comb(n_total, n_ctrl)
    if combinations <= 100000:
        null = []
        all_indices = set(range(n_total))
        for ctrl_idx_tuple in itertools.combinations(range(n_total), n_ctrl):
            ctrl_idx = np.asarray(ctrl_idx_tuple, dtype=int)
            exp_idx = np.asarray(sorted(all_indices.difference(ctrl_idx_tuple)), dtype=int)
            null.append(float(combined[ctrl_idx].mean() - combined[exp_idx].mean()))
        null_array = np.asarray(null, dtype=float)
        p_value = float(np.mean(np.abs(null_array) >= abs(observed) - 1e-12))
    else:
        rng = np.random.default_rng(42)
        count = 0
        repeats = 10000
        for _ in range(repeats):
            shuffled = rng.permutation(combined)
            permuted = float(shuffled[:n_ctrl].mean() - shuffled[n_ctrl:].mean())
            count += abs(permuted) >= abs(observed) - 1e-12
        p_value = float((count + 1) / (repeats + 1))
    return observed, p_value


def _clean_feature_label(name: str) -> str:
    label = str(name)
    for suffix in ["_baseline_corrected", "_bc", "_zscore"]:
        if label.endswith(suffix):
            label = label[: -len(suffix)]
    return label.replace("_", " ")


def _save_nature_figure(fig: plt.Figure, stem: Path, tiff_dpi: int = 600) -> str:
    """Save an editable vector master, PDF, TIFF and browser PNG."""
    old_svg = matplotlib.rcParams.get("svg.fonttype")
    old_pdf = matplotlib.rcParams.get("pdf.fonttype")
    matplotlib.rcParams["svg.fonttype"] = "none"
    matplotlib.rcParams["pdf.fonttype"] = 42
    png_buffer = io.BytesIO()
    fig.savefig(png_buffer, format="png", dpi=180, bbox_inches="tight", facecolor="white")
    stem.with_suffix(".png").write_bytes(png_buffer.getvalue())
    fig.savefig(stem.with_suffix(".svg"), format="svg", bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), format="pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(
        stem.with_suffix(".tiff"), format="tiff", dpi=tiff_dpi,
        bbox_inches="tight", facecolor="white", pil_kwargs={"compression": "tiff_lzw"},
    )
    matplotlib.rcParams["svg.fonttype"] = old_svg
    matplotlib.rcParams["pdf.fonttype"] = old_pdf
    plt.close(fig)
    return base64.b64encode(png_buffer.getvalue()).decode("ascii")


def compute_feature_auc_statistics(
    ctrl_table: pd.DataFrame,
    experimental_table: pd.DataFrame,
    feature_cols: list[str],
    output_dir: Path,
    inference_unit: str = "video",
    response_behavior: str = "pleasure",
    experimental_name: str = "Experimental",
    reference_response_behavior: str = "pleasure",
    reference_name: str = "CTRL",
) -> dict[str, Any]:
    """Baseline-relative response AUC with selectable video/mouse inference."""
    from scipy import stats

    if inference_unit not in {"video", "mouse"}:
        raise ValueError("AUC statistics unit must be 'video' or 'mouse'.")
    response_behavior = str(response_behavior).strip().lower()
    reference_response_behavior = str(reference_response_behavior).strip().lower()

    required = {"video_id", "mouse_id", "behavior"}
    for name, table in [("CTRL", ctrl_table), ("Experimental", experimental_table)]:
        missing = sorted(required.difference(table.columns))
        if missing:
            raise ValueError(f"{name} parameter table lacks AUC columns: {', '.join(missing)}")
    usable_features = [feature for feature in feature_cols if feature in ctrl_table.columns and feature in experimental_table.columns]
    if not usable_features:
        raise ValueError("No common CTRL/experimental features are available for AUC statistics.")

    video_rows: list[dict[str, Any]] = []
    for dataset_group, source in [("CTRL", ctrl_table), ("Experimental", experimental_table)]:
        table = source.copy()
        target_behavior = (
            reference_response_behavior
            if dataset_group == "CTRL"
            else response_behavior
        )
        normalized_behavior = table["behavior"].astype(str).str.strip().str.lower()
        table["analysis_state"] = np.where(
            normalized_behavior.eq("baseline"), "baseline",
            np.where(normalized_behavior.eq(target_behavior), "response", "other"),
        )
        if {"bin_start_s", "bin_stop_s"}.issubset(table.columns):
            table["window_duration_s"] = (
                pd.to_numeric(table["bin_stop_s"], errors="coerce")
                - pd.to_numeric(table["bin_start_s"], errors="coerce")
            ).clip(lower=0)
        else:
            table["window_duration_s"] = 1.0
        for (video_id, mouse_id), video in table.groupby(["video_id", "mouse_id"], dropna=False, sort=True):
            baseline = video[video["analysis_state"] == "baseline"]
            immobility = video[video["analysis_state"] == "response"]
            if baseline.empty or immobility.empty:
                continue
            durations = pd.to_numeric(immobility["window_duration_s"], errors="coerce")
            positive_durations = durations[durations > 0]
            fallback_duration = float(positive_durations.median()) if len(positive_durations) else 1.0
            durations = durations.fillna(fallback_duration).where(durations > 0, fallback_duration).to_numpy(dtype=float)
            total_duration = float(durations.sum())
            for feature in usable_features:
                baseline_values = pd.to_numeric(baseline[feature], errors="coerce")
                response_values = pd.to_numeric(immobility[feature], errors="coerce").to_numpy(dtype=float)
                baseline_mean = float(baseline_values.mean())
                valid = np.isfinite(response_values) & np.isfinite(durations)
                if not np.isfinite(baseline_mean) or not valid.any():
                    continue
                corrected = response_values[valid] - baseline_mean
                raw_auc = float(np.sum(corrected * durations[valid]))
                valid_duration = float(np.sum(durations[valid]))
                video_rows.append(
                    {
                        "dataset_group": dataset_group,
                        "video_id": str(video_id),
                        "mouse_id": str(mouse_id),
                        "feature": feature,
                        "baseline_mean": baseline_mean,
                        "immobility_duration_s": valid_duration,
                        "auc_from_baseline": raw_auc,
                        "auc_from_baseline_per_second": raw_auc / valid_duration if valid_duration > 0 else np.nan,
                        "n_immobility_windows": int(valid.sum()),
                    }
                )
    video_auc = pd.DataFrame(video_rows)
    if video_auc.empty:
        raise ValueError("No videos contained both baseline and immobility windows for AUC statistics.")
    video_auc_path = output_dir / "feature_auc_video_level.csv"
    video_auc.to_csv(video_auc_path, index=False, encoding="utf-8-sig")
    mouse_auc = (
        video_auc.groupby(["dataset_group", "mouse_id", "feature"], as_index=False)
        .agg(
            auc_from_baseline_per_second=("auc_from_baseline_per_second", "mean"),
            n_videos=("video_id", "nunique"),
        )
    )
    mouse_auc_path = output_dir / "feature_auc_mouse_level.csv"
    mouse_auc.to_csv(mouse_auc_path, index=False, encoding="utf-8-sig")

    stats_rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(42)
    for feature in usable_features:
        mouse_feature = mouse_auc[mouse_auc["feature"] == feature]
        ctrl_mouse = mouse_feature.loc[mouse_feature["dataset_group"] == "CTRL", "auc_from_baseline_per_second"].to_numpy(dtype=float)
        exp_mouse = mouse_feature.loc[mouse_feature["dataset_group"] == "Experimental", "auc_from_baseline_per_second"].to_numpy(dtype=float)
        ctrl_video = video_auc.loc[(video_auc["feature"] == feature) & (video_auc["dataset_group"] == "CTRL"), "auc_from_baseline_per_second"].to_numpy(dtype=float)
        exp_video = video_auc.loc[(video_auc["feature"] == feature) & (video_auc["dataset_group"] == "Experimental"), "auc_from_baseline_per_second"].to_numpy(dtype=float)
        primary_ctrl = ctrl_video if inference_unit == "video" else ctrl_mouse
        primary_exp = exp_video if inference_unit == "video" else exp_mouse
        effect, permutation_p = _mouse_label_permutation(primary_ctrl, primary_exp)
        video_welch_p = float(stats.ttest_ind(ctrl_video, exp_video, equal_var=False, nan_policy="omit").pvalue) if len(ctrl_video) > 1 and len(exp_video) > 1 else None
        bootstrap_effects = []
        if len(primary_ctrl) and len(primary_exp):
            for _ in range(2000):
                bootstrap_effects.append(
                    float(rng.choice(primary_ctrl, len(primary_ctrl), replace=True).mean() - rng.choice(primary_exp, len(primary_exp), replace=True).mean())
                )
        ci_low, ci_high = (np.quantile(bootstrap_effects, [0.025, 0.975]).tolist() if bootstrap_effects else [None, None])
        stats_rows.append(
            {
                "feature": feature,
                "ctrl_primary_mean": float(np.mean(primary_ctrl)) if len(primary_ctrl) else None,
                "experimental_primary_mean": float(np.mean(primary_exp)) if len(primary_exp) else None,
                "ctrl_mouse_mean": float(np.mean(ctrl_mouse)) if len(ctrl_mouse) else None,
                "experimental_mouse_mean": float(np.mean(exp_mouse)) if len(exp_mouse) else None,
                "ctrl_minus_experimental": effect,
                "effect_bootstrap_ci_low": ci_low,
                "effect_bootstrap_ci_high": ci_high,
                "inference_unit": inference_unit,
                "permutation_p": permutation_p,
                "mouse_permutation_p": permutation_p if inference_unit == "mouse" else None,
                "video_permutation_p": permutation_p if inference_unit == "video" else None,
                "video_welch_p_descriptive_only": video_welch_p,
                "n_ctrl_mice": int(len(ctrl_mouse)),
                "n_experimental_mice": int(len(exp_mouse)),
                "n_ctrl_videos": int(len(ctrl_video)),
                "n_experimental_videos": int(len(exp_video)),
            }
        )
    stats_df = pd.DataFrame(stats_rows)
    stats_df["significance"] = stats_df["permutation_p"].map(_significance_stars)
    stats_df = stats_df.sort_values("permutation_p", na_position="last").reset_index(drop=True)
    stats_path = output_dir / "feature_auc_group_statistics.csv"
    stats_df.to_csv(stats_path, index=False, encoding="utf-8-sig")

    # Nature-style summary: effect with uncertainty, no decorative chart ink.
    plot_df = stats_df.dropna(subset=["ctrl_minus_experimental"]).sort_values("ctrl_minus_experimental").reset_index(drop=True)
    fig_height = max(4.5, 0.24 * len(plot_df) + 1.8)
    fig, ax = plt.subplots(figsize=(7.2, fig_height))
    y = np.arange(len(plot_df))
    effects = pd.to_numeric(plot_df["ctrl_minus_experimental"], errors="coerce").to_numpy(dtype=float)
    lows = pd.to_numeric(plot_df["effect_bootstrap_ci_low"], errors="coerce").to_numpy(dtype=float)
    highs = pd.to_numeric(plot_df["effect_bootstrap_ci_high"], errors="coerce").to_numpy(dtype=float)
    xerr = np.vstack([effects - lows, highs - effects])
    colors = np.where(
        pd.to_numeric(plot_df["permutation_p"], errors="coerce").to_numpy(dtype=float) < 0.05,
        "#D73027", "#4C78A8",
    )
    ax.errorbar(effects, y, xerr=xerr, fmt="none", ecolor="#9ca3af", elinewidth=0.8, capsize=2, zorder=1)
    ax.scatter(effects, y, c=colors, s=25, zorder=2)
    ax.axvline(0, color="#374151", linewidth=0.8, linestyle="--")
    ax.set_yticks(y, [_clean_feature_label(value) for value in plot_df["feature"]], fontsize=7)
    ax.set_xlabel(f"{reference_name} − {experimental_name} normalized AUC")
    ax.set_title("Facial response relative to baseline", loc="left", fontsize=11, pad=20)
    unit_label = "video" if inference_unit == "video" else "mouse"
    ax.text(0, 1.005, f"Points: {unit_label}-level mean difference; lines: bootstrap 95% CI", transform=ax.transAxes, fontsize=7, color="#4b5563")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    summary_plot = _save_nature_figure(fig, output_dir / "feature_auc_effect_summary", tiff_dpi=600)

    # All indicators: video dots are visible, mouse means are outlined diamonds.
    n_cols = 5
    n_rows = math.ceil(len(usable_features) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12.2, max(3.0, n_rows * 2.65)), squeeze=False)
    palette = {"CTRL": "#2F6BDE", "Experimental": "#D92F2F"}
    stats_lookup = stats_df.set_index("feature")
    for index, feature in enumerate(usable_features):
        ax = axes.flat[index]
        feature_video = video_auc[video_auc["feature"] == feature]
        feature_mouse = mouse_auc[mouse_auc["feature"] == feature]
        for x_pos, group in enumerate(["CTRL", "Experimental"]):
            values = feature_video.loc[feature_video["dataset_group"] == group, "auc_from_baseline_per_second"].to_numpy(dtype=float)
            jitter = np.linspace(-0.10, 0.10, len(values)) if len(values) > 1 else np.zeros(len(values))
            ax.scatter(np.full(len(values), x_pos) + jitter, values, s=13, color=palette[group], alpha=0.50, linewidth=0, zorder=1)
            mouse_values = feature_mouse.loc[feature_mouse["dataset_group"] == group, "auc_from_baseline_per_second"].to_numpy(dtype=float)
            if inference_unit == "mouse" and len(mouse_values):
                ax.scatter(np.full(len(mouse_values), x_pos), mouse_values, marker="D", s=24, facecolor="white", edgecolor=palette[group], linewidth=1.0, zorder=2)
            summary_values = values if inference_unit == "video" else mouse_values
            if len(summary_values):
                mean = float(np.mean(summary_values))
                sem = float(np.std(summary_values, ddof=1) / np.sqrt(len(summary_values))) if len(summary_values) > 1 else 0.0
                ax.errorbar(x_pos, mean, yerr=sem, fmt="_", markersize=13, color="#111827", capsize=2, linewidth=1.0, zorder=3)
        stat_row = stats_lookup.loc[feature]
        p_value = _finite_float(stat_row["permutation_p"])
        p_text = "p=n/a" if p_value is None else ("p<0.001" if p_value < 0.001 else f"p={p_value:.3g}")
        ax.set_title(f"{_clean_feature_label(feature)}\n{stat_row['significance']}  {p_text}", fontsize=7.5)
        ax.set_xticks([0, 1], [reference_name, experimental_name], fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.axhline(0, color="#9ca3af", linewidth=0.6, linestyle=":")
        ax.spines[["top", "right"]].set_visible(False)
    for index in range(len(usable_features), n_rows * n_cols):
        axes.flat[index].axis("off")
    fig.supylabel("Baseline-corrected AUC per second", fontsize=9)
    title_note = "each point and statistical n: video" if inference_unit == "video" else "points: videos; diamonds and statistical n: mice"
    fig.text(
        0.5,
        0.995,
        f"Video-level facial responses: {reference_name} vs {experimental_name} ({title_note}; bars: mean ± SEM)",
        ha="center",
        va="top",
        fontsize=11,
    )
    fig.tight_layout(rect=(0.02, 0.01, 1, 0.975))
    all_features_plot = _save_nature_figure(fig, output_dir / "feature_auc_video_level_all", tiff_dpi=300)

    nominal = stats_df[pd.to_numeric(stats_df["permutation_p"], errors="coerce") < 0.05]
    summary_text = (
        f"Tested {len(stats_df)} facial indicators using {inference_unit} as the independent unit. {len(nominal)} reached nominal "
        "p < 0.05. No multiple-comparison correction was applied."
    )
    if len(nominal):
        summary_text += " Significant indicators: " + ", ".join(nominal["feature"].astype(str)) + "."
    (output_dir / "feature_auc_significance_summary.txt").write_text(summary_text, encoding="utf-8")
    return {
        "n_features": int(len(stats_df)),
        "inference_unit": inference_unit,
        "response_behavior": response_behavior,
        "reference_response_behavior": reference_response_behavior,
        "reference_name": reference_name,
        "comparison_name": experimental_name,
        "n_nominal_significant": int(len(nominal)),
        "nominal_significant_features": nominal["feature"].astype(str).tolist(),
        "summary": summary_text,
        "statistics_note": (
            f"Each small point is one video. Primary p values use exact/Monte-Carlo group-label permutation with {inference_unit} as the independent unit. "
            "Stars and the significance summary use the unadjusted permutation p value; no FDR correction is applied."
        ),
        "video_auc_csv": str(video_auc_path),
        "mouse_auc_csv": str(mouse_auc_path),
        "statistics_csv": str(stats_path),
        "statistics": json.loads(stats_df.to_json(orient="records")),
        "summary_plot": summary_plot,
        "all_features_plot": all_features_plot,
    }


def ctrl_holdout_independence_report(
    ctrl_table: pd.DataFrame,
    test_table: pd.DataFrame,
    independence_unit: str = "mouse",
) -> dict[str, Any]:
    """Verify CTRL holdout separation at the selected inference unit."""
    independence_unit = str(independence_unit).strip().lower()
    if independence_unit not in {"mouse", "video"}:
        raise ValueError("CTRL holdout independence_unit must be mouse or video.")

    required_column = "video_id" if independence_unit == "video" else "mouse_id"
    if (
        required_column not in ctrl_table.columns
        or required_column not in test_table.columns
    ):
        raise ValueError(
            f"CTRL {independence_unit}-level holdout testing requires "
            f"{required_column} in both training and test data."
        )

    def normalized_ids(table: pd.DataFrame, column: str) -> set[str]:
        values = table[column].dropna().astype(str).str.strip()
        return {
            value.casefold()
            for value in values
            if value and value.casefold() not in {"nan", "none"}
        }

    train_ids = normalized_ids(ctrl_table, required_column)
    test_ids = normalized_ids(test_table, required_column)
    if not train_ids or not test_ids:
        raise ValueError(
            f"CTRL {independence_unit}-level holdout testing requires at least "
            f"one identifiable {independence_unit} in each dataset."
        )
    overlap = sorted(train_ids.intersection(test_ids))
    if overlap:
        unit_label = "videos/trials" if independence_unit == "video" else "mice"
        raise ValueError(
            f"CTRL holdout {unit_label} overlap with training data: "
            + ", ".join(overlap[:20])
            + f". Move every repeated {independence_unit} entirely into either "
            "training or test."
        )

    train_mice = (
        normalized_ids(ctrl_table, "mouse_id")
        if "mouse_id" in ctrl_table.columns
        else set()
    )
    test_mice = (
        normalized_ids(test_table, "mouse_id")
        if "mouse_id" in test_table.columns
        else set()
    )
    overlapping_mice = sorted(train_mice.intersection(test_mice))

    return {
        "passed": True,
        "independence_unit": independence_unit,
        "validation_scope": (
            "held-out trials from known mice"
            if independence_unit == "video"
            else "held-out unseen mice"
        ),
        "n_train_mice": int(len(train_mice)),
        "n_test_mice": int(len(test_mice)),
        "n_overlapping_mice": int(len(overlapping_mice)),
        "overlapping_mouse_ids": overlapping_mice,
        "n_train_videos": int(
            len(normalized_ids(ctrl_table, "video_id"))
            if "video_id" in ctrl_table.columns
            else 0
        ),
        "n_test_videos": int(
            len(normalized_ids(test_table, "video_id"))
            if "video_id" in test_table.columns
            else 0
        ),
        "n_overlapping_videos": 0 if independence_unit == "video" else None,
        "overlapping_video_ids": [] if independence_unit == "video" else None,
        "rule": (
            "No video_id may appear in both CTRL training and CTRL trial holdout; "
            "the same mouse may contribute different trials to both datasets."
            if independence_unit == "video"
            else "No mouse_id may appear in both CTRL training and CTRL mouse holdout data."
        ),
    }


def _hydrate_test_result(entry: dict[str, Any]) -> dict[str, Any]:
    """Load a full saved test result while preserving newer history metadata."""
    hydrated: dict[str, Any] = {}
    result_json = str(entry.get("result_json") or "").strip()
    if result_json and Path(result_json).exists():
        hydrated = json.loads(Path(result_json).read_text(encoding="utf-8"))
    hydrated.update(
        {
            key: value
            for key, value in entry.items()
            if value is not None and value != ""
        }
    )
    output_dir_text = str(hydrated.get("output_dir") or "").strip()
    if output_dir_text:
        output_dir = Path(output_dir_text)
        predictions_path = output_dir / "test_window_predictions.csv"
        if not hydrated.get("predictions_csv") and predictions_path.exists():
            hydrated["predictions_csv"] = str(predictions_path)
        fallback_json = output_dir / "test_result.json"
        if not hydrated.get("result_json") and fallback_json.exists():
            hydrated["result_json"] = str(fallback_json)
    return hydrated


def saved_test_catalog(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Return de-duplicated, fully hydrated independent test-set results."""
    candidates = list(result.get("test_history") or [])
    if result.get("test"):
        candidates.append(dict(result["test"]))
    catalog: dict[str, dict[str, Any]] = {}
    for index, raw_entry in enumerate(candidates, start=1):
        entry = _hydrate_test_result(dict(raw_entry))
        run_id = str(entry.get("test_run_id") or "").strip()
        if not run_id:
            output_name = Path(str(entry.get("output_dir") or "")).name
            run_id = output_name or f"legacy_test_{index}"
            entry["test_run_id"] = run_id
        catalog[run_id] = entry
    return list(catalog.values())


def plot_test_set_confusion_comparison(
    reference_result: dict[str, Any],
    comparison_result: dict[str, Any],
    output_dir: Path,
) -> str:
    """Side-by-side row-normalized confusion matrices for two frozen-model tests."""
    matrices = [
        np.asarray(reference_result.get("confusion_matrix"), dtype=float),
        np.asarray(comparison_result.get("confusion_matrix"), dtype=float),
    ]
    if any(matrix.shape != (2, 2) for matrix in matrices):
        return ""
    names = [
        str(reference_result.get("test_group_name") or "Reference test"),
        str(comparison_result.get("test_group_name") or "Comparison test"),
    ]
    responses = [
        str(reference_result.get("experimental_response_behavior") or "response"),
        str(comparison_result.get("experimental_response_behavior") or "response"),
    ]
    predicted_responses = [
        str(reference_result.get("model_positive_class") or responses[0]),
        str(comparison_result.get("model_positive_class") or responses[1]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.65))
    image = None
    for ax, matrix, name, response, predicted_response in zip(
        axes, matrices, names, responses, predicted_responses
    ):
        row_totals = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(
            matrix,
            row_totals,
            out=np.zeros_like(matrix, dtype=float),
            where=row_totals > 0,
        )
        image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
        for row in range(2):
            for column in range(2):
                value = int(matrix[row, column])
                percent = normalized[row, column] * 100
                ax.text(
                    column,
                    row,
                    f"{value}\n{percent:.1f}%",
                    ha="center",
                    va="center",
                    color="white" if normalized[row, column] > 0.55 else "#111827",
                    fontsize=9,
                )
        ax.set_xticks(
            [0, 1], ["baseline", predicted_response], rotation=22, ha="right"
        )
        ax.set_yticks([0, 1], ["baseline", response])
        ax.set_xlabel("Predicted CTRL-defined state")
        ax.set_ylabel("BORIS label")
        ax.set_title(name, fontsize=10, fontweight="bold")
    if image is not None:
        colorbar = fig.colorbar(image, ax=axes, fraction=0.03, pad=0.03)
        colorbar.set_label("Row fraction")
    fig.suptitle(
        "Frozen-model generalization across two independent test sets",
        fontsize=11,
        y=1.01,
    )
    fig.subplots_adjust(left=0.09, right=0.92, bottom=0.22, top=0.84, wspace=0.38)
    return _save_nature_figure(
        fig, output_dir / "independent_test_confusion_comparison", tiff_dpi=600
    )


def plot_test_set_umap_comparison(
    reference_result: dict[str, Any],
    comparison_result: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Overlay two independent tests in the same frozen CTRL UMAP coordinates."""
    datasets = []
    for name, test_result in [
        (
            str(reference_result.get("test_group_name") or "Reference test"),
            reference_result,
        ),
        (
            str(comparison_result.get("test_group_name") or "Comparison test"),
            comparison_result,
        ),
    ]:
        coordinate_path = Path(
            str((test_result.get("reference_umap") or {}).get("coordinates_csv") or "")
        )
        if not coordinate_path.is_file():
            return {
                "plot": "",
                "reason": f"Frozen CTRL UMAP coordinates were not found for {name}.",
            }
        coordinates = pd.read_csv(coordinate_path, low_memory=False)
        if "dataset" in coordinates.columns:
            coordinates = coordinates.loc[
                coordinates["dataset"].astype(str).eq("test")
            ].copy()
        if not {"UMAP1", "UMAP2"}.issubset(coordinates.columns):
            return {
                "plot": "",
                "reason": f"UMAP1/UMAP2 were not found for {name}.",
            }
        if "state" not in coordinates.columns:
            labels = pd.to_numeric(coordinates.get("label"), errors="coerce")
            coordinates["state"] = np.where(
                labels.eq(1),
                "response",
                np.where(labels.eq(0), "baseline", "unknown"),
            )
        coordinates["state"] = (
            coordinates["state"]
            .astype(str)
            .str.lower()
            .replace({"immobility": "response", "pleasure": "response", "music": "response"})
        )
        coordinates["test_set"] = name
        datasets.append(coordinates)
    combined = pd.concat(datasets, ignore_index=True, sort=False)
    combined.to_csv(
        output_dir / "independent_test_umap_coordinates.csv",
        index=False,
        encoding="utf-8-sig",
    )
    colors = ["#2563eb", "#dc2626"]
    names = [dataset["test_set"].iloc[0] for dataset in datasets]
    color_lookup = dict(zip(names, colors))
    marker_lookup = {"baseline": "o", "response": "^"}
    fig, ax = plt.subplots(figsize=(7.2, 5.5))
    rng = np.random.default_rng(20260728)
    for (test_set, state), subset in combined.groupby(
        ["test_set", "state"], sort=False
    ):
        if state not in marker_lookup:
            continue
        if len(subset) > 3500:
            subset = subset.iloc[
                np.sort(rng.choice(len(subset), 3500, replace=False))
            ]
        color = color_lookup[test_set]
        ax.scatter(
            pd.to_numeric(subset["UMAP1"], errors="coerce"),
            pd.to_numeric(subset["UMAP2"], errors="coerce"),
            s=18,
            alpha=0.34 if state == "baseline" else 0.48,
            marker=marker_lookup[state],
            facecolor="none" if state == "baseline" else color,
            edgecolor=color,
            linewidth=0.65,
            label=f"{test_set} · {state}",
        )
    ax.set_xlabel("Frozen CTRL UMAP 1")
    ax.set_ylabel("Frozen CTRL UMAP 2")
    ax.set_title(
        f"Independent tests in the same CTRL reference space",
        loc="left",
        fontweight="bold",
    )
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return {
        "plot": _save_nature_figure(
            fig, output_dir / "independent_test_frozen_ctrl_umap", tiff_dpi=600
        ),
        "coordinates_csv": str(
            output_dir / "independent_test_umap_coordinates.csv"
        ),
        "method": (
            "No UMAP was refit. Both independent tests use their coordinates "
            "transformed by the same UMAP fitted only on training CTRL."
        ),
    }


def compare_frozen_test_sets(
    reference_result: dict[str, Any],
    comparison_result: dict[str, Any],
    feature_cols: list[str],
    output_dir: Path,
    inference_unit: str,
    ctrl_response_behavior: str,
) -> dict[str, Any]:
    """Compare two independent datasets scored by the same frozen CTRL model."""
    output_dir.mkdir(parents=True, exist_ok=False)
    reference_name = str(
        reference_result.get("test_group_name") or "Reference test"
    )
    comparison_name = str(
        comparison_result.get("test_group_name") or "Comparison test"
    )
    reference_model = str(reference_result.get("selected_ctrl_model") or "")
    comparison_model = str(comparison_result.get("selected_ctrl_model") or "")
    if not reference_model or reference_model != comparison_model:
        raise ValueError(
            "Test-set comparison requires both datasets to use the same frozen CTRL model."
        )

    prediction_tables: list[pd.DataFrame] = []
    for dataset_group, name, test_result in [
        ("CTRL", reference_name, reference_result),
        ("Experimental", comparison_name, comparison_result),
    ]:
        predictions_path = Path(str(test_result.get("predictions_csv") or ""))
        if not predictions_path.is_file():
            raise FileNotFoundError(
                f"Saved window predictions were not found for {name}: {predictions_path}"
            )
        predictions = pd.read_csv(predictions_path, low_memory=False)
        if "true_state" not in predictions.columns:
            labels = pd.to_numeric(predictions.get("true_label"), errors="coerce")
            predictions["true_state"] = np.where(
                labels.eq(1),
                "immobility",
                np.where(labels.eq(0), "baseline", "unknown"),
            )
        required = {
            "video_id",
            "mouse_id",
            "true_state",
            "probability_immobility",
        }
        missing = sorted(required.difference(predictions.columns))
        if missing:
            raise ValueError(
                f"{name} predictions lack comparison columns: {', '.join(missing)}"
            )
        predictions["dataset_group"] = dataset_group
        predictions["comparison_dataset_name"] = name
        prediction_tables.append(predictions)
    combined = pd.concat(prediction_tables, ignore_index=True, sort=False)
    combined_path = output_dir / "combined_independent_test_predictions.csv"
    combined.to_csv(combined_path, index=False, encoding="utf-8-sig")

    probability_plot, _, probability_group_grid = (
        normalized_event_probability_trajectory(
            combined,
            output_dir,
            experimental_name=comparison_name,
            response_label=ctrl_response_behavior,
            reference_name=reference_name,
        )
    )
    probability_permutation = probability_group_permutation(
        combined,
        output_dir,
        experimental_name=comparison_name,
        reference_name=reference_name,
    )
    probability_summary = probability_summary_figure(
        combined,
        probability_group_grid,
        output_dir,
        inference_unit=inference_unit,
        response_behavior=ctrl_response_behavior,
        experimental_name=comparison_name,
        reference_name=reference_name,
    )
    confusion_plot = plot_test_set_confusion_comparison(
        reference_result, comparison_result, output_dir
    )
    umap_comparison = plot_test_set_umap_comparison(
        reference_result, comparison_result, output_dir
    )

    reference_parameter_path = Path(
        str(reference_result.get("parameter_csv") or "")
    )
    comparison_parameter_path = Path(
        str(comparison_result.get("parameter_csv") or "")
    )
    feature_auc_statistics: dict[str, Any] | None = None
    if reference_parameter_path.is_file() and comparison_parameter_path.is_file():
        reference_table = pd.read_csv(reference_parameter_path, low_memory=False)
        comparison_table = pd.read_csv(comparison_parameter_path, low_memory=False)
        feature_auc_dir = output_dir / "feature_auc"
        feature_auc_dir.mkdir(exist_ok=False)
        feature_auc_statistics = compute_feature_auc_statistics(
            reference_table,
            comparison_table,
            feature_cols,
            feature_auc_dir,
            inference_unit=inference_unit,
            response_behavior=str(
                comparison_result.get("experimental_response_behavior")
                or ctrl_response_behavior
            ),
            experimental_name=comparison_name,
            reference_response_behavior=str(
                reference_result.get("experimental_response_behavior")
                or ctrl_response_behavior
            ),
            reference_name=reference_name,
        )

    metric_rows = []
    for name, test_result in [
        (reference_name, reference_result),
        (comparison_name, comparison_result),
    ]:
        metrics = dict(test_result.get("metrics") or {})
        metric_rows.append(
            {
                "test_set": name,
                "test_set_role": test_result.get(
                    "test_set_role", "experimental"
                ),
                "response_behavior": test_result.get(
                    "experimental_response_behavior"
                ),
                "n_mice": test_result.get("n_mice"),
                "n_videos": test_result.get("n_videos"),
                "accuracy": metrics.get("accuracy"),
                "balanced_accuracy": metrics.get("balanced_accuracy"),
                "f1": metrics.get("f1"),
                "roc_auc": metrics.get("roc_auc"),
            }
        )
    metrics_path = output_dir / "test_set_metric_comparison.csv"
    pd.DataFrame(metric_rows).to_csv(
        metrics_path, index=False, encoding="utf-8-sig"
    )
    role_warning = (
        "The reference set is not marked as an independent CTRL holdout. "
        "The computation is valid, but it is not the intended CTRL-holdout versus "
        "experimental comparison."
        if reference_result.get("test_set_role") != "ctrl_holdout"
        else ""
    )
    return {
        "reference_test_run_id": reference_result.get("test_run_id"),
        "comparison_test_run_id": comparison_result.get("test_run_id"),
        "reference_name": reference_name,
        "comparison_name": comparison_name,
        "reference_role": reference_result.get(
            "test_set_role", "experimental"
        ),
        "comparison_role": comparison_result.get(
            "test_set_role", "experimental"
        ),
        "selected_ctrl_model": reference_model,
        "inference_unit": inference_unit,
        "ctrl_response_behavior": ctrl_response_behavior,
        "metrics": metric_rows,
        "metrics_csv": str(metrics_path),
        "combined_predictions_csv": str(combined_path),
        "confusion_matrix_plot": confusion_plot,
        "umap_comparison": umap_comparison,
        "probability_plot": probability_plot,
        "probability_summary": probability_summary,
        "probability_permutation": probability_permutation,
        "feature_auc_statistics": feature_auc_statistics,
        "role_warning": role_warning,
        "method_note": (
            "Both datasets were scored with the same model frozen from training CTRL. "
            f"Group p values use {inference_unit} as the independent unit and two-sided "
            "exact/Monte-Carlo label permutation. No multiple-comparison correction is applied."
        ),
    }


def apply_frozen_ctrl_model(
    test_table: pd.DataFrame,
    feature_cols: list[str],
    classifier_result: dict[str, Any],
    ctrl_umap_result: dict[str, Any],
    output_dir: Path,
    selected_model: str | None = None,
    ctrl_parameter_table: pd.DataFrame | None = None,
    statistics_unit: str = "video",
    response_behavior: str = "pleasure",
    experimental_name: str = "Experimental",
    music_response_seconds: float | None = None,
    test_set_role: str = "experimental",
    source_analysis_mode: str = "stroking",
    test_analysis_mode: str = "stroking",
    source_response_behavior: str = "pleasure",
    labels_available: bool = True,
    continuous_ctrl_predictions: pd.DataFrame | None = None,
    unlabeled_baseline_seconds: float | None = None,
    continuous_ctrl_method: dict[str, Any] | None = None,
    ctrl_stimulus_markers: pd.DataFrame | None = None,
) -> dict[str, Any]:
    test_set_role = str(test_set_role).strip().lower()
    if test_set_role not in {"experimental", "ctrl_holdout"}:
        raise ValueError("test_set_role must be experimental or ctrl_holdout.")
    independence_check = None
    if test_set_role == "ctrl_holdout":
        if ctrl_parameter_table is None:
            raise ValueError(
                "Independent CTRL testing requires the original CTRL training table."
            )
        independence_check = ctrl_holdout_independence_report(
            ctrl_parameter_table,
            test_table,
            independence_unit=statistics_unit,
        )
    test_kind = (
        (
            "CTRL held-out trials"
            if statistics_unit == "video"
            else "Independent CTRL mouse holdout"
        )
        if test_set_role == "ctrl_holdout"
        else "Experimental"
    )
    display_response = str(response_behavior).strip().lower()
    model_positive_class = str(source_response_behavior).strip().lower()
    if "behavior" in test_table.columns and "label" in test_table.columns:
        positive_rows = test_table.loc[
            pd.to_numeric(test_table["label"], errors="coerce").eq(1), "behavior"
        ].dropna()
        observed_positive_labels = [
            str(value).strip()
            for value in pd.unique(positive_rows.astype(str))
            if str(value).strip()
        ]
        if len(observed_positive_labels) == 1:
            display_response = observed_positive_labels[0]
    missing = [column for column in feature_cols if column not in test_table.columns]
    if missing:
        raise ValueError("Test set is missing CTRL model features: " + ", ".join(missing[:20]))
    model_name = str(
        selected_model
        or classifier_result.get("recommended_model")
        or classifier_result["best_model"]
    )
    available_models = set((classifier_result.get("models") or {}).keys())
    if model_name not in available_models:
        raise ValueError(
            f"Selected CTRL model {model_name!r} is unavailable. "
            f"Available models: {', '.join(sorted(available_models))}"
        )
    model_path = Path(classifier_result["output_dir"]) / f"final_model_{classifier_core.safe_name(model_name)}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Frozen CTRL model file was not found: {model_path}")
    model = joblib.load(model_path)
    x_test = test_table[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not labels_available:
        if test_set_role != "experimental":
            raise ValueError("Unlabeled full-video inference is available only for experimental datasets.")
        if continuous_ctrl_predictions is None or continuous_ctrl_predictions.empty:
            raise ValueError("Continuous CTRL predictions are required for an unlabeled comparison.")
        baseline_reference_seconds = float(unlabeled_baseline_seconds or 30.0)
        y_pred = np.asarray(model.predict(x_test), dtype=int)
        y_probability = positive_probability(model, x_test)
        metadata_cols = [
            column
            for column in [
                "video_id", "mouse_id", "trial_id", "behavior", "analysis_phase",
                "bin_start_s", "bin_stop_s", "behavior_event_id", "behavior_event_index",
                "event_start_s", "event_stop_s", "time_from_event_onset_s", "event_progress",
            ]
            if column in test_table.columns
        ]
        predictions = test_table[metadata_cols].reset_index(drop=True).copy()
        predictions["annotation_available"] = False
        predictions["true_label"] = np.nan
        predictions["true_state"] = predictions.get(
            "analysis_phase", pd.Series("unlabeled_video", index=predictions.index)
        )
        predictions["predicted_label"] = y_pred
        predictions["predicted_state"] = np.where(
            y_pred == 1, model_positive_class, "baseline"
        )
        predictions["probability_immobility"] = y_probability
        predictions[f"probability_{model_positive_class}"] = y_probability
        predictions["annotated_response_behavior"] = "unlabeled"
        predictions["model_positive_class"] = model_positive_class
        predictions["source_analysis_mode"] = source_analysis_mode
        predictions["test_analysis_mode"] = test_analysis_mode
        predictions["dataset_group"] = experimental_name
        predictions["test_set_role"] = test_set_role
        predictions["test_set_name"] = experimental_name
        predictions["prediction_source"] = f"frozen CTRL {model_name}"
        predictions_path = output_dir / "test_window_predictions.csv"
        predictions.to_csv(predictions_path, index=False, encoding="utf-8-sig")

        full_video_probability = plot_full_video_probability_comparison(
            continuous_ctrl_predictions,
            predictions,
            output_dir,
            experimental_name,
            model_positive_class,
            baseline_reference_seconds,
            normalize_video_time=True,
            ctrl_stimulus_markers=ctrl_stimulus_markers,
        )
        summary_rows: list[dict[str, Any]] = []
        for video_id, sub in predictions.groupby("video_id", sort=True):
            phase = sub.get(
                "analysis_phase", pd.Series("unlabeled_video", index=sub.index)
            ).astype(str)
            baseline_mean = pd.to_numeric(
                sub.loc[phase.eq("baseline_reference"), "probability_immobility"],
                errors="coerce",
            ).mean()
            post_mean = pd.to_numeric(
                sub.loc[~phase.eq("baseline_reference"), "probability_immobility"],
                errors="coerce",
            ).mean()
            summary_rows.append(
                {
                    "video_id": video_id,
                    "mouse_id": str(sub["mouse_id"].iloc[0]) if "mouse_id" in sub else "",
                    "baseline_reference_mean_probability": baseline_mean,
                    "remaining_video_mean_probability": post_mean,
                    "remaining_minus_baseline_probability": post_mean - baseline_mean,
                }
            )
        video_summary = pd.DataFrame(summary_rows)
        video_summary_path = output_dir / "test_video_probability_summary.csv"
        video_summary.to_csv(video_summary_path, index=False, encoding="utf-8-sig")
        return {
            "selected_ctrl_model": model_name,
            "test_group_name": experimental_name,
            "test_set_role": test_set_role,
            "test_set_role_label": "Experimental",
            "independence_check": None,
            "recommended_ctrl_model": str(
                classifier_result.get("recommended_model") or classifier_result["best_model"]
            ),
            "model_locked_before_test": True,
            "labels_available": False,
            "experimental_response_behavior": "unlabeled",
            "model_positive_class": model_positive_class,
            "source_analysis_mode": source_analysis_mode,
            "test_analysis_mode": test_analysis_mode,
            "cross_stimulus": bool(source_analysis_mode != test_analysis_mode),
            "interpretation_note": (
                "No BORIS file was supplied. The first "
                f"{baseline_reference_seconds:g} seconds of each video are used only as the "
                "baseline reference for feature correction; all later windows remain unlabeled. "
                "Therefore no confusion matrix, ROC-AUC, classifier accuracy, or label-based p value is reported."
            ),
            "n_windows": int(len(predictions)),
            "n_videos": int(predictions["video_id"].nunique()),
            "n_mice": int(predictions["mouse_id"].nunique()) if "mouse_id" in predictions else None,
            "metrics": {},
            "confusion_matrix": None,
            "confusion_matrix_plot": "",
            "probability_plot": full_video_probability["plot"],
            "test_only_probability_plot": "",
            "full_video_probability": full_video_probability,
            "probability_curve_method": (
                "Raw model probabilities are aligned after independently normalizing each "
                "video from 0 (start) to 1 (end). Original CTRL BORIS labels provide the "
                "stroking start/end markers; no stimulus marker is invented for unlabeled videos. "
                "CTRL is scored with leave-one-mouse-out full-video models; the experimental "
                "group is scored with the locked final CTRL model. Curves are video-level mean ± SEM."
            ),
            "continuous_ctrl_method": continuous_ctrl_method or {},
            "probability_permutation": None,
            "probability_summary": None,
            "predictions_csv": str(predictions_path),
            "video_summary_csv": str(video_summary_path),
            "reference_umap": {
                "plot": "",
                "reason": "Unlabeled full-video mode currently reports probability timecourses only.",
            },
            "feature_auc_statistics": None,
        }

    y_true = pd.to_numeric(test_table["label"], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(y_true)
    if not valid.any():
        raise ValueError(f"Test BORIS file produced no baseline/{display_response} labels.")
    y_true_int = y_true[valid].astype(int)
    observed_labels = set(np.unique(y_true_int).tolist())
    if not {0, 1}.issubset(observed_labels):
        raise ValueError(
            f"Test BORIS matching produced no {display_response!r} response windows. "
            f"Only labels {sorted(observed_labels)} were found. Select the response behavior that actually exists "
            "in the BORIS Behavior column and confirm that its video names match the uploaded DLC CSV files."
        )
    y_pred = np.asarray(model.predict(x_test[valid]), dtype=int)
    y_probability = positive_probability(model, x_test[valid])

    metadata_cols = [
        c for c in [
            "video_id", "mouse_id", "trial_id", "behavior", "bin_start_s", "bin_stop_s",
            "behavior_event_id", "behavior_event_index", "event_start_s", "event_stop_s",
            "time_from_event_onset_s", "event_progress",
        ]
        if c in test_table.columns
    ]
    predictions = test_table.loc[valid, metadata_cols].reset_index(drop=True).copy()
    predictions["true_label"] = y_true_int
    predictions["true_state"] = np.where(y_true_int == 1, "immobility", "baseline")
    predictions["predicted_label"] = y_pred
    predictions["predicted_state"] = np.where(y_pred == 1, "immobility", "baseline")
    predictions["probability_immobility"] = y_probability
    predictions[f"probability_{display_response}"] = y_probability
    predictions["annotated_response_behavior"] = response_behavior
    predictions["model_positive_class"] = model_positive_class
    predictions["source_analysis_mode"] = source_analysis_mode
    predictions["test_analysis_mode"] = test_analysis_mode
    predictions["dataset_group"] = "Experimental"
    predictions["test_set_role"] = test_set_role
    predictions["test_set_name"] = experimental_name
    predictions["prediction_source"] = f"frozen CTRL {model_name}"
    predictions_path = output_dir / "test_window_predictions.csv"
    predictions.to_csv(predictions_path, index=False, encoding="utf-8-sig")

    cm = confusion_matrix(y_true_int, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(value) for value in cm.ravel()]
    metrics = {
        "accuracy": float(accuracy_score(y_true_int, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_int, y_pred)),
        "f1": float(f1_score(y_true_int, y_pred, zero_division=0)),
        "sensitivity_immobility": float(tp / (tp + fn)) if tp + fn else None,
        "specificity_baseline": float(tn / (tn + fp)) if tn + fp else None,
        "roc_auc": float(roc_auc_score(y_true_int, y_probability)) if len(np.unique(y_true_int)) == 2 else None,
    }
    metrics[f"sensitivity_{display_response}"] = metrics["sensitivity_immobility"]
    (output_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    confusion_plot = plot_binary_confusion_matrix(
        cm,
        output_dir / "test_confusion_matrix.png",
        f"{experimental_name} test set",
        response_label=display_response,
        predicted_response_label=model_positive_class,
    )
    test_only_probability_plot, aligned_predictions = plot_test_probability_curve(
        predictions,
        output_dir / "test_probability_timecourse_only.png",
        response_label=display_response,
        dataset_name=experimental_name,
        model_state_label=model_positive_class,
    )
    aligned_predictions.to_csv(
        output_dir / "test_window_predictions_time_aligned.csv", index=False, encoding="utf-8-sig"
    )

    ctrl_oof = load_ctrl_oof_predictions(classifier_result, ctrl_umap_result, model_name)
    combined_probability = pd.concat([ctrl_oof, predictions], ignore_index=True, sort=False)
    combined_probability.to_csv(
        output_dir / "ctrl_oof_and_experimental_probability_windows.csv",
        index=False,
        encoding="utf-8-sig",
    )
    probability_plot, probability_mouse_grid, probability_group_grid = (
        normalized_event_probability_trajectory(
            combined_probability,
            output_dir,
            experimental_name=experimental_name,
            response_label=display_response,
            model_state_label=model_positive_class,
        )
    )
    probability_permutation = probability_group_permutation(
        combined_probability,
        output_dir,
        experimental_name=experimental_name,
    )
    probability_summary = probability_summary_figure(
        combined_probability,
        probability_group_grid,
        output_dir,
        inference_unit=statistics_unit,
        response_behavior=response_behavior,
        experimental_name=experimental_name,
        model_response_behavior=model_positive_class,
    )

    summary_rows = []
    summary_group_cols = [c for c in ["video_id", "mouse_id"] if c in predictions.columns]
    for group_key, sub in predictions.groupby(summary_group_cols, dropna=False, sort=True):
        key_values = group_key if isinstance(group_key, tuple) else (group_key,)
        baseline_mean = sub.loc[sub["true_label"] == 0, "probability_immobility"].mean()
        immobility_mean = sub.loc[sub["true_label"] == 1, "probability_immobility"].mean()
        row = dict(zip(summary_group_cols, key_values))
        row.update(
            {
                "baseline_mean_probability": baseline_mean,
                "immobility_mean_probability": immobility_mean,
                "immobility_minus_baseline_probability": immobility_mean - baseline_mean,
                "immobility_predicted_as_baseline_fraction": (
                    (sub.loc[sub["true_label"] == 1, "predicted_label"] == 0).mean()
                ),
            }
        )
        summary_rows.append(row)
    video_summary = pd.DataFrame(summary_rows)
    video_summary_path = output_dir / "test_video_probability_summary.csv"
    video_summary.to_csv(video_summary_path, index=False, encoding="utf-8-sig")
    reference_umap = project_test_to_ctrl_umap(
        test_table,
        ctrl_umap_result,
        output_dir,
        experimental_name=experimental_name,
    )
    feature_auc_statistics = (
        compute_feature_auc_statistics(
            ctrl_parameter_table,
            test_table,
            feature_cols,
            output_dir,
            statistics_unit,
            response_behavior,
            experimental_name,
        )
        if ctrl_parameter_table is not None
        else None
    )
    return {
        "selected_ctrl_model": model_name,
        "test_group_name": experimental_name,
        "test_set_role": test_set_role,
        "test_set_role_label": test_kind,
        "independence_check": independence_check,
        "recommended_ctrl_model": str(
            classifier_result.get("recommended_model") or classifier_result["best_model"]
        ),
        "model_locked_before_test": True,
        "labels_available": True,
        "experimental_response_behavior": response_behavior,
        "model_positive_class": model_positive_class,
        "source_analysis_mode": source_analysis_mode,
        "test_analysis_mode": test_analysis_mode,
        "cross_stimulus": bool(source_analysis_mode != test_analysis_mode),
        "interpretation_note": (
            (
                (
                    "This video-level CTRL holdout contains complete trials that "
                    "were absent from training; the same mouse may occur in both "
                    "datasets. Its metrics measure within-mouse generalization to "
                    "new trials, not generalization to unseen mice."
                    if statistics_unit == "video"
                    else
                    "This mouse-level CTRL holdout contains mice that were absent "
                    "from training. Its metrics measure locked-model generalization "
                    "to unseen CTRL mice."
                )
                + " It was not used for feature selection, model selection, LOMO, "
                "or permutation."
            )
            if test_set_role == "ctrl_holdout"
            else (
                (
                    f"Cross-stimulus decoding: BORIS {display_response} windows from the "
                    f"{test_analysis_mode} test set are scored for resemblance to the frozen "
                    f"CTRL {source_analysis_mode}-trained {model_positive_class} pattern. "
                    "The confusion matrix measures cross-decoding against the target BORIS "
                    "windows; it does not prove that the two stimuli evoke an identical "
                    "pleasure state."
                )
                if source_analysis_mode != test_analysis_mode
                else
                "Experimental stroking windows are scored for resemblance to the CTRL-defined pleasure pattern; "
                "they are not relabelled as true pleasure."
                if response_behavior == "stroking"
                else (
                    (
                        f"Experimental positive windows run from the BORIS music onset "
                        f"through the first {music_response_seconds:g} seconds."
                        if music_response_seconds is not None
                        else "Experimental positive windows run from the BORIS music onset to the end of each video."
                    )
                    if response_behavior == "music"
                    else "Experimental positive windows use the BORIS pleasure annotation."
                )
            )
        ),
        "n_windows": int(len(predictions)),
        "n_videos": int(predictions["video_id"].nunique()) if "video_id" in predictions else None,
        "n_mice": int(predictions["mouse_id"].nunique()) if "mouse_id" in predictions else None,
        "metrics": metrics,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_plot": confusion_plot,
        "probability_plot": probability_plot,
        "test_only_probability_plot": test_only_probability_plot,
        "probability_curve_method": (
            f"Training CTRL uses leave-one-mouse-out out-of-fold probabilities; {test_kind} uses the locked frozen model. "
            "Each window probability is corrected by subtracting its own video's mean baseline probability. "
            f"BORIS baseline and {display_response} segments are normalized separately, "
            "with equal event-to-video-to-mouse weighting."
        ),
        "probability_permutation": probability_permutation,
        "probability_summary": probability_summary,
        "probability_mouse_grid_csv": str(output_dir / "probability_trajectory_mouse_grid.csv"),
        "probability_group_grid_csv": str(output_dir / "probability_trajectory_group_mean.csv"),
        "predictions_csv": str(predictions_path),
        "video_summary_csv": str(video_summary_path),
        "reference_umap": reference_umap,
        "feature_auc_statistics": feature_auc_statistics,
    }


def pipeline_test_comparison_worker(
    task_id: str,
    task_dir: Path,
    reference_test_run_id: str,
    comparison_test_run_id: str,
) -> None:
    """Compare two saved independent tests without retraining the CTRL model."""
    try:
        result_path = task_dir / "result.json"
        result = json.loads(result_path.read_text(encoding="utf-8"))
        catalog = {
            str(entry["test_run_id"]): entry
            for entry in saved_test_catalog(result)
        }
        if reference_test_run_id not in catalog:
            raise ValueError(
                f"Reference test {reference_test_run_id!r} was not found."
            )
        if comparison_test_run_id not in catalog:
            raise ValueError(
                f"Comparison test {comparison_test_run_id!r} was not found."
            )
        if reference_test_run_id == comparison_test_run_id:
            raise ValueError("Choose two different independent test sets.")
        reference_result = catalog[reference_test_run_id]
        comparison_result = catalog[comparison_test_run_id]
        update_task(
            task_id,
            status="running",
            message="Loading frozen-model predictions from both independent test sets",
            progress=12.0,
        )
        comparison_id = (
            f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_"
            f"{uuid.uuid4().hex[:6]}"
        )
        output_dir = task_dir / "06_test_set_comparisons" / comparison_id
        workflow = result.get("workflow", {})
        classifier_result = result.get("classifier", {})
        update_task(
            task_id,
            message="Comparing test-set probability, confusion matrices, and feature AUC",
            progress=34.0,
        )
        comparison = compare_frozen_test_sets(
            reference_result,
            comparison_result,
            list(classifier_result.get("feature_cols") or []),
            output_dir,
            inference_unit=str(workflow.get("statistics_unit", "video")),
            ctrl_response_behavior=str(
                workflow.get("ctrl_response_behavior", "pleasure")
            ),
        )
        comparison["comparison_id"] = comparison_id
        comparison["completed_at"] = now_text()
        comparison["output_dir"] = str(output_dir)
        comparison["result_json"] = str(
            output_dir / "test_set_comparison_result.json"
        )
        (output_dir / "test_set_comparison_result.json").write_text(
            json.dumps(comparison, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        history = result.setdefault("test_comparison_history", [])
        history.append(
            {
                "comparison_id": comparison_id,
                "completed_at": comparison["completed_at"],
                "reference_test_run_id": reference_test_run_id,
                "comparison_test_run_id": comparison_test_run_id,
                "reference_name": comparison["reference_name"],
                "comparison_name": comparison["comparison_name"],
                "selected_ctrl_model": comparison["selected_ctrl_model"],
                "inference_unit": comparison["inference_unit"],
                "output_dir": str(output_dir),
                "result_json": comparison["result_json"],
            }
        )
        result["test_comparison"] = comparison
        result_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        update_task(
            task_id,
            message="Packaging test-set comparison outputs",
            progress=94.0,
        )
        zip_directory(task_dir)
        update_task(
            task_id,
            status="complete",
            message=(
                f"Independent test comparison complete: "
                f"{comparison['reference_name']} vs {comparison['comparison_name']}"
            ),
            progress=100.0,
            result=result,
        )
    except Exception as exc:
        update_task(
            task_id,
            status="failed",
            message="Independent test-set comparison failed",
            progress=100.0,
            error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
        )


def pipeline_selected_test_worker(
    task_id: str,
    task_dir: Path,
    test_boris_path: Path | None,
    test_dlc_paths: list[Path],
    selected_model: str,
    response_behavior: str,
    test_group_name: str,
    test_set_role: str,
    test_analysis_mode: str = "same",
    test_baseline_seconds: float | None = None,
    test_music_response_seconds: float | None = None,
    unlabeled_baseline_seconds: float = 30.0,
    unlabeled_fps: float = 30.0,
) -> None:
    """Apply one explicitly locked CTRL model without retraining it."""
    try:
        result_path = task_dir / "result.json"
        result = json.loads(result_path.read_text(encoding="utf-8"))
        analysis_mode = str(result.get("workflow", {}).get("analysis_mode", "stroking"))
        baseline_seconds = float(result.get("workflow", {}).get("baseline_seconds", 30.0))
        music_response_seconds = result.get("workflow", {}).get("music_response_seconds")
        if music_response_seconds is not None:
            music_response_seconds = float(music_response_seconds)
        source_response_behavior = str(
            result.get("workflow", {}).get(
                "ctrl_response_behavior",
                "music" if analysis_mode == "music" else "pleasure",
            )
        )
        test_settings = resolve_locked_test_settings(
            analysis_mode,
            test_analysis_mode,
            response_behavior,
            baseline_seconds,
            music_response_seconds,
            test_baseline_seconds,
            test_music_response_seconds,
        )
        test_analysis_mode = str(test_settings["test_analysis_mode"])
        response_behavior = str(test_settings["response_behavior"])
        resolved_test_baseline_seconds = float(test_settings["baseline_seconds"])
        resolved_test_music_response_seconds = test_settings["music_response_seconds"]
        pcutoff = float(
            result.get("workflow", {}).get(
                "pcutoff", preprocessing_pipe.LIKELIHOOD_THRESHOLD
            )
        )
        classifier_result = result["classifier"]
        available_models = set((classifier_result.get("models") or {}).keys())
        if selected_model not in available_models:
            raise ValueError(
                f"Selected model {selected_model!r} is unavailable. "
                f"Available models: {', '.join(sorted(available_models))}"
            )

        update_task(
            task_id,
            status="running",
            message=f"Locked {selected_model}; preprocessing independent test set",
            progress=8.0,
        )
        labels_available = test_boris_path is not None
        test_input_dir = (
            test_boris_path.parent if test_boris_path is not None else test_dlc_paths[0].parent
        )
        test_run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        test_preprocessing_dir = task_dir / "04_test_preprocessing" / test_run_id
        if labels_available:
            test_frames, test_table, _, test_parameter_csv = prepare_dataset(
                test_input_dir,
                test_preprocessing_dir,
                test_boris_path.name,
                str(result["workflow"]["feature_mode"]),
                float(result["workflow"]["bin_seconds"]),
                response_behavior=response_behavior,
                analysis_mode=test_analysis_mode,
                baseline_seconds=resolved_test_baseline_seconds,
                music_response_seconds=resolved_test_music_response_seconds,
                pcutoff=pcutoff,
            )
            continuous_ctrl_predictions = None
            continuous_ctrl_method = None
            ctrl_stimulus_markers = None
        else:
            test_frames, test_table, _, test_parameter_csv, _ = (
                prepare_unlabeled_continuous_dataset(
                    test_input_dir,
                    test_preprocessing_dir,
                    test_dlc_paths,
                    str(result["workflow"]["feature_mode"]),
                    float(result["workflow"]["bin_seconds"]),
                    float(unlabeled_baseline_seconds),
                    float(unlabeled_fps),
                    pcutoff,
                )
            )

            update_task(
                task_id,
                message="Preparing leakage-free full-video CTRL reference curve",
                progress=45.0,
            )
            ctrl_parameter_table_for_cache = pd.read_csv(
                result["workflow"]["parameter_csv"], low_memory=False
            )
            cache_name = classifier_core.safe_name(
                "v1_"
                f"{selected_model}_b{float(unlabeled_baseline_seconds):g}_"
                f"fps{float(unlabeled_fps):g}_bin{float(result['workflow']['bin_seconds']):g}_"
                f"pc{pcutoff:g}_{result['workflow']['feature_mode']}"
            )
            ctrl_cache_dir = task_dir / "07_continuous_ctrl_cache" / cache_name
            cached_predictions_path = ctrl_cache_dir / "ctrl_continuous_lomo_predictions.csv"
            cached_method_path = ctrl_cache_dir / "continuous_ctrl_method.json"
            if cached_predictions_path.is_file() and cached_method_path.is_file():
                continuous_ctrl_predictions = pd.read_csv(
                    cached_predictions_path, low_memory=False
                )
                continuous_ctrl_method = json.loads(
                    cached_method_path.read_text(encoding="utf-8")
                )
                continuous_ctrl_method["cache_reused"] = True
            else:
                ctrl_input_dir = task_dir / "ctrl_input_files"
                ctrl_dlc_paths = sorted(
                    path for path in ctrl_input_dir.glob("*.csv") if "DLC" in path.name
                )
                if not ctrl_dlc_paths:
                    raise FileNotFoundError(
                        f"No saved CTRL DLC CSV files were found in {ctrl_input_dir}."
                    )
                ctrl_preprocessing_dir = ctrl_cache_dir / "preprocessing"
                _, continuous_ctrl_table, _, _, _ = prepare_unlabeled_continuous_dataset(
                    ctrl_input_dir,
                    ctrl_preprocessing_dir,
                    ctrl_dlc_paths,
                    str(result["workflow"]["feature_mode"]),
                    float(result["workflow"]["bin_seconds"]),
                    float(unlabeled_baseline_seconds),
                    float(unlabeled_fps),
                    pcutoff,
                    video_metadata=ctrl_parameter_table_for_cache,
                )
                continuous_ctrl_predictions, continuous_ctrl_method = (
                    score_continuous_ctrl_lomo(
                        continuous_ctrl_table,
                        ctrl_parameter_table_for_cache,
                        list(classifier_result["feature_cols"]),
                        selected_model,
                        source_response_behavior,
                        bool(
                            result.get("workflow", {}).get(
                                "balance_training_one_to_one", False
                            )
                        ),
                        ctrl_cache_dir,
                    )
                )
                continuous_ctrl_method.update(
                    {
                        "cache_reused": False,
                        "baseline_seconds": float(unlabeled_baseline_seconds),
                        "fps": float(unlabeled_fps),
                    }
                )
                cached_method_path.write_text(
                    json.dumps(continuous_ctrl_method, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
            try:
                original_ctrl_boris = find_original_boris_file(
                    task_dir / "ctrl_input_files"
                )
                ctrl_stimulus_markers = extract_stimulus_markers_from_boris(
                    original_ctrl_boris,
                    continuous_ctrl_predictions,
                    stimulus_behavior=("music" if analysis_mode == "music" else "stroking"),
                )
            except (FileNotFoundError, ValueError):
                ctrl_stimulus_markers = pd.DataFrame()

        update_task(
            task_id,
            message=f"Applying frozen {selected_model} model to independent test set",
            progress=72.0,
        )
        test_output_dir = task_dir / "05_test_predictions" / test_run_id
        test_output_dir.mkdir(parents=True, exist_ok=False)
        ctrl_parameter_table = pd.read_csv(result["workflow"]["parameter_csv"])
        test_result = apply_frozen_ctrl_model(
            test_table,
            list(classifier_result["feature_cols"]),
            classifier_result,
            result["umap"],
            test_output_dir,
            selected_model=selected_model,
            ctrl_parameter_table=ctrl_parameter_table,
            statistics_unit=str(result["workflow"].get("statistics_unit", "video")),
            response_behavior=response_behavior,
            experimental_name=test_group_name,
            music_response_seconds=resolved_test_music_response_seconds,
            test_set_role=test_set_role,
            source_analysis_mode=analysis_mode,
            test_analysis_mode=test_analysis_mode,
            source_response_behavior=source_response_behavior,
            labels_available=labels_available,
            continuous_ctrl_predictions=continuous_ctrl_predictions,
            unlabeled_baseline_seconds=(
                float(unlabeled_baseline_seconds) if not labels_available else None
            ),
            continuous_ctrl_method=continuous_ctrl_method,
            ctrl_stimulus_markers=ctrl_stimulus_markers,
        )
        try:
            if not labels_available:
                raise ValueError("BORIS labels were not supplied; event-locked UMAP was skipped.")
            ctrl_boris_path = find_original_boris_file(task_dir / "ctrl_input_files")
            event_locked_umap = event_locked_full_stroking_umap(
                task_dir / "01_preprocessing" / "per_frame_metrics.csv",
                ctrl_boris_path,
                test_preprocessing_dir / "per_frame_metrics.csv",
                test_boris_path,
                result["umap"],
                test_output_dir,
                experimental_name=test_group_name,
                ctrl_pre_seconds=baseline_seconds if analysis_mode == "music" else 5.0,
                test_pre_seconds=(
                    resolved_test_baseline_seconds
                    if test_analysis_mode == "music"
                    else 5.0
                ),
                ctrl_stimulus_behavior=analysis_mode,
                test_stimulus_behavior=test_analysis_mode,
                ctrl_response_seconds=(
                    music_response_seconds if analysis_mode == "music" else None
                ),
                test_response_seconds=(
                    resolved_test_music_response_seconds
                    if test_analysis_mode == "music"
                    else None
                ),
            )
            test_result.setdefault("reference_umap", {})[
                "event_locked_full_stroking"
            ] = event_locked_umap
        except (ValueError, FileNotFoundError) as exc:
            test_result.setdefault("reference_umap", {})[
                "event_locked_full_stroking"
            ] = {
                "plot": "",
                "reason": str(exc),
                "required_behavior": test_analysis_mode,
            }
        test_result["n_frame_rows"] = int(len(test_frames))
        test_result["parameter_csv"] = str(test_parameter_csv)
        test_result["test_run_id"] = test_run_id
        test_result["test_group_name"] = test_group_name
        test_result["test_set_role"] = test_set_role
        test_result["source_analysis_mode"] = analysis_mode
        test_result["test_analysis_mode"] = test_analysis_mode
        test_result["cross_stimulus"] = bool(analysis_mode != test_analysis_mode)
        test_result["test_baseline_seconds"] = resolved_test_baseline_seconds
        test_result["test_music_response_seconds"] = resolved_test_music_response_seconds
        test_result["labels_available"] = labels_available
        test_result["unlabeled_baseline_seconds"] = (
            float(unlabeled_baseline_seconds) if not labels_available else None
        )
        test_result["unlabeled_fps"] = float(unlabeled_fps) if not labels_available else None
        test_result["completed_at"] = now_text()
        test_result["output_dir"] = str(test_output_dir)
        test_result["result_json"] = str(test_output_dir / "test_result.json")
        test_result["model_selection"] = {
            "selected_model": selected_model,
            "recommended_model": str(
                classifier_result.get("recommended_model") or classifier_result["best_model"]
            ),
            "selection_basis": "Selected and locked after CTRL cross-validation and before test upload",
            "selected_at": now_text(),
            "experimental_response_behavior": response_behavior,
            "source_analysis_mode": analysis_mode,
            "test_analysis_mode": test_analysis_mode,
            "cross_stimulus": bool(analysis_mode != test_analysis_mode),
        }
        (test_output_dir / "test_result.json").write_text(
            json.dumps(test_result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        history = result.setdefault("test_history", [])
        previous_test = result.get("test")
        if previous_test and not history:
            history.append(
                {
                    "test_run_id": previous_test.get("test_run_id", "legacy_test_1"),
                    "test_group_name": previous_test.get("test_group_name", "Experimental 1"),
                    "test_set_role": previous_test.get("test_set_role", "experimental"),
                    "completed_at": previous_test.get("completed_at", "previous run"),
                    "selected_ctrl_model": previous_test.get("selected_ctrl_model"),
                    "experimental_response_behavior": previous_test.get("experimental_response_behavior"),
                    "source_analysis_mode": previous_test.get("source_analysis_mode", analysis_mode),
                    "test_analysis_mode": previous_test.get("test_analysis_mode", analysis_mode),
                    "cross_stimulus": previous_test.get("cross_stimulus", False),
                    "n_windows": previous_test.get("n_windows"),
                    "n_videos": previous_test.get("n_videos"),
                    "n_mice": previous_test.get("n_mice"),
                    "metrics": previous_test.get("metrics", {}),
                    "labels_available": previous_test.get("labels_available", True),
                    "output_dir": previous_test.get("output_dir", str(task_dir / "05_test_predictions")),
                    "result_json": previous_test.get("result_json", ""),
                    "predictions_csv": previous_test.get("predictions_csv", ""),
                    "parameter_csv": previous_test.get("parameter_csv", ""),
                }
            )
        history.append(
            {
                "test_run_id": test_run_id,
                "test_group_name": test_group_name,
                "test_set_role": test_set_role,
                "completed_at": test_result["completed_at"],
                "selected_ctrl_model": selected_model,
                "experimental_response_behavior": response_behavior,
                "source_analysis_mode": analysis_mode,
                "test_analysis_mode": test_analysis_mode,
                "cross_stimulus": bool(analysis_mode != test_analysis_mode),
                "n_windows": test_result.get("n_windows"),
                "n_videos": test_result.get("n_videos"),
                "n_mice": test_result.get("n_mice"),
                "metrics": test_result.get("metrics", {}),
                "labels_available": labels_available,
                "output_dir": str(test_output_dir),
                "result_json": str(test_output_dir / "test_result.json"),
                "predictions_csv": test_result.get("predictions_csv", ""),
                "parameter_csv": test_result.get("parameter_csv", ""),
            }
        )
        result["test"] = test_result
        result["workflow"]["test_set_added"] = True
        result["workflow"]["locked_test_model"] = selected_model
        result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        update_task(task_id, message="Packaging locked-model test outputs", progress=94.0)
        zip_directory(task_dir)
        update_task(
            task_id,
            status="complete",
            message=(
                f"{'Independent CTRL holdout' if test_set_role == 'ctrl_holdout' else 'Experimental group'} "
                f"{test_group_name} complete with locked model: {selected_model}"
            ),
            progress=100.0,
            result=result,
        )
    except Exception as exc:
        update_task(
            task_id,
            status="failed",
            message="Independent test application failed",
            progress=100.0,
            error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
        )


def pipeline_worker(
    task_id: str,
    task_dir: Path,
    boris_path: Path,
    dlc_paths: list[Path],
    test_boris_path: Path | None,
    test_dlc_paths: list[Path],
    test_group_name: str,
    test_set_role: str,
    analysis_mode: str,
    baseline_seconds: float,
    music_response_seconds: float | None,
    feature_mode: str,
    statistics_unit: str,
    bin_seconds: float,
    pcutoff: float,
    balance_training_one_to_one: bool,
    model_names: list[str],
    n_permutations: int,
    umap_n_neighbors: int,
    umap_min_dist: float,
    umap_view_mode: str,
) -> None:
    try:
        update_task(task_id, status="running", message="Validating and matching uploaded files", progress=3.0)
        input_dir = task_dir / "ctrl_input_files"
        input_dir.mkdir(exist_ok=True)
        shutil.copy2(boris_path, input_dir / boris_path.name)
        for path in dlc_paths:
            shutil.copy2(path, input_dir / path.name)

        preprocessing_dir = task_dir / "01_preprocessing"
        preprocessing_dir.mkdir(exist_ok=True)
        update_task(task_id, message="Extracting DLC facial parameters", progress=10.0)
        frame_metrics, parameter_table, feature_cols, parameter_csv = prepare_dataset(
            input_dir,
            preprocessing_dir,
            boris_path.name,
            feature_mode,
            float(bin_seconds),
            response_behavior="music" if analysis_mode == "music" else "pleasure",
            analysis_mode=analysis_mode,
            baseline_seconds=baseline_seconds,
            music_response_seconds=music_response_seconds,
            pcutoff=pcutoff,
        )

        classifier_root = task_dir / "02_classifier"
        classifier_root.mkdir(exist_ok=True)

        def classifier_progress(progress: float, message: str) -> None:
            update_task(
                task_id,
                status="running",
                progress=35.0 + 43.0 * max(0.0, min(100.0, float(progress))) / 100.0,
                message=message,
            )

        positive_class = "music" if analysis_mode == "music" else "pleasure"
        classifier_table, training_sampling = build_classifier_training_table(
            parameter_table,
            response_behavior=positive_class,
            balance_one_to_one=bool(balance_training_one_to_one),
        )
        training_sampling_path = (
            classifier_root / "classifier_training_sampling_by_video.csv"
        )
        training_sampling.to_csv(
            training_sampling_path, index=False, encoding="utf-8-sig"
        )
        training_manifest_columns = [
            column
            for column in [
                "_source_row_index",
                "video_id",
                "mouse_id",
                "trial_id",
                "behavior",
                "bin_start_s",
                "bin_stop_s",
            ]
            if column in classifier_table.columns
        ]
        training_manifest = classifier_table[training_manifest_columns].copy()
        training_manifest.insert(
            0, "classifier_row_index", np.arange(len(training_manifest))
        )
        training_manifest.to_csv(
            classifier_root / "classifier_training_window_manifest.csv",
            index=False,
            encoding="utf-8-sig",
        )
        classifier_table = classifier_table.drop(
            columns=["_source_row_index"], errors="ignore"
        )
        classifier_table["classifier_state"] = (
            classifier_table["behavior"].astype(str).str.strip().str.lower()
        )
        classifier_result = classifier_core.analyze_dataframe(
            df=classifier_table,
            label_col="classifier_state",
            positive_class=positive_class,
            group_col="mouse_id" if "mouse_id" in parameter_table.columns else "",
            feature_cols=feature_cols,
            model_names=model_names,
            n_permutations=int(n_permutations),
            output_root=classifier_root,
            progress_callback=classifier_progress,
        )

        update_task(task_id, message="Building CTRL reference UMAP", progress=79.0)
        umap_dir = task_dir / "03_umap"
        umap_dir.mkdir(exist_ok=True)
        # Keep UMAP and the classifier on the same, user-visible feature
        # transformation.  The GUI defaults to baseline correction because
        # within-video z-scoring was unstable for the short CTRL baselines.
        umap_feature_cols = select_pipeline_features(
            parameter_table,
            feature_mode,
            feature_cols,
        )
        pd.DataFrame({"feature": umap_feature_cols}).to_csv(
            umap_dir / "umap_feature_set.csv",
            index=False,
            encoding="utf-8-sig",
        )
        umap_result = run_parameter_umap(
            parameter_table,
            umap_feature_cols,
            umap_dir,
            label_col="behavior" if "behavior" in parameter_table.columns else "label",
            n_neighbors=int(umap_n_neighbors),
            min_dist=float(umap_min_dist),
            view_mode=umap_view_mode,
            analysis_mode=analysis_mode,
            baseline_seconds=float(baseline_seconds),
            music_response_seconds=music_response_seconds,
        )
        umap_result["input_feature_mode"] = feature_mode

        test_result = None
        if test_boris_path is not None and test_dlc_paths:
            update_task(task_id, message="Preprocessing independent test set", progress=86.0)
            test_input_dir = task_dir / "test_input_files"
            test_input_dir.mkdir(exist_ok=True)
            shutil.copy2(test_boris_path, test_input_dir / test_boris_path.name)
            for path in test_dlc_paths:
                shutil.copy2(path, test_input_dir / path.name)
            test_preprocessing_dir = task_dir / "04_test_preprocessing"
            test_frames, test_table, _, test_parameter_csv = prepare_dataset(
                test_input_dir,
                test_preprocessing_dir,
                test_boris_path.name,
                feature_mode,
                float(bin_seconds),
                response_behavior="music" if analysis_mode == "music" else "pleasure",
                analysis_mode=analysis_mode,
                baseline_seconds=baseline_seconds,
                music_response_seconds=music_response_seconds,
                pcutoff=pcutoff,
            )
            update_task(task_id, message="Applying frozen CTRL model to test set", progress=91.0)
            test_output_dir = task_dir / "05_test_predictions"
            test_output_dir.mkdir(exist_ok=True)
            test_result = apply_frozen_ctrl_model(
                test_table,
                feature_cols,
                classifier_result,
                umap_result,
                test_output_dir,
                ctrl_parameter_table=parameter_table,
                statistics_unit=statistics_unit,
                experimental_name=test_group_name,
                response_behavior="music" if analysis_mode == "music" else "pleasure",
                music_response_seconds=music_response_seconds,
                test_set_role=test_set_role,
                source_analysis_mode=analysis_mode,
                test_analysis_mode=analysis_mode,
                source_response_behavior=(
                    "music" if analysis_mode == "music" else "pleasure"
                ),
            )
            try:
                event_locked_umap = event_locked_full_stroking_umap(
                    preprocessing_dir / "per_frame_metrics.csv",
                    input_dir / boris_path.name,
                    test_preprocessing_dir / "per_frame_metrics.csv",
                    test_input_dir / test_boris_path.name,
                    umap_result,
                    test_output_dir,
                    experimental_name=test_group_name,
                    pre_seconds=baseline_seconds if analysis_mode == "music" else 5.0,
                    stimulus_behavior="music" if analysis_mode == "music" else "stroking",
                    response_seconds=music_response_seconds if analysis_mode == "music" else None,
                )
                test_result.setdefault("reference_umap", {})[
                    "event_locked_full_stroking"
                ] = event_locked_umap
            except (ValueError, FileNotFoundError) as exc:
                test_result.setdefault("reference_umap", {})[
                    "event_locked_full_stroking"
                ] = {
                    "plot": "",
                    "reason": str(exc),
                    "required_behavior": "music" if analysis_mode == "music" else "stroking",
                }
            test_result["n_frame_rows"] = int(len(test_frames))
            test_result["parameter_csv"] = str(test_parameter_csv)
            test_result["test_set_role"] = test_set_role
            test_result["test_run_id"] = f"initial_{task_id}"
            test_result["test_group_name"] = test_group_name
            test_result["completed_at"] = now_text()
            test_result["output_dir"] = str(test_output_dir)
            test_result["result_json"] = str(
                test_output_dir / "test_result.json"
            )
            test_result["model_selection"] = {
                "selected_model": test_result["selected_ctrl_model"],
                "selection_basis": (
                    "Recommended model selected only from training CTRL cross-validation "
                    "before the independent test set was scored"
                ),
                "test_data_used_for_selection": False,
            }
            (test_output_dir / "test_result.json").write_text(
                json.dumps(test_result, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        result = {
            "output_dir": str(task_dir),
            "download_url": f"/api/tasks/{task_id}/download",
            "workflow": {
                "n_dlc_files": len(dlc_paths),
                "n_frame_rows": int(len(frame_metrics)),
                "n_parameter_rows": int(len(parameter_table)),
                "n_features": len(feature_cols),
                "n_classifier_rows": int(len(classifier_table)),
                "feature_mode": feature_mode,
                "analysis_mode": analysis_mode,
                "baseline_seconds": float(baseline_seconds),
                "music_response_seconds": (
                    float(music_response_seconds)
                    if music_response_seconds is not None
                    else None
                ),
                "ctrl_response_behavior": "music" if analysis_mode == "music" else "pleasure",
                "statistics_unit": statistics_unit,
                "bin_seconds": float(bin_seconds),
                "pcutoff": float(pcutoff),
                "pcutoff_qc_csv": str(
                    preprocessing_dir / "pcutoff_qc_by_video_bodypart.csv"
                ),
                "balance_training_one_to_one": bool(
                    balance_training_one_to_one
                ),
                "classifier_training_sampling_csv": str(
                    training_sampling_path
                ),
                "models": list(model_names),
                "n_permutations": int(n_permutations),
                "umap_n_neighbors": int(umap_n_neighbors),
                "umap_min_dist": float(umap_min_dist),
                "umap_view_mode": umap_view_mode,
                "parameter_csv": str(parameter_csv),
                "test_set_added": test_result is not None,
                "test_set_role": test_set_role if test_result is not None else "none",
                "locked_test_model": (
                    test_result.get("selected_ctrl_model")
                    if test_result is not None
                    else ""
                ),
            },
            "classifier": classifier_result,
            "umap": umap_result,
            "test": test_result,
        }
        (task_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        update_task(task_id, message="Packaging all workflow outputs", progress=96.0)
        zip_directory(task_dir)
        update_task(task_id, status="complete", message="Full workflow complete", progress=100.0, result=result)
    except Exception as exc:
        update_task(
            task_id,
            status="failed",
            message="Full workflow failed",
            progress=100.0,
            error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
        )


def fig_to_base64_and_file(fig: plt.Figure, path: Path) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight")
    path.write_bytes(buf.getvalue())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def positive_probability(model: Any, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(x)[:, 1], dtype=float)
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(x), dtype=float)
        return 1.0 / (1.0 + np.exp(-scores))
    return np.asarray(model.predict(x), dtype=float)


def read_feature_list(feature_list_csv: Path) -> list[str]:
    feature_df = pd.read_csv(feature_list_csv)
    if "feature" in feature_df.columns:
        return [str(x) for x in feature_df["feature"].dropna().tolist()]
    if feature_df.shape[1] == 0:
        raise ValueError("Feature-list CSV is empty.")
    return [str(x) for x in feature_df.iloc[:, 0].dropna().tolist()]


def clean_model_name(value: str) -> str:
    return "".join(ch.lower() for ch in str(value) if ch.isalnum())


def infer_model_name_from_path(model_path: Path) -> str:
    stem = model_path.stem
    for prefix in ["final_model_", "final_", "model_"]:
        if stem.startswith(prefix):
            stem = stem[len(prefix) :]
    return stem.replace("_", " ").strip()


def probability_column(pred_df: pd.DataFrame) -> str:
    candidates = [
        "pred_probability_positive",
        "pred_probability",
        "probability_positive",
        "probability",
        "positive_probability",
        "pleasure_like_probability",
        "music_like_probability",
        "pred_probability_PVN_CKO",
    ]
    for col in candidates:
        if col in pred_df.columns:
            return col
    raise ValueError(
        "Reference cross-validated prediction CSV must contain a probability column, "
        "for example pred_probability_positive."
    )


def load_reference_cv_predictions(
    reference_parameter_csv: Path | None,
    reference_prediction_csv: Path,
    requested_model_name: str,
    trained_model_path: Path,
    video_col: str,
    mouse_col: str,
    group_col: str,
    stage_col: str,
    time_col: str,
    end_time_col: str,
    reference_group: str,
    probability_threshold: float,
) -> tuple[pd.DataFrame, list[str]]:
    """Load CTRL out-of-fold predictions for anti-leakage reference analysis.

    If the prediction CSV only contains row_index and probability columns, it is
    merged back onto the reference parameter CSV. This preserves video/mouse/stage
    metadata while keeping the probability from leave-one-group-out CV.
    """
    warnings_list: list[str] = []
    cv_pred = pd.read_csv(reference_prediction_csv, low_memory=False)
    if "model" in cv_pred.columns and cv_pred["model"].nunique(dropna=True) > 1:
        target = requested_model_name.strip() or infer_model_name_from_path(trained_model_path)
        target_key = clean_model_name(target)
        model_keys = cv_pred["model"].astype(str).map(clean_model_name)
        keep = model_keys == target_key
        if not keep.any():
            available = ", ".join(sorted(cv_pred["model"].dropna().astype(str).unique()))
            raise ValueError(
                "Reference prediction CSV contains multiple models. "
                f"Could not find requested model {target!r}. Available models: {available}"
            )
        cv_pred = cv_pred.loc[keep].copy()
    prob_col = probability_column(cv_pred)

    if reference_parameter_csv is not None:
        ref_params = pd.read_csv(reference_parameter_csv, low_memory=False).reset_index().rename(columns={"index": "row_index"})
        if "row_index" in cv_pred.columns:
            ref_df = ref_params.merge(
                cv_pred[["row_index", prob_col] + (["model"] if "model" in cv_pred.columns else [])],
                on="row_index",
                how="inner",
            )
            if len(ref_df) != len(cv_pred):
                warnings_list.append(
                    "Some CTRL out-of-fold prediction rows could not be matched to the reference parameter CSV by row_index."
                )
        else:
            if len(ref_params) != len(cv_pred):
                raise ValueError(
                    "Reference prediction CSV has no row_index column and its row count does not match the "
                    "reference parameter CSV, so metadata cannot be aligned safely."
                )
            ref_df = ref_params.copy()
            ref_df[prob_col] = cv_pred[prob_col].to_numpy()
            if "model" in cv_pred.columns:
                ref_df["model"] = cv_pred["model"].to_numpy()
    else:
        required = [video_col, mouse_col, stage_col, time_col]
        missing_meta = [c for c in required if c not in cv_pred.columns]
        if missing_meta:
            raise ValueError(
                "Reference parameter CSV is required because the cross-validated prediction CSV lacks metadata columns: "
                + ", ".join(missing_meta)
            )
        ref_df = cv_pred.copy()

    if group_col and group_col not in ref_df.columns:
        ref_df[group_col] = reference_group
    elif not group_col:
        group_col = "group"
        ref_df[group_col] = reference_group
    ref_df[group_col] = ref_df[group_col].fillna(reference_group).astype(str)
    ref_df["input_dataset"] = "reference_cv"
    ref_df["prediction_source"] = "CTRL_cross_validated_out_of_fold"
    ref_df["pred_probability_positive"] = pd.to_numeric(ref_df[prob_col], errors="coerce")
    ref_df["pred_binary"] = (ref_df["pred_probability_positive"] >= probability_threshold).astype(int)
    ref_df["pred_label"] = np.where(ref_df["pred_binary"] == 1, "positive_like", "baseline_like")
    if end_time_col and end_time_col not in ref_df.columns:
        ref_df[end_time_col] = np.nan
    return ref_df, warnings_list


def welch_p_value(a: pd.Series, b: pd.Series) -> float | None:
    av = pd.to_numeric(a, errors="coerce").dropna().to_numpy(dtype=float)
    bv = pd.to_numeric(b, errors="coerce").dropna().to_numpy(dtype=float)
    if len(av) < 2 or len(bv) < 2:
        return None
    try:
        from scipy import stats

        return float(stats.ttest_ind(av, bv, equal_var=False, nan_policy="omit").pvalue)
    except Exception:
        return None


def permutation_group_p(
    values: pd.Series,
    groups: pd.Series,
    reference_group: str,
    experimental_group: str,
    n_permutations: int,
) -> tuple[float | None, np.ndarray]:
    work = pd.DataFrame({"value": pd.to_numeric(values, errors="coerce"), "group": groups.astype(str)}).dropna()
    work = work.loc[work["group"].isin([reference_group, experimental_group])].copy()
    ref = work.loc[work["group"] == reference_group, "value"].to_numpy(dtype=float)
    exp = work.loc[work["group"] == experimental_group, "value"].to_numpy(dtype=float)
    if len(ref) == 0 or len(exp) == 0 or n_permutations <= 0:
        return None, np.array([], dtype=float)
    observed = float(np.nanmean(ref) - np.nanmean(exp))
    labels = work["group"].to_numpy(copy=True)
    vals = work["value"].to_numpy(dtype=float)
    n_ref = int(np.sum(labels == reference_group))
    rng = np.random.default_rng(42)
    null = []
    for _ in range(int(n_permutations)):
        perm = rng.permutation(len(vals))
        ref_idx = perm[:n_ref]
        exp_idx = perm[n_ref:]
        null.append(float(np.nanmean(vals[ref_idx]) - np.nanmean(vals[exp_idx])))
    null_arr = np.asarray(null, dtype=float)
    p = float((np.sum(np.abs(null_arr) >= abs(observed)) + 1) / (len(null_arr) + 1))
    return p, null_arr


def sem(values: pd.Series) -> float | None:
    arr = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if len(arr) == 0:
        return None
    if len(arr) == 1:
        return 0.0
    return float(np.nanstd(arr, ddof=1) / np.sqrt(len(arr)))


def summarize_predictions(
    pred_df: pd.DataFrame,
    video_col: str,
    mouse_col: str,
    group_col: str,
    stage_col: str,
    time_col: str,
    end_time_col: str,
    baseline_value: str,
    response_value: str,
    probability_threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for video_id, sub in pred_df.groupby(video_col, sort=True):
        sub = sub.copy()
        baseline = sub.loc[sub[stage_col].astype(str) == baseline_value]
        response = sub.loc[sub[stage_col].astype(str) == response_value]
        baseline_mean = float(baseline["pred_probability_positive"].mean()) if not baseline.empty else np.nan
        response_mean = float(response["pred_probability_positive"].mean()) if not response.empty else np.nan
        delta = response_mean - baseline_mean if np.isfinite(baseline_mean) and np.isfinite(response_mean) else np.nan
        auc = np.nan
        auc_norm = np.nan
        peak = np.nan
        latency = np.nan
        fraction_like = np.nan
        if not response.empty and np.isfinite(baseline_mean):
            response = response.sort_values(time_col)
            if end_time_col and end_time_col in response.columns:
                duration = pd.to_numeric(response[end_time_col], errors="coerce") - pd.to_numeric(
                    response[time_col], errors="coerce"
                )
                duration = duration.fillna(duration.median()).clip(lower=0)
            else:
                times = pd.to_numeric(response[time_col], errors="coerce")
                inferred = float(np.nanmedian(np.diff(np.sort(times.dropna().unique())))) if times.nunique() > 1 else 1.0
                duration = pd.Series(inferred, index=response.index)
            corrected = response["pred_probability_positive"] - baseline_mean
            auc = float(np.nansum(corrected.to_numpy(dtype=float) * duration.to_numpy(dtype=float)))
            total_duration = float(np.nansum(duration.to_numpy(dtype=float)))
            auc_norm = auc / total_duration if total_duration > 0 else np.nan
            peak_idx = corrected.idxmax()
            peak = float(corrected.loc[peak_idx])
            response_onset = float(pd.to_numeric(response[time_col], errors="coerce").min())
            latency = float(pd.to_numeric(response.loc[peak_idx, time_col], errors="coerce") - response_onset)
            fraction_like = float((response["pred_probability_positive"] >= probability_threshold).mean())
        rows.append(
            {
                "video_id": video_id,
                "mouse_id": str(sub[mouse_col].iloc[0]) if mouse_col in sub.columns else "",
                "group": str(sub[group_col].iloc[0]) if group_col in sub.columns else "",
                "n_windows": int(len(sub)),
                "n_baseline_windows": int(len(baseline)),
                "n_response_windows": int(len(response)),
                "baseline_mean_probability": baseline_mean,
                "response_mean_probability": response_mean,
                "delta_probability": delta,
                "AUC_corrected": auc,
                "AUC_corrected_normalized": auc_norm,
                "peak_delta_probability": peak,
                "latency_to_peak_s": latency,
                "fraction_positive_like_windows": fraction_like,
            }
        )
    video_summary = pd.DataFrame(rows)
    mouse_rows = []
    if "mouse_id" in video_summary.columns:
        metrics = [
            "baseline_mean_probability",
            "response_mean_probability",
            "delta_probability",
            "AUC_corrected",
            "AUC_corrected_normalized",
            "peak_delta_probability",
            "latency_to_peak_s",
            "fraction_positive_like_windows",
        ]
        for mouse_id, sub in video_summary.groupby("mouse_id", sort=True):
            row = {
                "mouse_id": mouse_id,
                "group": str(sub["group"].iloc[0]) if "group" in sub.columns else "",
                "n_videos": int(len(sub)),
            }
            for metric in metrics:
                row[f"mean_{metric}"] = float(pd.to_numeric(sub[metric], errors="coerce").mean())
                row[f"sem_{metric}"] = sem(sub[metric])
            mouse_rows.append(row)
    return video_summary, pd.DataFrame(mouse_rows)


def plot_probability_timecourse(pred_df: pd.DataFrame, group_col: str, stage_col: str, time_col: str, path: Path) -> str:
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for group, sub in pred_df.groupby(group_col, sort=True):
        sub = sub.copy()
        sub[time_col] = pd.to_numeric(sub[time_col], errors="coerce")
        agg = (
            sub.dropna(subset=[time_col])
            .groupby(time_col)["pred_probability_positive"]
            .agg(["mean", "count", "std"])
            .reset_index()
            .sort_values(time_col)
        )
        if agg.empty:
            continue
        y = agg["mean"].to_numpy(dtype=float)
        err = (agg["std"] / np.sqrt(agg["count"].clip(lower=1))).fillna(0).to_numpy(dtype=float)
        x = agg[time_col].to_numpy(dtype=float)
        ax.plot(x, y, linewidth=1.8, label=str(group))
        ax.fill_between(x, y - err, y + err, alpha=0.18)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("P(control-defined positive-like)")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig_to_base64_and_file(fig, path)


def plot_group_scatter(
    summary: pd.DataFrame,
    metric: str,
    reference_group: str,
    experimental_group: str,
    p_value: float | None,
    path: Path,
) -> str:
    fig, ax = plt.subplots(figsize=(4.0, 3.8))
    groups = [reference_group, experimental_group]
    colors = ["#2878B5", "#D94E4E"]
    rng = np.random.default_rng(2)
    for i, group in enumerate(groups):
        vals = pd.to_numeric(summary.loc[summary["group"].astype(str) == group, metric], errors="coerce").dropna()
        x = np.full(len(vals), i, dtype=float) + rng.normal(0, 0.035, len(vals))
        ax.scatter(x, vals, s=34, color=colors[i], edgecolor="black", linewidth=0.4, alpha=0.9)
        if len(vals):
            mean = float(vals.mean())
            error = sem(vals) or 0.0
            ax.errorbar(i, mean, yerr=error, fmt="_", color="black", markersize=18, capsize=4, linewidth=1.5)
    y_max = pd.to_numeric(summary[metric], errors="coerce").max()
    y_min = pd.to_numeric(summary[metric], errors="coerce").min()
    if np.isfinite(y_max) and np.isfinite(y_min):
        pad = max((y_max - y_min) * 0.12, 0.02)
        ax.set_ylim(y_min - pad, y_max + pad * 2.2)
        y = y_max + pad
        ax.plot([0, 0, 1, 1], [y, y + pad * 0.25, y + pad * 0.25, y], color="black", linewidth=1)
        p_text = "P = NA" if p_value is None else ("P < 0.001" if p_value < 0.001 else f"P = {p_value:.3f}")
        ax.text(0.5, y + pad * 0.32, p_text, ha="center", va="bottom", fontsize=9)
    ax.set_xticks([0, 1], groups, rotation=15, ha="right")
    ax.set_ylabel(metric)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig_to_base64_and_file(fig, path)


def plot_group_permutation(null: np.ndarray, observed: float | None, metric: str, path: Path) -> str:
    arr = np.asarray(null, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0 or observed is None or not np.isfinite(observed):
        return ""
    fig, ax = plt.subplots(figsize=(5.2, 3.5))
    ax.hist(arr, bins=min(35, max(8, int(np.sqrt(len(arr))))), color="#bdbdbd", edgecolor="white")
    ax.axvline(float(observed), color="#e84a5f", linewidth=2.4, label="observed")
    ax.set_title(metric, fontsize=10)
    ax.set_xlabel("Permuted reference - experimental")
    ax.set_ylabel("Count")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig_to_base64_and_file(fig, path)


def apply_model_worker(
    task_id: str,
    task_dir: Path,
    parameter_csv: Path,
    reference_parameter_csv: Path | None,
    reference_prediction_csv: Path | None,
    model_path: Path,
    feature_list_csv: Path,
    reference_prediction_model: str,
    video_col: str,
    mouse_col: str,
    group_col: str,
    default_group: str,
    stage_col: str,
    baseline_value: str,
    response_value: str,
    time_col: str,
    end_time_col: str,
    reference_group: str,
    experimental_group: str,
    probability_threshold: float,
    n_group_permutations: int,
) -> None:
    try:
        output_dir = task_dir / "apply_model_outputs"
        output_dir.mkdir(exist_ok=True)
        update_task(task_id, status="running", message="Reading model and parameter table", progress=5.0)
        model = joblib.load(model_path)
        feature_cols = read_feature_list(feature_list_csv)
        df = pd.read_csv(parameter_csv, low_memory=False)
        df["input_dataset"] = "prediction"
        warnings_list: list[str] = []
        if group_col and group_col not in df.columns:
            df[group_col] = default_group or experimental_group
        elif not group_col:
            df["group"] = default_group or experimental_group
        missing = [c for c in feature_cols if c not in df.columns]
        if missing:
            raise ValueError("Prediction CSV is missing model features: " + ", ".join(missing[:30]))
        if stage_col not in df.columns:
            raise ValueError(f"Stage/behavior column not found: {stage_col}")
        if time_col not in df.columns:
            raise ValueError(f"Time column not found: {time_col}")
        if video_col not in df.columns:
            df[video_col] = "video_1"
        if mouse_col not in df.columns:
            df[mouse_col] = df[video_col].astype(str)
        if group_col and group_col not in df.columns:
            df[group_col] = default_group
        elif not group_col:
            group_col = "group"
            df[group_col] = default_group
        if group_col in df.columns:
            df[group_col] = df[group_col].fillna(default_group or experimental_group).astype(str)

        update_task(task_id, message="Predicting fixed-model probabilities", progress=25.0)
        x = df[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        prob = positive_probability(model, x)
        pred_df = df.copy()
        pred_df["pred_probability_positive"] = prob
        pred_df["pred_binary"] = (pred_df["pred_probability_positive"] >= probability_threshold).astype(int)
        pred_df["pred_label"] = np.where(pred_df["pred_binary"] == 1, "positive_like", "baseline_like")
        pred_df["prediction_source"] = "fixed_final_model"
        reference_mode = "none"
        if reference_prediction_csv is not None:
            update_task(task_id, message="Loading CTRL cross-validated reference predictions", progress=35.0)
            ref_pred_df, cv_warnings = load_reference_cv_predictions(
                reference_parameter_csv=reference_parameter_csv,
                reference_prediction_csv=reference_prediction_csv,
                requested_model_name=reference_prediction_model,
                trained_model_path=model_path,
                video_col=video_col,
                mouse_col=mouse_col,
                group_col=group_col,
                stage_col=stage_col,
                time_col=time_col,
                end_time_col=end_time_col,
                reference_group=reference_group,
                probability_threshold=probability_threshold,
            )
            warnings_list.extend(cv_warnings)
            reference_mode = "cross_validated_out_of_fold"
            pred_df = pd.concat([ref_pred_df, pred_df], ignore_index=True, sort=False)
        elif reference_parameter_csv is not None:
            update_task(task_id, message="Predicting reference CTRL with the fixed final model", progress=35.0)
            ref_df = pd.read_csv(reference_parameter_csv, low_memory=False)
            ref_df["input_dataset"] = "reference"
            if group_col and group_col not in ref_df.columns:
                ref_df[group_col] = reference_group
            elif not group_col:
                ref_df["group"] = reference_group
            missing_ref = [c for c in feature_cols if c not in ref_df.columns]
            if missing_ref:
                raise ValueError("Reference CSV is missing model features: " + ", ".join(missing_ref[:30]))
            if stage_col not in ref_df.columns:
                raise ValueError(f"Stage/behavior column not found in reference CSV: {stage_col}")
            if time_col not in ref_df.columns:
                raise ValueError(f"Time column not found in reference CSV: {time_col}")
            if video_col not in ref_df.columns:
                ref_df[video_col] = "reference_video_1"
            if mouse_col not in ref_df.columns:
                ref_df[mouse_col] = ref_df[video_col].astype(str)
            ref_x = ref_df[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            ref_prob = positive_probability(model, ref_x)
            ref_df["pred_probability_positive"] = ref_prob
            ref_df["pred_binary"] = (ref_df["pred_probability_positive"] >= probability_threshold).astype(int)
            ref_df["pred_label"] = np.where(ref_df["pred_binary"] == 1, "positive_like", "baseline_like")
            ref_df["prediction_source"] = "fixed_final_model_on_reference"
            reference_mode = "final_model_on_reference"
            warnings_list.append(
                "Reference CTRL was predicted with the final model. For strict anti-leakage comparison, upload CTRL cross-validated predictions."
            )
            pred_df = pd.concat([ref_df, pred_df], ignore_index=True, sort=False)
        if video_col in pred_df.columns:
            pred_df["original_video_id"] = pred_df[video_col].astype(str)
            pred_df[video_col] = pred_df["input_dataset"].astype(str) + "::" + pred_df[video_col].astype(str)
        if mouse_col in pred_df.columns:
            pred_df["original_mouse_id"] = pred_df[mouse_col].astype(str)
            pred_df[mouse_col] = pred_df["input_dataset"].astype(str) + "::" + pred_df[mouse_col].astype(str)
        pred_path = output_dir / "fixed_model_predictions_by_window.csv"
        pred_df.to_csv(pred_path, index=False, encoding="utf-8-sig")

        update_task(task_id, message="Summarizing video and mouse responses", progress=45.0)
        video_summary, mouse_summary = summarize_predictions(
            pred_df,
            video_col=video_col,
            mouse_col=mouse_col,
            group_col=group_col,
            stage_col=stage_col,
            time_col=time_col,
            end_time_col=end_time_col,
            baseline_value=baseline_value,
            response_value=response_value,
            probability_threshold=probability_threshold,
        )
        video_summary.to_csv(output_dir / "video_level_response_summary.csv", index=False, encoding="utf-8-sig")
        mouse_summary.to_csv(output_dir / "mouse_level_response_summary.csv", index=False, encoding="utf-8-sig")

        update_task(task_id, message="Computing group statistics and plots", progress=70.0)
        metrics = ["delta_probability", "AUC_corrected", "AUC_corrected_normalized", "fraction_positive_like_windows"]
        stat_rows = []
        plots: dict[str, str] = {
            "timecourse_plot": plot_probability_timecourse(
                pred_df,
                group_col=group_col,
                stage_col=stage_col,
                time_col=time_col,
                path=output_dir / "probability_timecourse_by_group.png",
            )
        }
        for metric in metrics:
            ref_vals = video_summary.loc[video_summary["group"].astype(str) == reference_group, metric]
            exp_vals = video_summary.loc[video_summary["group"].astype(str) == experimental_group, metric]
            observed = None
            if pd.to_numeric(ref_vals, errors="coerce").notna().any() and pd.to_numeric(exp_vals, errors="coerce").notna().any():
                observed = float(pd.to_numeric(ref_vals, errors="coerce").mean() - pd.to_numeric(exp_vals, errors="coerce").mean())
            welch_p = welch_p_value(ref_vals, exp_vals)
            perm_p, null = permutation_group_p(
                video_summary[metric],
                video_summary["group"],
                reference_group,
                experimental_group,
                n_group_permutations,
            )
            if len(null):
                pd.DataFrame({"permuted_reference_minus_experimental": null}).to_csv(
                    output_dir / f"group_permutation_null_{metric}.csv",
                    index=False,
                    encoding="utf-8-sig",
                )
            stat_rows.append(
                {
                    "metric": metric,
                    "reference_group": reference_group,
                    "experimental_group": experimental_group,
                    "reference_mean": float(pd.to_numeric(ref_vals, errors="coerce").mean()) if len(ref_vals) else np.nan,
                    "reference_sem": sem(ref_vals),
                    "experimental_mean": float(pd.to_numeric(exp_vals, errors="coerce").mean()) if len(exp_vals) else np.nan,
                    "experimental_sem": sem(exp_vals),
                    "difference_reference_minus_experimental": observed,
                    "welch_p_value": welch_p,
                    "permutation_p_value": perm_p,
                    "n_reference_videos": int(pd.to_numeric(ref_vals, errors="coerce").notna().sum()),
                    "n_experimental_videos": int(pd.to_numeric(exp_vals, errors="coerce").notna().sum()),
                }
            )
            plots[f"{metric}_scatter_plot"] = plot_group_scatter(
                video_summary,
                metric,
                reference_group,
                experimental_group,
                welch_p,
                output_dir / f"{metric}_by_video.png",
            )
            perm_plot = plot_group_permutation(
                null,
                observed,
                metric,
                output_dir / f"group_permutation_{metric}.png",
            )
            if perm_plot:
                plots[f"{metric}_permutation_plot"] = perm_plot
        stats_df = pd.DataFrame(stat_rows)
        stats_df.to_csv(output_dir / "group_comparison_statistics.csv", index=False, encoding="utf-8-sig")
        group_counts = pred_df.groupby(group_col).size().reset_index(name="n_windows")
        group_counts.to_csv(output_dir / "group_window_counts.csv", index=False, encoding="utf-8-sig")
        found_groups = [str(x) for x in group_counts[group_col].tolist()]
        if reference_group not in found_groups:
            warnings_list.append(f"Reference group {reference_group!r} was not found in the prediction table.")
        if experimental_group not in found_groups:
            warnings_list.append(f"Experimental group {experimental_group!r} was not found in the prediction table.")

        notes = f"""Fixed control-model prediction analysis

This analysis does not retrain the classifier. It applies the uploaded trained model to a new parameter table.
The output probability is P(control-defined positive-like facial pattern), not a direct probability of pleasure.

Reference CTRL mode: {reference_mode}
For the strict anti-leakage analysis used in the earlier scripts, use CTRL cross-validated/out-of-fold predictions
as the reference group and fixed-model predictions for the experimental group.

Feature order was read from: {feature_list_csv.name}
Number of features used: {len(feature_cols)}
Window-level predictions: fixed_model_predictions_by_window.csv
Video-level summaries: video_level_response_summary.csv
Mouse-level summaries: mouse_level_response_summary.csv
Group comparison statistics: group_comparison_statistics.csv
"""
        (output_dir / "README_fixed_model_application.txt").write_text(notes, encoding="utf-8")
        result = {
            "output_dir": str(output_dir),
            "download_url": f"/api/tasks/{task_id}/download",
            "n_windows": int(len(pred_df)),
            "n_videos": int(video_summary["video_id"].nunique()) if "video_id" in video_summary else int(len(video_summary)),
            "n_mice": int(video_summary["mouse_id"].nunique()) if "mouse_id" in video_summary else 0,
            "feature_cols": feature_cols,
            "reference_mode": reference_mode,
            "prediction_csv": str(pred_path),
            "video_summary_csv": str(output_dir / "video_level_response_summary.csv"),
            "mouse_summary_csv": str(output_dir / "mouse_level_response_summary.csv"),
            "statistics_csv": str(output_dir / "group_comparison_statistics.csv"),
            "statistics": json.loads(stats_df.to_json(orient="records")),
            "group_counts": json.loads(group_counts.to_json(orient="records")),
            "warnings": warnings_list,
            "plots": plots,
            "conclusion": (
                "The uploaded fixed classifier was applied without retraining. "
                "Compare delta_probability, AUC_corrected, and fraction_positive_like_windows between groups "
                "to assess whether the experimental group expresses the control-defined response pattern."
            ),
        }
        (task_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        update_task(task_id, message="Packaging fixed-model prediction outputs", progress=95.0)
        zip_directory(task_dir)
        update_task(task_id, status="complete", message="Fixed model application complete", progress=100.0, result=result)
    except Exception as exc:
        update_task(
            task_id,
            status="failed",
            message="Fixed model application failed",
            progress=100.0,
            error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
        )


def parse_json_list(value: str, field_name: str) -> list[str]:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"{field_name} must be JSON.") from exc
    if not isinstance(parsed, list):
        raise HTTPException(status_code=400, detail=f"{field_name} must be a list.")
    return [str(x) for x in parsed]


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/health")
def health() -> JSONResponse:
    return JSONResponse(
        {
            "status": "ok",
            "app": "DLC FacialLab",
            "workers": MAX_WORKERS,
            "output_root": str(OUTPUT_ROOT),
            "instance_id": INSTANCE_ID,
        }
    )


@app.post("/api/inspect-parameter-csv")
async def inspect_parameter_csv(
    parameter_csv: UploadFile = File(...),
    label_col: str = Form(""),
) -> JSONResponse:
    tmp_dir = make_output_dir("tmp_inspect")
    path = await save_upload(parameter_csv, tmp_dir)
    try:
        df = pd.read_csv(path, low_memory=False)
    finally:
        try:
            path.unlink()
        except OSError:
            pass
    columns = list(df.columns)
    classes = []
    if label_col and label_col in df.columns:
        classes = [str(x) for x in pd.unique(df[label_col].dropna().astype(str))]
    return JSONResponse({"columns": columns, "classes": classes})


@app.post("/api/preprocess")
async def preprocess(
    boris_file: UploadFile = File(...),
    dlc_files: list[UploadFile] = File(...),
    feature_mode: str = Form("baseline_corrected"),
    bin_seconds: float = Form(2.0),
    pcutoff: float = Form(0.60),
) -> JSONResponse:
    if not dlc_files:
        raise HTTPException(status_code=400, detail="Upload at least one DLC CSV file.")
    if bin_seconds <= 0:
        raise HTTPException(status_code=400, detail="Window/bin length must be > 0 seconds.")
    if not 0.0 <= pcutoff <= 1.0:
        raise HTTPException(status_code=400, detail="pcutoff must be between 0 and 1.")
    task_id, task_dir = new_task("preprocess")
    upload_dir = task_dir / "uploads"
    upload_dir.mkdir(exist_ok=True)
    boris_path = await save_upload(boris_file, upload_dir)
    dlc_paths = [await save_upload(file, upload_dir) for file in dlc_files]
    executor.submit(
        preprocess_worker,
        task_id,
        task_dir,
        boris_path,
        dlc_paths,
        feature_mode,
        float(bin_seconds),
        float(pcutoff),
    )
    return JSONResponse({"task_id": task_id, "status_url": f"/api/tasks/{task_id}"})


@app.post("/api/cross-stimulus")
async def cross_stimulus(
    music_boris_file: UploadFile = File(...),
    music_dlc_files: list[UploadFile] = File(...),
    stroking_boris_file: UploadFile = File(...),
    stroking_dlc_files: list[UploadFile] = File(...),
    music_baseline_seconds: float = Form(500.0),
    music_response_seconds: float = Form(0.0),
    feature_mode: str = Form("baseline_corrected"),
    bin_seconds: float = Form(2.0),
    pcutoff: float = Form(0.60),
    inference_unit: str = Form("mouse"),
    n_permutations: int = Form(500),
) -> JSONResponse:
    if not music_dlc_files:
        raise HTTPException(
            status_code=400, detail="Upload at least one Music CTRL DLC CSV."
        )
    if not stroking_dlc_files:
        raise HTTPException(
            status_code=400, detail="Upload at least one Stroking CTRL DLC CSV."
        )
    if music_baseline_seconds <= 0:
        raise HTTPException(
            status_code=400, detail="Music baseline duration must be > 0 seconds."
        )
    if not np.isfinite(music_response_seconds) or music_response_seconds < 0:
        raise HTTPException(
            status_code=400,
            detail="Music response duration must be > 0 seconds, or 0 for the full video.",
        )
    normalized_music_response_seconds = (
        float(music_response_seconds) if music_response_seconds > 0 else None
    )
    if feature_mode != "baseline_corrected":
        raise HTTPException(
            status_code=400,
            detail="Cross-stimulus comparison currently requires baseline-corrected features.",
        )
    if bin_seconds <= 0:
        raise HTTPException(
            status_code=400, detail="Window/bin length must be > 0 seconds."
        )
    if not 0.0 <= pcutoff <= 1.0:
        raise HTTPException(
            status_code=400, detail="pcutoff must be between 0 and 1."
        )
    inference_unit = str(inference_unit).strip().lower()
    if inference_unit not in {"mouse", "video"}:
        raise HTTPException(
            status_code=400, detail="Inference unit must be mouse or video."
        )
    if n_permutations < 100 or n_permutations > 10000:
        raise HTTPException(
            status_code=400,
            detail="Permutation count must be between 100 and 10000.",
        )
    task_id, task_dir = new_task("cross_stimulus")
    upload_dir = task_dir / "uploads"
    upload_dir.mkdir(exist_ok=True)
    music_upload_dir = upload_dir / "music"
    stroking_upload_dir = upload_dir / "stroking"
    music_upload_dir.mkdir()
    stroking_upload_dir.mkdir()
    music_boris_path = await save_upload(music_boris_file, music_upload_dir)
    for file in music_dlc_files:
        await save_upload(file, music_upload_dir)
    stroking_boris_path = await save_upload(
        stroking_boris_file, stroking_upload_dir
    )
    for file in stroking_dlc_files:
        await save_upload(file, stroking_upload_dir)
    executor.submit(
        cross_stimulus_worker,
        task_id,
        task_dir,
        music_upload_dir,
        music_boris_path.name,
        stroking_upload_dir,
        stroking_boris_path.name,
        float(music_baseline_seconds),
        normalized_music_response_seconds,
        feature_mode,
        float(bin_seconds),
        float(pcutoff),
        inference_unit,
        int(n_permutations),
    )
    return JSONResponse(
        {"task_id": task_id, "status_url": f"/api/tasks/{task_id}"}
    )


@app.post("/api/pipeline")
async def pipeline(
    boris_file: UploadFile = File(...),
    dlc_files: list[UploadFile] = File(...),
    test_boris_file: UploadFile | None = File(None),
    test_dlc_files: list[UploadFile] | None = File(None),
    test_group_name: str = Form("Independent CTRL"),
    test_set_role: str = Form("none"),
    analysis_mode: str = Form("stroking"),
    baseline_seconds: float = Form(30.0),
    music_response_seconds: float = Form(0.0),
    feature_mode: str = Form("baseline_corrected"),
    statistics_unit: str = Form("video"),
    bin_seconds: float = Form(2.0),
    pcutoff: float = Form(0.60),
    balance_training_one_to_one: bool = Form(True),
    models: str = Form('["Logistic Regression","Elastic Net","Random Forest","SVM"]'),
    n_permutations: int = Form(100),
    umap_n_neighbors: int = Form(15),
    umap_min_dist: float = Form(0.1),
    umap_view_mode: str = Form("both"),
) -> JSONResponse:
    if not dlc_files:
        raise HTTPException(status_code=400, detail="Upload at least one DLC CSV file.")
    has_test_boris = test_boris_file is not None and bool(test_boris_file.filename)
    has_test_dlc = bool(test_dlc_files)
    if has_test_boris != has_test_dlc:
        raise HTTPException(
            status_code=400,
            detail="To add a test set, upload both its BORIS file and at least one DLC CSV.",
        )
    test_set_role = str(test_set_role).strip().lower()
    if test_set_role not in {"none", "ctrl_holdout", "experimental"}:
        raise HTTPException(
            status_code=400,
            detail="Test-set role must be none, ctrl_holdout, or experimental.",
        )
    if test_set_role == "none" and has_test_boris:
        # Backward compatibility with pages saved before the explicit role selector.
        test_set_role = "experimental"
    if test_set_role != "none" and not has_test_boris:
        raise HTTPException(
            status_code=400,
            detail="The selected independent-test mode requires BORIS and DLC test files.",
        )
    if feature_mode not in {"raw", "baseline_corrected", "zscore"}:
        raise HTTPException(status_code=400, detail="Unknown feature mode.")
    analysis_mode = str(analysis_mode).strip().lower()
    if analysis_mode not in {"stroking", "music"}:
        raise HTTPException(status_code=400, detail="Analysis mode must be stroking or music.")
    if baseline_seconds <= 0:
        raise HTTPException(status_code=400, detail="Baseline duration must be > 0 seconds.")
    if not np.isfinite(music_response_seconds) or music_response_seconds < 0:
        raise HTTPException(
            status_code=400,
            detail="Music response duration must be > 0 seconds, or 0 for the full video.",
        )
    normalized_music_response_seconds = (
        float(music_response_seconds) if music_response_seconds > 0 else None
    )
    if statistics_unit not in {"video", "mouse"}:
        raise HTTPException(status_code=400, detail="Statistics unit must be video or mouse.")
    if bin_seconds <= 0:
        raise HTTPException(status_code=400, detail="Window/bin length must be > 0 seconds.")
    if not 0.0 <= pcutoff <= 1.0:
        raise HTTPException(status_code=400, detail="pcutoff must be between 0 and 1.")
    if n_permutations < 0 or n_permutations > 10000:
        raise HTTPException(status_code=400, detail="Permutation count must be between 0 and 10000.")
    if umap_n_neighbors < 2:
        raise HTTPException(status_code=400, detail="UMAP neighbors must be at least 2.")
    if umap_min_dist < 0 or umap_min_dist > 1:
        raise HTTPException(status_code=400, detail="UMAP min_dist must be between 0 and 1.")
    if umap_view_mode not in {"combined", "per_mouse", "both"}:
        raise HTTPException(status_code=400, detail="Unknown UMAP display mode.")
    parsed_models = parse_json_list(models, "models")
    if not parsed_models:
        raise HTTPException(status_code=400, detail="Select at least one classifier.")
    task_id, task_dir = new_task("pipeline")
    upload_dir = task_dir / "uploads"
    upload_dir.mkdir(exist_ok=True)
    boris_path = await save_upload(boris_file, upload_dir)
    dlc_paths = [await save_upload(file, upload_dir) for file in dlc_files]
    test_boris_path = await save_upload(test_boris_file, upload_dir) if has_test_boris else None
    test_dlc_paths = [await save_upload(file, upload_dir) for file in (test_dlc_files or [])]
    executor.submit(
        pipeline_worker,
        task_id,
        task_dir,
        boris_path,
        dlc_paths,
        test_boris_path,
        test_dlc_paths,
        str(test_group_name).strip()
        or ("Independent CTRL" if test_set_role == "ctrl_holdout" else "Experimental"),
        test_set_role,
        analysis_mode,
        float(baseline_seconds),
        normalized_music_response_seconds,
        feature_mode,
        statistics_unit,
        float(bin_seconds),
        float(pcutoff),
        bool(balance_training_one_to_one),
        parsed_models,
        int(n_permutations),
        int(umap_n_neighbors),
        float(umap_min_dist),
        umap_view_mode,
    )
    return JSONResponse({"task_id": task_id, "status_url": f"/api/tasks/{task_id}"})


@app.post("/api/classifier")
async def classifier(
    parameter_csv: UploadFile = File(...),
    label_col: str = Form(...),
    positive_class: str = Form(...),
    group_col: str = Form(""),
    feature_cols: str = Form(...),
    models: str = Form(...),
    n_permutations: int = Form(100),
) -> JSONResponse:
    task_id, task_dir = new_task("classifier")
    upload_dir = task_dir / "uploads"
    upload_dir.mkdir(exist_ok=True)
    parameter_path = await save_upload(parameter_csv, upload_dir)
    parsed_features = parse_json_list(feature_cols, "feature_cols")
    parsed_models = parse_json_list(models, "models")
    executor.submit(
        classifier_worker,
        task_id,
        task_dir,
        parameter_path,
        label_col,
        positive_class,
        group_col,
        parsed_features,
        parsed_models,
        int(n_permutations),
    )
    return JSONResponse({"task_id": task_id, "status_url": f"/api/tasks/{task_id}"})


@app.post("/api/pipeline/{task_id}/retrain")
async def retrain_ctrl_pipeline(task_id: str) -> JSONResponse:
    """Re-run the complete CTRL workflow from the saved source files."""
    if task_id in TASKS:
        if TASKS[task_id].get("status") in {"queued", "running"}:
            raise HTTPException(status_code=409, detail="This CTRL workflow is still running.")
        source_task_dir = Path(TASKS[task_id]["task_dir"])
    else:
        candidates: list[Path] = []
        for root in output_roots():
            candidates.extend(root.glob(f"pipeline_*_{task_id}"))
        if not candidates:
            raise HTTPException(status_code=404, detail="CTRL pipeline task was not found.")
        source_task_dir = candidates[0]

    result_path = source_task_dir / "result.json"
    input_dir = source_task_dir / "ctrl_input_files"
    if not result_path.exists() or not input_dir.exists():
        raise HTTPException(
            status_code=409,
            detail="The completed CTRL result or its saved source files are missing.",
        )
    result = json.loads(result_path.read_text(encoding="utf-8"))
    workflow = result.get("workflow", {})
    try:
        boris_path, dlc_paths = preprocessing_pipe.find_files(input_dir)
    except Exception as exc:
        raise HTTPException(
            status_code=409,
            detail=f"Saved CTRL files could not be recovered: {exc}",
        ) from exc
    if not dlc_paths:
        raise HTTPException(status_code=409, detail="No saved CTRL DLC CSV files were found.")

    model_names = list(workflow.get("models") or (result.get("classifier", {}).get("models") or {}).keys())
    if not model_names:
        model_names = ["Logistic Regression", "Elastic Net", "Random Forest", "SVM"]
    umap_result = result.get("umap", {})
    new_task_id, new_task_dir = new_task("pipeline")
    executor.submit(
        pipeline_worker,
        new_task_id,
        new_task_dir,
        boris_path,
        list(dlc_paths),
        None,
        [],
        "Experimental",
        "none",
        str(workflow.get("analysis_mode", "stroking")),
        float(workflow.get("baseline_seconds", 30.0)),
        (
            float(workflow["music_response_seconds"])
            if workflow.get("music_response_seconds") is not None
            else None
        ),
        str(workflow.get("feature_mode", "baseline_corrected")),
        str(workflow.get("statistics_unit", "video")),
        float(workflow.get("bin_seconds", 2.0)),
        float(
            workflow.get(
                "pcutoff", preprocessing_pipe.LIKELIHOOD_THRESHOLD
            )
        ),
        bool(workflow.get("balance_training_one_to_one", False)),
        model_names,
        int(workflow.get("n_permutations", 100)),
        int(workflow.get("umap_n_neighbors", umap_result.get("n_neighbors", 15))),
        float(workflow.get("umap_min_dist", umap_result.get("min_dist", 0.1))),
        str(workflow.get("umap_view_mode", umap_result.get("view_mode", "both"))),
    )
    return JSONResponse(
        {
            "task_id": new_task_id,
            "status_url": f"/api/tasks/{new_task_id}",
            "retrained_from_task_id": task_id,
        }
    )


@app.post("/api/pipeline/{task_id}/apply-test")
async def apply_selected_pipeline_model_to_test(
    task_id: str,
    selected_model: str = Form(...),
    response_behavior: str = Form("pleasure"),
    test_analysis_mode: str = Form("same"),
    test_baseline_seconds: float = Form(30.0),
    test_music_response_seconds: float = Form(0.0),
    test_group_name: str = Form("Experimental"),
    test_set_role: str = Form("experimental"),
    unlabeled_baseline_seconds: float = Form(30.0),
    unlabeled_fps: float = Form(30.0),
    test_boris_file: UploadFile | None = File(None),
    test_dlc_files: list[UploadFile] = File(...),
) -> JSONResponse:
    if not test_dlc_files:
        raise HTTPException(status_code=400, detail="Upload at least one test DLC CSV file.")
    response_behavior = str(response_behavior).strip().lower()
    test_analysis_mode = str(test_analysis_mode).strip().lower()
    test_group_name = str(test_group_name).strip() or "Experimental"
    test_set_role = str(test_set_role).strip().lower()
    if test_set_role not in {"experimental", "ctrl_holdout"}:
        raise HTTPException(
            status_code=400,
            detail="Test-set role must be experimental or ctrl_holdout.",
        )
    has_boris = test_boris_file is not None and bool(test_boris_file.filename)
    if test_set_role == "ctrl_holdout" and not has_boris:
        raise HTTPException(
            status_code=400,
            detail="An independent CTRL holdout requires its BORIS labels.",
        )
    if not has_boris:
        if not np.isfinite(float(unlabeled_baseline_seconds)) or float(unlabeled_baseline_seconds) <= 0:
            raise HTTPException(
                status_code=400,
                detail="Unlabeled-video baseline duration must be greater than 0 seconds.",
            )
        if not np.isfinite(float(unlabeled_fps)) or float(unlabeled_fps) <= 0:
            raise HTTPException(
                status_code=400,
                detail="Unlabeled-video FPS must be greater than 0.",
            )
    if task_id in TASKS:
        if TASKS[task_id].get("status") in {"queued", "running"}:
            raise HTTPException(
                status_code=409,
                detail="Another experimental-group analysis is still running for this CTRL model.",
            )
        task_dir = Path(TASKS[task_id]["task_dir"])
    else:
        candidates: list[Path] = []
        for root in output_roots():
            candidates.extend(root.glob(f"pipeline_*_{task_id}"))
        if not candidates:
            raise HTTPException(status_code=404, detail="CTRL pipeline task was not found.")
        task_dir = candidates[0]

    result_path = task_dir / "result.json"
    if not result_path.exists():
        raise HTTPException(status_code=409, detail="CTRL training must finish before selecting a test model.")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    analysis_mode = str(result.get("workflow", {}).get("analysis_mode", "stroking"))
    resolved_requested_mode = (
        analysis_mode if test_analysis_mode in {"", "same"} else test_analysis_mode
    )
    if test_set_role == "ctrl_holdout" and resolved_requested_mode != analysis_mode:
        raise HTTPException(
            status_code=400,
            detail=(
                "An independent CTRL holdout must use the same stimulus type as training. "
                "Choose Experimental for cross-stimulus decoding."
            ),
        )
    try:
        resolved_test_settings = resolve_locked_test_settings(
            analysis_mode,
            test_analysis_mode,
            response_behavior,
            float(result.get("workflow", {}).get("baseline_seconds", 30.0)),
            (
                float(result["workflow"]["music_response_seconds"])
                if result.get("workflow", {}).get("music_response_seconds") is not None
                else None
            ),
            float(test_baseline_seconds),
            (
                float(test_music_response_seconds)
                if float(test_music_response_seconds) > 0
                else None
            ),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    response_behavior = str(resolved_test_settings["response_behavior"])
    test_analysis_mode = str(resolved_test_settings["test_analysis_mode"])
    test_baseline_seconds = float(resolved_test_settings["baseline_seconds"])
    test_music_response_seconds_resolved = resolved_test_settings[
        "music_response_seconds"
    ]
    locked = str(
        result.get("workflow", {}).get("locked_test_model")
        or (result.get("test") or {}).get("selected_ctrl_model")
        or ""
    ).strip()
    if locked and selected_model != locked:
        raise HTTPException(
            status_code=409,
            detail=f"CTRL model is already locked as {locked!r}; additional experimental groups must reuse it.",
        )
    available_models = set((result.get("classifier", {}).get("models") or {}).keys())
    if selected_model not in available_models:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model {selected_model!r}. Available models: {', '.join(sorted(available_models))}",
        )

    if task_id not in TASKS:
        TASKS[task_id] = {
            "task_id": task_id,
            "kind": "pipeline",
            "status": "complete",
            "created_at": "",
            "updated_at": now_text(),
            "task_dir": str(task_dir),
            "message": "Recovered completed CTRL pipeline",
            "progress": 100.0,
            "result": result,
            "error": None,
        }

    test_upload_dir = task_dir / (
        f"test_uploads_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    )
    test_upload_dir.mkdir(exist_ok=False)
    test_boris_path = (
        await save_upload(test_boris_file, test_upload_dir) if has_boris else None
    )
    test_dlc_paths = [await save_upload(file, test_upload_dir) for file in test_dlc_files]
    update_task(
        task_id,
        status="queued",
        message=f"Model locked: {selected_model}; test analysis queued",
        progress=0.0,
        result=result,
        error=None,
    )
    executor.submit(
        pipeline_selected_test_worker,
        task_id,
        task_dir,
        test_boris_path,
        test_dlc_paths,
        selected_model,
        response_behavior,
        test_group_name,
        test_set_role,
        test_analysis_mode,
        test_baseline_seconds,
        test_music_response_seconds_resolved,
        float(unlabeled_baseline_seconds),
        float(unlabeled_fps),
    )
    return JSONResponse({"task_id": task_id, "status_url": f"/api/tasks/{task_id}"})


@app.post("/api/pipeline/{task_id}/compare-tests")
async def compare_selected_pipeline_tests(
    task_id: str,
    reference_test_run_id: str = Form(...),
    comparison_test_run_id: str = Form(...),
) -> JSONResponse:
    reference_test_run_id = str(reference_test_run_id).strip()
    comparison_test_run_id = str(comparison_test_run_id).strip()
    if not reference_test_run_id or not comparison_test_run_id:
        raise HTTPException(
            status_code=400, detail="Choose both independent test sets."
        )
    if reference_test_run_id == comparison_test_run_id:
        raise HTTPException(
            status_code=400, detail="Choose two different independent test sets."
        )
    if task_id in TASKS:
        if TASKS[task_id].get("status") in {"queued", "running"}:
            raise HTTPException(
                status_code=409,
                detail="Another analysis is still running for this CTRL workflow.",
            )
        task_dir = Path(TASKS[task_id]["task_dir"])
    else:
        candidates: list[Path] = []
        for root in output_roots():
            candidates.extend(root.glob(f"pipeline_*_{task_id}"))
        if not candidates:
            raise HTTPException(
                status_code=404, detail="CTRL pipeline task was not found."
            )
        task_dir = candidates[0]
    result_path = task_dir / "result.json"
    if not result_path.exists():
        raise HTTPException(
            status_code=409, detail="CTRL training result is missing."
        )
    result = json.loads(result_path.read_text(encoding="utf-8"))
    catalog = {
        str(entry["test_run_id"]): entry for entry in saved_test_catalog(result)
    }
    missing_ids = [
        run_id
        for run_id in [reference_test_run_id, comparison_test_run_id]
        if run_id not in catalog
    ]
    if missing_ids:
        raise HTTPException(
            status_code=400,
            detail="Unknown saved test run: " + ", ".join(missing_ids),
        )
    if task_id not in TASKS:
        TASKS[task_id] = {
            "task_id": task_id,
            "kind": "pipeline",
            "status": "complete",
            "created_at": "",
            "updated_at": now_text(),
            "task_dir": str(task_dir),
            "message": "Recovered completed CTRL pipeline",
            "progress": 100.0,
            "result": result,
            "error": None,
        }
    update_task(
        task_id,
        status="queued",
        message="Independent test-set comparison queued",
        progress=0.0,
        result=result,
        error=None,
    )
    executor.submit(
        pipeline_test_comparison_worker,
        task_id,
        task_dir,
        reference_test_run_id,
        comparison_test_run_id,
    )
    return JSONResponse(
        {"task_id": task_id, "status_url": f"/api/tasks/{task_id}"}
    )


@app.post("/api/apply-model")
async def apply_model(
    parameter_csv: UploadFile = File(...),
    reference_parameter_csv: UploadFile | None = File(None),
    reference_prediction_csv: UploadFile | None = File(None),
    trained_model: UploadFile = File(...),
    feature_list_csv: UploadFile = File(...),
    reference_prediction_model: str = Form(""),
    video_col: str = Form("video_id"),
    mouse_col: str = Form("mouse_id"),
    group_col: str = Form("group"),
    default_group: str = Form("experimental"),
    stage_col: str = Form("behavior"),
    baseline_value: str = Form("baseline"),
    response_value: str = Form("pleasure"),
    time_col: str = Form("bin_start_s"),
    end_time_col: str = Form("bin_stop_s"),
    reference_group: str = Form("CTRL"),
    experimental_group: str = Form("Experimental"),
    probability_threshold: float = Form(0.5),
    n_group_permutations: int = Form(1000),
) -> JSONResponse:
    if probability_threshold <= 0 or probability_threshold >= 1:
        raise HTTPException(status_code=400, detail="Probability threshold must be between 0 and 1.")
    task_id, task_dir = new_task("apply_model")
    upload_dir = task_dir / "uploads"
    upload_dir.mkdir(exist_ok=True)
    parameter_path = await save_upload(parameter_csv, upload_dir)
    reference_path = await save_upload(reference_parameter_csv, upload_dir) if reference_parameter_csv is not None else None
    reference_prediction_path = (
        await save_upload(reference_prediction_csv, upload_dir) if reference_prediction_csv is not None else None
    )
    model_path = await save_upload(trained_model, upload_dir)
    feature_path = await save_upload(feature_list_csv, upload_dir)
    executor.submit(
        apply_model_worker,
        task_id,
        task_dir,
        parameter_path,
        reference_path,
        reference_prediction_path,
        model_path,
        feature_path,
        reference_prediction_model,
        video_col,
        mouse_col,
        group_col,
        default_group,
        stage_col,
        baseline_value,
        response_value,
        time_col,
        end_time_col,
        reference_group,
        experimental_group,
        float(probability_threshold),
        int(n_group_permutations),
    )
    return JSONResponse({"task_id": task_id, "status_url": f"/api/tasks/{task_id}"})


@app.get("/api/pipeline/latest")
def latest_completed_pipeline() -> JSONResponse:
    candidates: list[Path] = []
    for root in output_roots():
        candidates.extend(path for path in root.glob("pipeline_*") if (path / "result.json").exists())
    candidates.sort(key=lambda path: (path / "result.json").stat().st_mtime, reverse=True)
    for task_dir in candidates:
        result = json.loads((task_dir / "result.json").read_text(encoding="utf-8"))
        if result.get("classifier") and result.get("workflow"):
            task_id = task_dir.name.rsplit("_", 1)[-1]
            payload = recover_task_payload(task_id)
            if payload is not None:
                return JSONResponse(payload)
    raise HTTPException(status_code=404, detail="No completed CTRL pipeline was found.")


@app.get("/api/pipeline/locked-model-history")
def locked_pipeline_model_history() -> JSONResponse:
    """List reusable frozen CTRL models without loading or retraining them."""
    candidates: list[Path] = []
    for root in output_roots():
        candidates.extend(
            path for path in root.glob("pipeline_*") if (path / "result.json").exists()
        )
    entries: list[dict[str, Any]] = []
    for task_dir in candidates:
        try:
            result_path = task_dir / "result.json"
            result = json.loads(result_path.read_text(encoding="utf-8"))
            workflow = result.get("workflow") or {}
            classifier = result.get("classifier") or {}
            locked_model = str(
                workflow.get("locked_test_model")
                or (result.get("test") or {}).get("selected_ctrl_model")
                or ""
            ).strip()
            if not locked_model:
                continue
            classifier_output = Path(str(classifier.get("output_dir") or ""))
            model_path = classifier_output / (
                f"final_model_{classifier_core.safe_name(locked_model)}.joblib"
            )
            if not model_path.exists():
                continue
            task_id = task_dir.name.rsplit("_", 1)[-1]
            entries.append(
                {
                    "task_id": task_id,
                    "task_folder": task_dir.name,
                    "modified_at": datetime.fromtimestamp(
                        result_path.stat().st_mtime
                    ).isoformat(timespec="seconds"),
                    "analysis_mode": str(
                        workflow.get("analysis_mode", "stroking")
                    ),
                    "ctrl_response_behavior": str(
                        workflow.get("ctrl_response_behavior", "pleasure")
                    ),
                    "locked_model": locked_model,
                    "recommended_model": str(
                        classifier.get("recommended_model")
                        or classifier.get("best_model")
                        or ""
                    ),
                    "feature_mode": str(
                        workflow.get("feature_mode", "baseline_corrected")
                    ),
                    "bin_seconds": workflow.get("bin_seconds"),
                    "pcutoff": workflow.get("pcutoff"),
                    "balance_training_one_to_one": bool(
                        workflow.get("balance_training_one_to_one", False)
                    ),
                    "n_dlc_files": workflow.get("n_dlc_files"),
                    "n_parameter_rows": workflow.get("n_parameter_rows"),
                    "n_classifier_rows": workflow.get("n_classifier_rows"),
                    "n_features": workflow.get("n_features"),
                    "n_saved_tests": len(result.get("test_history") or [])
                    or (1 if result.get("test") else 0),
                    "model_path": str(model_path),
                    "open_url": f"/?task={task_id}",
                }
            )
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
    entries.sort(key=lambda item: str(item["modified_at"]), reverse=True)
    return JSONResponse({"models": entries[:100], "count": len(entries)})


@app.get("/api/tasks/{task_id}")
def task_status(task_id: str) -> JSONResponse:
    if task_id not in TASKS:
        recovered = recover_task_payload(task_id)
        if recovered is None:
            raise HTTPException(status_code=404, detail="Task not found.")
        return JSONResponse(recovered)
    payload = {k: v for k, v in TASKS[task_id].items() if k != "task_dir"}
    return JSONResponse(payload)


@app.get("/api/tasks/{task_id}/download")
def download_task(task_id: str) -> FileResponse:
    if task_id in TASKS:
        task_dir = Path(TASKS[task_id]["task_dir"])
    else:
        candidates = []
        for root in output_roots():
            candidates.extend(root.glob(f"*_{task_id}"))
        if not candidates:
            raise HTTPException(status_code=404, detail="Task not found.")
        task_dir = candidates[0]
    zip_path = zip_directory(task_dir)
    return FileResponse(zip_path, filename=zip_path.name, media_type="application/zip")
