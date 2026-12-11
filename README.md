# DLC FacialLab

**End-to-end DeepLabCut + BORIS facial behavior analysis platform, machine learning workflow, and PCA/UMAP trajectory suite.**

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![CI](https://github.com/andyhwangpro/DeepLabCut-FacialLab/actions/workflows/ci.yml/badge.svg)](https://github.com/andyhwangpro/DeepLabCut-FacialLab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

DLC FacialLab transforms 2D facial keypoint coordinates exported by [DeepLabCut](https://github.com/DeepLabCut/DeepLabCut) and behavioral annotations from [BORIS](https://www.boris.unito.it/) into normalized facial geometry features, mouse-level cross-validated state classifiers, frozen-model cross-group comparisons, and exploratory PCA/UMAP state-space trajectories.

It includes both an **interactive web application** (FastAPI + single-page UI, deployable locally, via Docker, or on Render) and **standalone CLI scripts** for event-locked PCA trajectories, trajectory kinematics, permutation testing, and DLC-aligned HOG → PCA → 3D UMAP analysis.

---

## Workflow Overview

```mermaid
flowchart LR
    A["DeepLabCut CSVs<br/>(3-row multi-header)"] --> C["Bodypart-wise pcutoff QC<br/>& Geometric Feature Extraction"]
    B["BORIS Labels<br/>(CSV / XLSX)"] --> C
    C --> D["Time-Window Binning &<br/>Baseline Correction / Z-score"]
    D --> E["Mouse-Level LOMO CV<br/>(LR, Elastic Net, RF, SVM)<br/>+ Block Permutation Test"]
    D --> F["PCA / UMAP<br/>State-Space Trajectories"]
    E --> G["Frozen Reference Model<br/>& Independent Test-Set Comparison"]
    F --> G
```

---

## Key Capabilities

### 1. Interactive Web Application (`facial_classifier_web/`)
- **Strict Bodypart-Wise Quality Control (`pcutoff`)**: Low-likelihood landmarks are masked per bodypart and per frame without dropping the entire frame or interpolating low-confidence coordinates.
- **20 Normalized Facial Metrics**: Computes eye opening/area/aspect ratio, ear width/height/area/angle/position, whisker-pad area/depth/speed, nose length/angle, mouth–chin angle, and pupil geometry.
- **Anti-Leakage Model Evaluation**:
  - **Leave-One-Mouse-Out (LOMO)** cross-validation across Logistic Regression, Elastic Net, Random Forest, and SVM.
  - **1:1 Balanced Training Sampling**: Subsamples the longer state evenly per video for training, LOMO CV, and permutation tests while preserving full timecourses for plotting and UMAP.
  - **Mouse-Block Permutation Testing**: Swaps entire baseline/response label blocks per animal (exact enumeration for `n <= 8` mice; unique Monte-Carlo draws for larger cohorts) to preserve temporal autocorrelation.
  - **Frozen Control Model & Multi-Cohort Comparison**: Lock a trained reference model and project multiple independent test cohorts (preventing any `mouse_id` overlap between training and test sets) to compare probability timecourses, $\Delta$ probability, baseline-relative AUC, side-by-side confusion matrices, and frozen-reference UMAP projections.
- **Multiple Stimulus Paradigms**: Supports interval-based paradigms (e.g., stroking/immobility with 0–100% progress alignment), onset-point paradigms (e.g., music with configurable pre-onset baseline and post-onset analysis windows), continuous onset-aligned paradigms (e.g., sucrose), unlabeled full-video inference, and **Cross-Stimulus Comparison** (shared vs. stimulus-specific features, PCA representational similarity, and bidirectional cross-decoding).

### 2. Standalone PCA & UMAP Analysis Suite (`scripts/pca_umap/`)
- **Event-Locked 3D PCA Trajectories** (`sideview_pca_trajectory.py`, `sideview_pca_trajectory_zscore.py`): Per-event pre-stimulus baseline subtraction, optional feature-wise z-scoring, PCA fit on the stimulation window, and full pre/post-onset 3D projection without manual post-PCA alignment.
- **Trajectory Kinematics** (`plot_pca_distance_speed.py`): Quantifies 3D PCA Euclidean deviation from the baseline centroid and instantaneous trajectory speed across time bins.
- **Selection-Corrected PCA Permutation Test** (`pca_distance_permutation_test.py`): Mouse-blocked permutation test evaluating inter-condition PCA trajectory separation while correcting for data-driven fit-window selection.
- **DLC-Aligned HOG → PCA → 3D UMAP** (`hog_pca_umap_3d_trajectory.py`): Extracts landmark-aligned facial ROIs directly from video frames, computes baseline-corrected $\Delta$HOG vectors, applies PCA denoising + 3D UMAP embedding, and exports static figures, interactive 3D HTML trajectories, and ROI/HOG QC panels.
- **Event-Locked & Baseline-Aligned 3D UMAP Plotting** (`facial_classifier_web/plot_event_locked_stroking_umap_trial.py`, `facial_classifier_web/plot_umap_baseline_response_trial.py`): Reusable CLI plotting utilities for 3D UMAP trajectories.

---

## Quick Start

### Option A: Run Locally (Python 3.10–3.12)

```bash
git clone https://github.com/andyhwangpro/DeepLabCut-FacialLab.git
cd DeepLabCut-FacialLab

python -m pip install -r facial_classifier_web/requirements.txt
python -m uvicorn facial_classifier_web.app:app --host 127.0.0.1 --port 8000
```

Open **`http://127.0.0.1:8000`** in your browser.

On Windows, you can also launch the app via `facial_classifier_web/run_server.cmd` or build a self-contained portable package with `facial_classifier_web/BUILD_PORTABLE_PACKAGE.ps1`.

### Option B: Try Immediately with Synthetic Demo Data

No real lab data is required to test the full web workflow. Generate a small synthetic dataset (4 control mice, 3 experimental mice, 21 facial landmarks, matching BORIS labels):

```bash
python examples/generate_demo_data.py
```

This creates `examples/demo_dataset/` containing:
- `ctrl_dlc_csv/` (4 synthetic DLC CSV files)
- `exp_dlc_csv/` (3 synthetic DLC CSV files)
- `boris_labels_demo.csv` (matching `baseline` and `pleasure` intervals)

Upload `boris_labels_demo.csv` and `ctrl_dlc_csv/*.csv` in the web UI to run training/CV/UMAP, then add `exp_dlc_csv/*.csv` as an independent test set.

### Option C: Docker

```bash
docker build -f facial_classifier_web/Dockerfile -t dlc-faciallab .
docker run --rm -p 8000:8000 dlc-faciallab
```

### Option D: Cloud Deployment (Render)

The repository includes [`render.yaml`](render.yaml) and [`facial_classifier_web/Dockerfile`](facial_classifier_web/Dockerfile). Connect your GitHub repository in Render as a **New Blueprint Instance** to deploy a public HTTPS instance.

> **Note:** Cloud containers store task outputs under `/tmp/facial_classifier_outputs`, which is ephemeral on restart. Download the generated result ZIP upon task completion.

---

## Standalone PCA & UMAP Scripts

All standalone dimensionality-reduction scripts live in [`scripts/pca_umap/`](scripts/pca_umap/) and expose CLI arguments (`--help` for full options). See [`scripts/pca_umap/README.md`](scripts/pca_umap/README.md) for detailed parameter descriptions.

| Script | Purpose | Example Usage |
| :--- | :--- | :--- |
| `scripts/pca_umap/sideview_pca_trajectory.py` | Baseline-corrected 3D PCA trajectory from side-view DLC CSVs + BORIS labels | `python scripts/pca_umap/sideview_pca_trajectory.py --csv-dir data/csvs --label-file data/labels.xlsx --output-dir outputs/pca` |
| `scripts/pca_umap/sideview_pca_trajectory_zscore.py` | Z-scored variant of the 3D event-locked PCA trajectory | `python scripts/pca_umap/sideview_pca_trajectory_zscore.py --csv-dir data/csvs --label-file data/labels.xlsx --output-dir outputs/pca_z` |
| `scripts/pca_umap/plot_pca_distance_speed.py` | Distance-from-baseline & trajectory speed plots from 3D PCA coordinates | `python scripts/pca_umap/plot_pca_distance_speed.py --coord-file outputs/pca_z/pca_trajectory_coordinates_zscore.csv` |
| `scripts/pca_umap/pca_distance_permutation_test.py` | Mouse-blocked, fit-window-corrected PCA distance permutation test | `python scripts/pca_umap/pca_distance_permutation_test.py --source-npz outputs/trials.npz --output-dir outputs/perm` |
| `scripts/pca_umap/hog_pca_umap_3d_trajectory.py` | DLC-aligned facial ROI → $\Delta$HOG → PCA → 3D UMAP trajectory & QC | `python scripts/pca_umap/hog_pca_umap_3d_trajectory.py --project-dir data/video_project --dry-run` |

*(Optional extra packages for `hog_pca_umap_3d_trajectory.py`: `opencv-python`, `scikit-image`, and `plotly` for interactive HTML output.)*

---

## Input Format Specification

1. **DeepLabCut CSVs**: Standard 3-row multi-header output (`scorer`, `bodyparts`, `coords` with `x`, `y`, `likelihood`). Filenames must match the corresponding `Observation id` or `Media file name` stem in the BORIS table.
2. **BORIS Label Table (`.csv` or `.xlsx`)**: Requires columns `Behavior`, `Start (s)`, `Stop (s)` (optional for onset-only point events such as music), `Subject`, and `Observation id` (or `Media file name`).
3. **Default Keypoint Schema**: 21 facial landmarks (`nose_tip`, `nose_top`, `nose_base`, `pad_top`, `pad_side`, `pad_center`, `eye_front`, `eye_top`, `eye_back`, `eye_bottom`, `ear_tip`, `ear_base`, `ear_outer_edge`, `ear_inner_edge`, `lower_lip`, `chin_mid`, `chin_tip`, `pupil_front`, `pupil_back`, `pupil_top`, `pupil_bottom`).

---

## Methodological & Interpretability Notes

- **No Train/Test Animal Leakage**: Training and held-out test sets are enforced to be disjoint by `mouse_id`.
- **Exploratory Embeddings**: PCA and UMAP projections are exploratory visualizations, not standalone hypothesis tests.
- **Model Probability Semantics**: Classifier probabilities reflect similarity to the training-defined DLC facial-feature pattern rather than a direct readout of subjective emotion.
- **Statistical Unit**: Video- or event-level summaries are useful for diagnostics, whereas biological inference should prioritize animal-level (`mouse_id`) independent replicates.

---

## Running Tests

```bash
for f in facial_classifier_web/tests/test_*.py; do
  PYTHONPATH=. python "$f"
done
```

On Windows PowerShell:

```powershell
$env:PYTHONPATH = "."
Get-ChildItem facial_classifier_web\tests\test_*.py | ForEach-Object { python $_.FullName }
```

The test suite verifies bodypart-wise `pcutoff` masking, vectorized time-window binning, 1:1 balanced training sampling, mouse-block permutation testing, CTRL holdout independence, out-of-fold row mapping, independent test-set comparison, music timing & continuous UMAP, unlabeled full-video inference, and cross-stimulus analysis.

---

## Repository Structure

```text
DLC-FacialLab/
├── stroking_baseline_pleasure_facial_ml.py   # DLC + BORIS preprocessing & feature engine
├── facial_classifier_gui_app.py              # Classifiers, LOMO CV, block permutation & model freezing
├── render.yaml                               # Render Blueprint deployment config
├── facial_classifier_web/
│   ├── app.py                                # FastAPI backend & task orchestration
│   ├── cross_stimulus_analysis.py            # Cross-stimulus comparison & PCA similarity
│   ├── plot_event_locked_stroking_umap_trial.py
│   ├── plot_umap_baseline_response_trial.py
│   ├── static/index.html                     # Single-page web UI
│   ├── tests/                                # Automated unit & workflow smoke tests
│   ├── Dockerfile                            # Container build definition
│   ├── requirements.txt                      # Core Python dependencies
│   └── BUILD_PORTABLE_PACKAGE.ps1            # Windows portable bundle builder
├── scripts/
│   └── pca_umap/                             # Standalone PCA & HOG-UMAP trajectory scripts
├── examples/
│   └── generate_demo_data.py                 # Synthetic DLC + BORIS demo data generator
├── .github/workflows/ci.yml                  # GitHub Actions CI pipeline
├── .gitignore
├── LICENSE
└── README.md
```

---

## License

This project is released under the [MIT License](LICENSE).
