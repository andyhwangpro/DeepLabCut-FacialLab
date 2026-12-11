# DLC FacialLab Web Application

This directory contains the FastAPI backend, single-page frontend (`static/index.html`), cross-stimulus analysis module, 3D UMAP trajectory utilities, Docker configuration, Windows portable packaging scripts, and automated test suite.

For full installation, usage, synthetic demo instructions, and methodological notes, see the root [`README.md`](../README.md).

## Quick Launch

From the repository root:

```bash
python -m pip install -r facial_classifier_web/requirements.txt
python -m uvicorn facial_classifier_web.app:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000`.

## Result Directory Layout

Each analysis task produces a downloadable ZIP with structured outputs:

- `01_preprocessing/` — Per-frame and binned geometric features, baseline-corrected tables, feature lists, and `pcutoff_qc_by_video_bodypart.csv`.
- `02_classifier/` — LOMO CV metrics, out-of-fold predictions, mouse-block permutation results, feature importance, and frozen `.joblib` models.
- `03_umap/` — Reference UMAP coordinates (`umap_coordinates.csv`) and state-space plots.
- `04_test_preprocessing/` — Independent test-set baseline-correction / z-score parameters.
- `05_test_predictions/` — Frozen-model probability timecourses, confusion matrices, and projections onto the frozen CTRL reference UMAP.
- `06_test_set_comparisons/` — Pairwise comparison between independent test cohorts (probability curves, $\Delta$ probability, baseline-relative AUC, permutation tests, and feature-wise AUC).
