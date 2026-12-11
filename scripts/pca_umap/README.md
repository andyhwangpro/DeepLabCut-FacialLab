# Standalone PCA & UMAP Trajectory Scripts

This folder contains command-line analysis scripts for exploratory dimensionality reduction, trajectory kinematics, and statistical permutation testing on DeepLabCut facial tracking datasets.

## Scripts

### 1. Event-Locked Side-View PCA Trajectories
- **`sideview_pca_trajectory.py`**: Computes normalized side-view facial geometry features from DLC CSVs, aligns events from `-5 s` to `+5 s` around BORIS point events, applies per-event pre-stimulus baseline subtraction (`-5..0 s`), fits 3D PCA on the `0..5 s` stimulation window, and projects the full trajectory without post-PCA manual alignment.
- **`sideview_pca_trajectory_zscore.py`**: Extends the above by z-scoring each baseline-corrected feature across all `event × time` samples prior to averaging and fitting PCA.

```bash
python scripts/pca_umap/sideview_pca_trajectory.py \
  --csv-dir path/to/dlc_csvs \
  --label-file path/to/labels.xlsx \
  --behavior betacitro \
  --output-dir outputs/sideview_pca

python scripts/pca_umap/sideview_pca_trajectory_zscore.py \
  --csv-dir path/to/dlc_csvs \
  --label-file path/to/labels.xlsx \
  --behavior betacitro \
  --output-dir outputs/sideview_pca_zscore
```

### 2. PCA Trajectory Distance & Speed
- **`plot_pca_distance_speed.py`**: Reads `pca_trajectory_coordinates_zscore.csv` (`time_s`, `PC1`, `PC2`, `PC3`) and computes Euclidean distance from the pre-stimulus baseline centroid along with instantaneous step speed per second.

```bash
python scripts/pca_umap/plot_pca_distance_speed.py \
  --coord-file outputs/sideview_pca_zscore/pca_trajectory_coordinates_zscore.csv
```

### 3. Selection-Corrected PCA Distance Permutation Test
- **`pca_distance_permutation_test.py`**: Runs a mouse-blocked permutation test on saved trial trajectories (`.npz` with `trajectories`, `time_s`, `condition`, `mouse_id`, `event_id`). Within each permutation, PCA is refitted across candidate fit endpoints (`2, 3, 4, 5, 10 s`) and the maximum candidate distance is taken to correct for data-driven fit-window selection.

```bash
python scripts/pca_umap/pca_distance_permutation_test.py \
  --source-npz outputs/trial_trajectories_label_baseline_corrected.npz \
  --n-permutations 1000 \
  --output-dir outputs/pca_permutation
```

### 4. DLC-Aligned Facial HOG → PCA → 3D UMAP
- **`hog_pca_umap_3d_trajectory.py`**: Uses DLC `ear_base` and `nose_tip` coordinates to extract translation-, rotation-, and scale-normalized facial ROIs from raw videos, computes HOG descriptors, applies per-video baseline subtraction ($\Delta$HOG by default), reduces dimensionality via PCA (50 PCs) + 3D UMAP, and saves static/interactive trajectory plots alongside ROI/HOG quality-control panels.

Additional dependencies for this script: `opencv-python`, `scikit-image`, and `plotly` (optional, for interactive 3D HTML plots).

```bash
# Validate video / DLC CSV / BORIS matching first
python scripts/pca_umap/hog_pca_umap_3d_trajectory.py \
  --project-dir path/to/video_project \
  --dry-run

# Run full baseline-corrected HOG -> PCA -> 3D UMAP analysis
python scripts/pca_umap/hog_pca_umap_3d_trajectory.py \
  --project-dir path/to/video_project \
  --all-videos
```
