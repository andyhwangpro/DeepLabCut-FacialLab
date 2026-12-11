#!/usr/bin/env python
from __future__ import annotations

"""Mouse-blocked, fit-window-selection-corrected PCA distance permutation test."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer


SOURCE_NPZ = Path("outputs/trial_trajectories_label_baseline_corrected.npz")
OUTPUT_DIR = Path("outputs/pca_distance_permutation_test")
CONDITIONS = ("sucrose", "quinine")
FIT_ENDS_S = (2.0, 3.0, 4.0, 5.0, 10.0)
EVALUATION_WINDOW = (0.0, 5.0)
BIN_SIZE_S = 0.2
N_PERMUTATIONS = 1000
RANDOM_STATE = 42

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)


def bin_trials(trials: np.ndarray, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    edges = np.arange(float(times.min()), float(times.max()) + 1e-9, BIN_SIZE_S)
    binned: list[np.ndarray] = []
    centers: list[float] = []
    for index, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        if index == len(edges) - 2:
            mask = (times >= left - 1e-9) & (times <= right + 1e-9)
        else:
            mask = (times >= left - 1e-9) & (times < right - 1e-9)
        if not np.any(mask):
            continue
        binned.append(np.mean(trials[:, mask, :], axis=1))
        centers.append((left + right) / 2.0)
    return np.stack(binned, axis=1), np.asarray(centers)


def candidate_scores(
    trials: np.ndarray, labels: np.ndarray, times: np.ndarray
) -> dict[float, float]:
    means = {
        condition: np.mean(trials[labels == condition], axis=0)
        for condition in CONDITIONS
    }
    onset_idx = int(np.flatnonzero(times >= -1e-9)[0])
    evaluation_mask = (times >= EVALUATION_WINDOW[0] - 1e-9) & (
        times <= EVALUATION_WINDOW[1] + 1e-9
    )
    scores: dict[float, float] = {}
    for fit_end in FIT_ENDS_S:
        fit_mask = (times >= -1e-9) & (times <= fit_end + 1e-9)
        fit_matrix = np.vstack([means[c][fit_mask] for c in CONDITIONS])
        imputer = SimpleImputer(strategy="median")
        fit_matrix = imputer.fit_transform(fit_matrix)
        pca = PCA(n_components=3, random_state=RANDOM_STATE).fit(fit_matrix)
        aligned: dict[str, np.ndarray] = {}
        for condition in CONDITIONS:
            trajectory = pca.transform(imputer.transform(means[condition]))
            aligned[condition] = trajectory - trajectory[onset_idx]
        distance = np.linalg.norm(
            aligned["sucrose"] - aligned["quinine"], axis=1
        )
        scores[fit_end] = float(np.mean(distance[evaluation_mask]))
    return scores


def permute_within_mouse(
    labels: np.ndarray, mouse_ids: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    shuffled = labels.copy()
    for mouse in np.unique(mouse_ids):
        indices = np.flatnonzero(mouse_ids == mouse)
        shuffled[indices] = rng.permutation(labels[indices])
    return shuffled


def save_figure(fig: plt.Figure, base: Path) -> None:
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-npz", type=Path, default=SOURCE_NPZ, help="NPZ containing trajectories, time_s, condition, mouse_id, event_id.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Output directory for permutation summary and figure.")
    parser.add_argument("--n-permutations", type=int, default=N_PERMUTATIONS, help="Number of mouse-blocked permutations.")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    global SOURCE_NPZ, OUTPUT_DIR, N_PERMUTATIONS, RANDOM_STATE
    SOURCE_NPZ = args.source_npz.resolve()
    OUTPUT_DIR = args.output_dir.resolve()
    N_PERMUTATIONS = int(args.n_permutations)
    RANDOM_STATE = int(args.seed)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with np.load(SOURCE_NPZ, allow_pickle=False) as data:
        trials = np.asarray(data["trajectories"], dtype=float)
        times = np.asarray(data["time_s"], dtype=float)
        labels = np.asarray(data["condition"]).astype(str)
        mouse_ids = np.asarray(data["mouse_id"]).astype(str)
        event_ids = np.asarray(data["event_id"]).astype(str)
    trials, times = bin_trials(trials, times)

    observed_scores = candidate_scores(trials, labels, times)
    observed_best_end = max(observed_scores, key=observed_scores.get)
    observed_selected = observed_scores[observed_best_end]
    observed_fixed_0_3 = observed_scores[3.0]

    rng = np.random.default_rng(RANDOM_STATE)
    rows: list[dict[str, float | int]] = []
    for permutation in range(N_PERMUTATIONS):
        permuted_labels = permute_within_mouse(labels, mouse_ids, rng)
        scores = candidate_scores(trials, permuted_labels, times)
        selected_end = max(scores, key=scores.get)
        rows.append(
            {
                "permutation": permutation + 1,
                "selected_max_mean_distance": scores[selected_end],
                "selected_fit_end_s": selected_end,
                "fixed_0_3s_mean_distance": scores[3.0],
            }
        )
        if (permutation + 1) % 100 == 0:
            print(f"Completed {permutation + 1}/{N_PERMUTATIONS}", flush=True)

    null = pd.DataFrame(rows)
    selection_p = (
        int(np.sum(null["selected_max_mean_distance"] >= observed_selected)) + 1
    ) / (N_PERMUTATIONS + 1)
    fixed_p = (
        int(np.sum(null["fixed_0_3s_mean_distance"] >= observed_fixed_0_3)) + 1
    ) / (N_PERMUTATIONS + 1)

    null.to_csv(OUTPUT_DIR / "permutation_null_distribution.csv", index=False)
    pd.DataFrame(
        [
            {
                "n_mice": len(np.unique(mouse_ids)),
                "n_sucrose_events": int(np.sum(labels == "sucrose")),
                "n_quinine_events": int(np.sum(labels == "quinine")),
                "n_permutations": N_PERMUTATIONS,
                "observed_selected_fit_end_s": observed_best_end,
                "observed_selected_mean_distance": observed_selected,
                "selection_corrected_p": selection_p,
                "observed_fixed_0_3s_mean_distance": observed_fixed_0_3,
                "fixed_0_3s_p": fixed_p,
            }
        ]
    ).to_csv(OUTPUT_DIR / "permutation_test_summary.csv", index=False)
    pd.DataFrame(
        [
            {
                "fit_end_s": fit_end,
                "observed_mean_distance_0_5s": observed_scores[fit_end],
            }
            for fit_end in FIT_ENDS_S
        ]
    ).to_csv(OUTPUT_DIR / "observed_candidate_fit_scores.csv", index=False)
    pd.DataFrame(
        {"event_id": event_ids, "mouse_id": mouse_ids, "condition": labels}
    ).to_csv(OUTPUT_DIR / "events_in_test.csv", index=False)

    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    values = null["selected_max_mean_distance"].to_numpy()
    ax.hist(values, bins=28, color="#B8B8B8", edgecolor="white", linewidth=0.5)
    ax.axvline(observed_selected, color="#D95F5F", lw=1.8)
    ax.text(
        0.98, 0.95,
        f"Observed = {observed_selected:.3f}\n"
        f"selected fit = 0–{observed_best_end:g} s\n"
        f"selection-corrected p = {selection_p:.4f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=7,
    )
    ax.set(
        xlabel="Maximum permuted mean Euclidean distance (0–5 s)",
        ylabel="Count",
        title="Mouse-blocked, fit-window-corrected permutation test",
    )
    ax.tick_params(direction="out", length=3, width=0.8)
    fig.subplots_adjust(left=0.17, right=0.97, bottom=0.19, top=0.86)
    save_figure(fig, OUTPUT_DIR / "selection_corrected_permutation_test")

    (OUTPUT_DIR / "README.txt").write_text(
        "Labels were shuffled within mouse while preserving each mouse's event "
        "counts. Each permutation recomputed condition means, PCA for candidate "
        "fit endpoints 2, 3, 4, 5, and 10 s, onset alignment, and the 0-5 s mean "
        "PC1-PC3 Euclidean distance. The maximum candidate score was used to "
        "correct for data-driven fit-window selection. Baseline-corrected event "
        "trajectories were inherited unchanged. This is a conditional event-level "
        "test with mouse-blocked shuffling, not a substitute for more animals.\n",
        encoding="utf-8",
    )
    print("Observed candidate scores:", observed_scores)
    print(f"Selection-corrected p={selection_p:.6f}")
    print(f"Fixed 0-3 s p={fixed_p:.6f}")
    print(f"Outputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
