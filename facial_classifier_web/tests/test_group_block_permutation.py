from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import facial_classifier_gui_app as classifier


def test_eight_paired_mice_use_all_256_exact_state_swaps() -> None:
    y = np.tile(np.array([0, 0, 1, 1], dtype=int), 8)
    groups = np.repeat(np.array([f"M{i:03d}" for i in range(8)]), 4)
    label_sets, metadata = classifier.build_permutation_label_sets(
        y,
        groups,
        n_permutations=100,
        rng=np.random.default_rng(42),
    )

    assert metadata["exact"] is True
    assert metadata["preserves_time_blocks"] is True
    assert metadata["n_groups"] == 8
    assert metadata["total_possible"] == 256
    assert metadata["n_evaluated"] == 256
    assert len({tuple(labels.tolist()) for labels in label_sets}) == 256


def test_each_mouse_is_kept_or_inverted_as_one_block() -> None:
    y = np.tile(np.array([0, 0, 0, 1, 1], dtype=int), 4)
    groups = np.repeat(np.array(["M1", "M2", "M3", "M4"]), 5)
    label_sets, _ = classifier.build_permutation_label_sets(
        y,
        groups,
        n_permutations=20,
        rng=np.random.default_rng(7),
    )

    for labels in label_sets:
        for group in np.unique(groups):
            original = y[groups == group]
            permuted = labels[groups == group]
            assert np.array_equal(permuted, original) or np.array_equal(
                permuted,
                1 - original,
            )


if __name__ == "__main__":
    test_eight_paired_mice_use_all_256_exact_state_swaps()
    test_each_mouse_is_kept_or_inverted_as_one_block()
    print("group-block permutation tests OK")
