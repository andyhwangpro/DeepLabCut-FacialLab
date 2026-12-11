from __future__ import annotations

import base64
import io
import json
import math
import textwrap
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt


plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
    }
)

META_COLUMNS = {
    "video_id", "mouse_id", "trial_id", "behavior", "label", "bin_start_s",
    "bin_stop_s", "behavior_event_id", "behavior_event_index", "event_start_s",
    "event_stop_s", "time_from_event_onset_s", "event_progress", "valid_fraction",
    "n_frames", "n_valid_frames",
}
RNG_SEED = 20260727


def _fig_to_base64(fig: plt.Figure, path: Path) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=220, bbox_inches="tight")
    path.write_bytes(buffer.getvalue())
    fig.savefig(path.with_suffix(".svg"), format="svg", bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), format="pdf", bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _normalize_behavior(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower()


def _response_label(table: pd.DataFrame, preferred: list[str]) -> str:
    observed = set(_normalize_behavior(table["behavior"]).dropna())
    for label in preferred:
        if label in observed:
            return label
    nonbaseline = sorted(observed.difference({"baseline", "nan", ""}))
    if len(nonbaseline) == 1:
        return nonbaseline[0]
    raise ValueError(
        f"Could not determine one response label. Observed behaviors: {sorted(observed)}"
    )


def _feature_columns(table: pd.DataFrame) -> list[str]:
    baseline_corrected = [
        column
        for column in table.columns
        if column.endswith("_bc") and pd.api.types.is_numeric_dtype(table[column])
    ]
    if baseline_corrected:
        return baseline_corrected
    return [
        column
        for column in table.columns
        if column not in META_COLUMNS
        and pd.api.types.is_numeric_dtype(table[column])
        and (column.endswith("_mean") or column.endswith("_std") or column.endswith("_z"))
    ]


def _prepare_table(
    table: pd.DataFrame,
    response_label: str,
    common_features: list[str],
) -> pd.DataFrame:
    required = {"video_id", "behavior"}
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"Parameter table is missing columns: {sorted(missing)}")
    work = table.copy()
    work["behavior"] = _normalize_behavior(work["behavior"])
    work = work.loc[work["behavior"].isin({"baseline", response_label})].copy()
    if work.empty:
        raise ValueError(f"No baseline/{response_label} rows were found.")
    if "mouse_id" not in work.columns:
        work["mouse_id"] = work["video_id"].astype(str)
    work["analysis_state"] = np.where(
        work["behavior"].eq("baseline"), "baseline", "response"
    )
    for feature in common_features:
        work[feature] = pd.to_numeric(work[feature], errors="coerce")
    return work


def _video_state_and_delta(
    table: pd.DataFrame,
    features: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    state = (
        table.groupby(["mouse_id", "video_id", "analysis_state"], as_index=False)[features]
        .mean()
    )
    counts = state.groupby("video_id")["analysis_state"].nunique()
    valid_videos = set(counts[counts.eq(2)].index.astype(str))
    state = state.loc[state["video_id"].astype(str).isin(valid_videos)].copy()
    if state.empty:
        raise ValueError("No video contained both baseline and response windows.")
    baseline = state.loc[state["analysis_state"].eq("baseline")].set_index(
        ["mouse_id", "video_id"]
    )[features]
    response = state.loc[state["analysis_state"].eq("response")].set_index(
        ["mouse_id", "video_id"]
    )[features]
    common_index = baseline.index.intersection(response.index)
    delta = response.loc[common_index] - baseline.loc[common_index]
    delta = delta.reset_index()
    return state, delta


def _aggregate_unit(delta: pd.DataFrame, features: list[str], unit: str) -> pd.DataFrame:
    if unit == "mouse":
        return delta.groupby("mouse_id", as_index=False)[features].mean()
    return delta[["mouse_id", "video_id", *features]].copy()


def _signflip_p(values: np.ndarray, n_permutations: int, rng: np.random.Generator) -> float:
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return np.nan
    observed = abs(float(np.mean(values)))
    total_exact = 2 ** len(values)
    if total_exact <= max(2, n_permutations):
        signs = np.array(
            [[1.0 if (mask >> index) & 1 else -1.0 for index in range(len(values))]
             for mask in range(total_exact)],
            dtype=float,
        )
    else:
        signs = rng.choice([-1.0, 1.0], size=(max(1, n_permutations), len(values)))
    null = np.abs(np.mean(signs * values[None, :], axis=1))
    return float((np.sum(null >= observed) + 1) / (len(null) + 1))


def _label_permutation_p(
    first: np.ndarray,
    second: np.ndarray,
    n_permutations: int,
    rng: np.random.Generator,
) -> float:
    first = first[np.isfinite(first)]
    second = second[np.isfinite(second)]
    if len(first) < 2 or len(second) < 2:
        return np.nan
    observed = abs(float(np.mean(first) - np.mean(second)))
    combined = np.r_[first, second]
    n_first = len(first)
    null = np.empty(max(1, n_permutations), dtype=float)
    for index in range(len(null)):
        shuffled = rng.permutation(combined)
        null[index] = abs(float(np.mean(shuffled[:n_first]) - np.mean(shuffled[n_first:])))
    return float((np.sum(null >= observed) + 1) / (len(null) + 1))


def _sem(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    return float(np.std(values, ddof=1) / math.sqrt(len(values))) if len(values) >= 2 else np.nan


def _safe_auc(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    return (
        float(roc_auc_score(y_true, probabilities))
        if len(np.unique(y_true)) == 2
        else np.nan
    )


def _cross_decode_direction(
    train_state: pd.DataFrame,
    test_state: pd.DataFrame,
    features: list[str],
    n_permutations: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    train = train_state.dropna(subset=["analysis_state"]).copy()
    test = test_state.dropna(subset=["analysis_state"]).copy()
    y_train = train["analysis_state"].eq("response").astype(int).to_numpy()
    y_test = test["analysis_state"].eq("response").astype(int).to_numpy()
    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=5000,
                    random_state=RNG_SEED,
                ),
            ),
        ]
    )
    x_train = train[features].to_numpy(dtype=float)
    x_test = test[features].to_numpy(dtype=float)
    model.fit(x_train, y_train)
    probability = model.predict_proba(x_test)[:, 1]
    observed = float(balanced_accuracy_score(y_test, probability >= 0.5))
    auc = _safe_auc(y_test, probability)

    train_video = train["video_id"].astype(str).to_numpy()
    test_video = test["video_id"].astype(str).to_numpy()
    null = np.empty(max(1, n_permutations), dtype=float)
    for permutation in range(len(null)):
        perm_train = y_train.copy()
        perm_test = y_test.copy()
        for video_id in np.unique(train_video):
            indices = np.flatnonzero(train_video == video_id)
            if rng.random() < 0.5:
                perm_train[indices] = 1 - perm_train[indices]
        for video_id in np.unique(test_video):
            indices = np.flatnonzero(test_video == video_id)
            if rng.random() < 0.5:
                perm_test[indices] = 1 - perm_test[indices]
        null_model = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=RNG_SEED,
                    ),
                ),
            ]
        )
        null_model.fit(x_train, perm_train)
        null_probability = null_model.predict_proba(x_test)[:, 1]
        null[permutation] = balanced_accuracy_score(
            perm_test, null_probability >= 0.5
        )
    p_value = float((np.sum(null >= observed) + 1) / (len(null) + 1))
    return {
        "balanced_accuracy": observed,
        "roc_auc": auc,
        "permutation_p": p_value,
        "null_balanced_accuracy": null,
        "n_train_videos": int(train["video_id"].nunique()),
        "n_test_videos": int(test["video_id"].nunique()),
    }


FEATURE_CATEGORY_ORDER = [
    "shared_same_direction",
    "shared_direction_different_magnitude",
    "music_enriched",
    "stroking_enriched",
    "different",
    "inconclusive",
    "not_comparable",
]
FEATURE_CATEGORY_COLORS = {
    "shared_same_direction": "#6d28d9",
    "shared_direction_different_magnitude": "#a855f7",
    "music_enriched": "#2563eb",
    "stroking_enriched": "#dc2626",
    "different": "#d97706",
    "inconclusive": "#94a3b8",
    "not_comparable": "#475569",
}
FEATURE_CATEGORY_LABELS = {
    "shared_same_direction": "Shared, same direction",
    "shared_direction_different_magnitude": "Shared, magnitude differs",
    "music_enriched": "Music-enriched",
    "stroking_enriched": "Stroking-enriched",
    "different": "Different",
    "inconclusive": "Inconclusive",
    "not_comparable": "Not comparable",
}


def _clean_feature_name(value: Any) -> str:
    name = str(value)
    for suffix in ("_bc", "_z"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name


def _feature_plot(statistics: pd.DataFrame, path: Path) -> str:
    comparable = statistics.loc[statistics["comparable"].astype(bool)].copy()
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    for category in FEATURE_CATEGORY_ORDER:
        sub = comparable.loc[comparable["classification"].eq(category)]
        if sub.empty:
            continue
        ax.errorbar(
            sub["music_standardized_delta"],
            sub["stroking_standardized_delta"],
            xerr=sub["music_standardized_sem"],
            yerr=sub["stroking_standardized_sem"],
            fmt="o",
            markersize=5.2,
            color=FEATURE_CATEGORY_COLORS[category],
            ecolor=FEATURE_CATEGORY_COLORS[category],
            alpha=0.82,
            capsize=2,
            linewidth=0.8,
            label=f"{FEATURE_CATEGORY_LABELS[category]} (n={len(sub)})",
        )
    standardized = comparable[
        ["music_standardized_delta", "stroking_standardized_delta"]
    ].to_numpy(dtype=float)
    limits = np.nanmax(np.abs(standardized)) if standardized.size else np.nan
    limits = float(limits * 1.15) if np.isfinite(limits) and limits > 0 else 1.0
    ax.plot([-limits, limits], [-limits, limits], linestyle="--", color="#64748b", linewidth=1)
    ax.axhline(0, color="#cbd5e1", linewidth=0.8)
    ax.axvline(0, color="#cbd5e1", linewidth=0.8)
    ax.set_xlim(-limits, limits)
    ax.set_ylim(-limits, limits)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Music standardized change (response − baseline)")
    ax.set_ylabel("Stroking standardized change (response − baseline)")
    ax.set_title("Cross-stimulus effect map")
    ax.legend(fontsize=6.7, loc="best")
    fig.tight_layout()
    return _fig_to_base64(fig, path)


def _category_overview_plot(statistics: pd.DataFrame, path: Path) -> str:
    counts = (
        statistics["classification"]
        .value_counts()
        .reindex(FEATURE_CATEGORY_ORDER, fill_value=0)
    )
    fig = plt.figure(figsize=(11.2, 5.2))
    grid = fig.add_gridspec(1, 2, width_ratios=[0.92, 1.45], wspace=0.34)
    ax = fig.add_subplot(grid[0, 0])
    categories = list(reversed(FEATURE_CATEGORY_ORDER))
    values = [int(counts[category]) for category in categories]
    colors = [FEATURE_CATEGORY_COLORS[category] for category in categories]
    labels = [FEATURE_CATEGORY_LABELS[category] for category in categories]
    bars = ax.barh(labels, values, color=colors, height=0.66)
    maximum = max(values + [1])
    for bar, value in zip(bars, values):
        ax.text(
            value + maximum * 0.025,
            bar.get_y() + bar.get_height() / 2,
            str(value),
            va="center",
            fontsize=8,
            fontweight="bold",
        )
    ax.set_xlim(0, maximum * 1.2)
    ax.set_xlabel("Number of facial parameters")
    ax.set_title("a  Classification counts", loc="left", fontweight="bold")
    ax.grid(axis="x", color="#e2e8f0", linewidth=0.6)
    ax.set_axisbelow(True)

    roster_ax = fig.add_subplot(grid[0, 1])
    roster_ax.axis("off")
    roster_ax.set_title(
        "b  Parameters with evidence for a stimulus difference",
        loc="left",
        fontweight="bold",
    )
    signal_categories = [
        category
        for category in FEATURE_CATEGORY_ORDER
        if category not in {"inconclusive", "not_comparable"}
        and int(counts[category]) > 0
    ]
    y = 0.91
    if not signal_categories:
        roster_ax.text(
            0,
            y,
            "No parameter reached the unadjusted between-stimulus threshold.",
            va="top",
            fontsize=9,
        )
    for category in signal_categories:
        sub = statistics.loc[statistics["classification"].eq(category)]
        names = [_clean_feature_name(value) for value in sub["feature"]]
        roster_ax.text(
            0,
            y,
            f"{FEATURE_CATEGORY_LABELS[category]} (n={len(names)})",
            color=FEATURE_CATEGORY_COLORS[category],
            fontweight="bold",
            va="top",
            fontsize=9,
        )
        y -= 0.065
        wrapped = textwrap.wrap("  •  ".join(names), width=72)
        for line in wrapped:
            roster_ax.text(0, y, line, color="#1f2937", va="top", fontsize=7.5)
            y -= 0.052
        y -= 0.025
    n_not_comparable = int(counts["not_comparable"])
    if n_not_comparable:
        missing_names = [
            _clean_feature_name(value)
            for value in statistics.loc[
                statistics["classification"].eq("not_comparable"), "feature"
            ]
        ]
        roster_ax.text(
            0,
            max(0.02, y),
            f"Not comparable (n={n_not_comparable}): "
            + ", ".join(missing_names),
            color=FEATURE_CATEGORY_COLORS["not_comparable"],
            va="bottom",
            fontsize=7,
            wrap=True,
        )
    fig.suptitle(
        "Music vs Stroking CTRL facial-change comparison",
        x=0.5,
        y=1.01,
        fontsize=12,
        fontweight="bold",
    )
    return _fig_to_base64(fig, path)


def _feature_detail_plot(statistics: pd.DataFrame, path: Path) -> str:
    order_lookup = {category: index for index, category in enumerate(FEATURE_CATEGORY_ORDER)}
    work = statistics.copy()
    work["_category_order"] = work["classification"].map(order_lookup).fillna(99)
    work["_difference_size"] = np.abs(
        pd.to_numeric(work["music_standardized_delta"], errors="coerce")
        - pd.to_numeric(work["stroking_standardized_delta"], errors="coerce")
    )
    work = work.sort_values(
        ["_category_order", "_difference_size", "between_stimulus_p", "feature"],
        ascending=[True, False, True, True],
        na_position="last",
    ).reset_index(drop=True)
    n_features = len(work)
    fig_height = max(7.0, 0.31 * n_features + 2.0)
    fig, ax = plt.subplots(figsize=(10.4, fig_height))
    y = np.arange(n_features)
    music = pd.to_numeric(work["music_standardized_delta"], errors="coerce").to_numpy()
    stroking = pd.to_numeric(work["stroking_standardized_delta"], errors="coerce").to_numpy()
    music_sem = pd.to_numeric(work["music_standardized_sem"], errors="coerce").to_numpy()
    stroking_sem = pd.to_numeric(work["stroking_standardized_sem"], errors="coerce").to_numpy()

    for index, row in work.iterrows():
        color = FEATURE_CATEGORY_COLORS.get(row["classification"], "#94a3b8")
        ax.axhspan(index - 0.46, index + 0.46, color=color, alpha=0.075, linewidth=0)
        if np.isfinite(music[index]) and np.isfinite(stroking[index]):
            ax.plot(
                [music[index], stroking[index]],
                [index, index],
                color="#cbd5e1",
                linewidth=1.0,
                zorder=1,
            )
    ax.errorbar(
        music,
        y,
        xerr=music_sem,
        fmt="o",
        color="#2563eb",
        ecolor="#93c5fd",
        markersize=4.8,
        capsize=2,
        linewidth=0.8,
        label="Music CTRL",
        zorder=3,
    )
    ax.errorbar(
        stroking,
        y,
        xerr=stroking_sem,
        fmt="s",
        color="#dc2626",
        ecolor="#fca5a5",
        markersize=4.5,
        capsize=2,
        linewidth=0.8,
        label="Stroking CTRL",
        zorder=3,
    )
    ax.axvline(0, color="#64748b", linestyle=":", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels([_clean_feature_name(value) for value in work["feature"]], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Standardized response − baseline change (pooled-SD units)")
    ax.set_title(
        f"All {n_features} facial parameters shown once",
        loc="left",
        fontweight="bold",
    )
    ax.legend(loc="upper right", ncol=2)
    ax.grid(axis="x", color="#e2e8f0", linewidth=0.55)
    ax.set_axisbelow(True)
    comparable_values = np.concatenate(
        [music[np.isfinite(music)], stroking[np.isfinite(stroking)]]
    )
    if comparable_values.size:
        x_min, x_max = np.nanmin(comparable_values), np.nanmax(comparable_values)
        span = max(x_max - x_min, 1.0)
        ax.set_xlim(x_min - span * 0.12, x_max + span * 0.28)
        label_x = x_max + span * 0.06
        for index, row in work.iterrows():
            category = str(row["classification"])
            p_value = pd.to_numeric(row["between_stimulus_p"], errors="coerce")
            if category == "not_comparable":
                annotation = "Not comparable; missing in one dataset"
            else:
                p_text = f"p={p_value:.3g}" if np.isfinite(p_value) else "p=n/a"
                annotation = (
                    f"{FEATURE_CATEGORY_LABELS.get(category, category)}; {p_text}"
                )
            ax.text(
                label_x,
                index,
                annotation,
                va="center",
                fontsize=6.4,
                color=FEATURE_CATEGORY_COLORS.get(category, "#64748b"),
            )
    fig.tight_layout()
    return _fig_to_base64(fig, path)


def _cross_decode_plot(
    directions: list[tuple[str, dict[str, Any]]],
    path: Path,
) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
    for ax, (title, result) in zip(axes, directions):
        null = np.asarray(result["null_balanced_accuracy"], dtype=float)
        ax.hist(null, bins=20, color="#cbd5e1", edgecolor="white")
        ax.axvline(
            result["balanced_accuracy"],
            color="#dc2626",
            linewidth=2.2,
            label=f"observed={result['balanced_accuracy']:.3f}",
        )
        ax.axvline(0.5, color="#111827", linestyle=":", linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("Balanced accuracy")
        ax.text(
            0.03,
            0.95,
            f"AUC={result['roc_auc']:.3f}\np={result['permutation_p']:.3g}",
            transform=ax.transAxes,
            va="top",
            fontsize=8,
        )
        ax.legend(frameon=False, fontsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Blocked-permutation count")
    fig.suptitle("Bidirectional cross-stimulus decoding of baseline vs response")
    fig.tight_layout()
    return _fig_to_base64(fig, path)


def _pca_plot(
    music_state: pd.DataFrame,
    stroking_state: pd.DataFrame,
    features: list[str],
    path: Path,
) -> str:
    music = music_state.copy()
    music["stimulus"] = "Music"
    stroking = stroking_state.copy()
    stroking["stimulus"] = "Stroking"
    pooled = pd.concat([music, stroking], ignore_index=True)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x = scaler.fit_transform(imputer.fit_transform(pooled[features]))
    embedding = PCA(n_components=2, random_state=RNG_SEED).fit_transform(x)
    pooled["PC1"] = embedding[:, 0]
    pooled["PC2"] = embedding[:, 1]
    colors = {"Music": "#2563eb", "Stroking": "#dc2626"}
    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    for stimulus in ["Music", "Stroking"]:
        sub = pooled.loc[pooled["stimulus"].eq(stimulus)]
        for _, video in sub.groupby("video_id"):
            ordered = video.set_index("analysis_state")
            if {"baseline", "response"}.issubset(ordered.index):
                baseline = ordered.loc["baseline"]
                response = ordered.loc["response"]
                ax.plot(
                    [baseline["PC1"], response["PC1"]],
                    [baseline["PC2"], response["PC2"]],
                    color=colors[stimulus],
                    alpha=0.16,
                    linewidth=0.8,
                )
        centers = sub.groupby("analysis_state")[["PC1", "PC2"]].mean()
        if {"baseline", "response"}.issubset(centers.index):
            start = centers.loc["baseline"].to_numpy(dtype=float)
            end = centers.loc["response"].to_numpy(dtype=float)
            ax.annotate(
                "",
                xy=end,
                xytext=start,
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=colors[stimulus],
                    linewidth=3,
                    mutation_scale=14,
                ),
            )
            ax.scatter(
                [start[0], end[0]],
                [start[1], end[1]],
                color=colors[stimulus],
                s=[45, 70],
                edgecolor="white",
                linewidth=0.7,
                label=f"{stimulus}: baseline → response",
                zorder=3,
            )
    ax.axhline(0, color="#e2e8f0", linewidth=0.8)
    ax.axvline(0, color="#e2e8f0", linewidth=0.8)
    ax.set_xlabel("PCA 1 (pooled standardized parameters)")
    ax.set_ylabel("PCA 2")
    ax.set_title("Common coordinate map of facial-state change")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _fig_to_base64(fig, path)


def run_cross_stimulus_analysis(
    music_csv: Path,
    stroking_csv: Path,
    output_dir: Path,
    inference_unit: str = "mouse",
    n_permutations: int = 2000,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if inference_unit not in {"mouse", "video"}:
        raise ValueError("inference_unit must be mouse or video.")
    if n_permutations < 100 or n_permutations > 10000:
        raise ValueError("n_permutations must be between 100 and 10000.")
    music_raw = pd.read_csv(music_csv, low_memory=False)
    stroking_raw = pd.read_csv(stroking_csv, low_memory=False)
    if "behavior" not in music_raw or "behavior" not in stroking_raw:
        raise ValueError("Both parameter tables must contain a behavior column.")
    music_response = _response_label(music_raw, ["music"])
    stroking_response = _response_label(
        stroking_raw, ["pleasure", "immobility", "immobile", "stroking"]
    )
    music_features = _feature_columns(music_raw)
    stroking_features = _feature_columns(stroking_raw)
    common_features = sorted(set(music_features).intersection(stroking_features))
    if len(common_features) < 2:
        raise ValueError(
            "The two tables have fewer than two compatible facial features. "
            "Use outputs generated with the same DLC parameter definition and feature mode."
        )

    music = _prepare_table(music_raw, music_response, common_features)
    stroking = _prepare_table(stroking_raw, stroking_response, common_features)
    music_state, music_delta = _video_state_and_delta(music, common_features)
    stroking_state, stroking_delta = _video_state_and_delta(stroking, common_features)
    music_unit = _aggregate_unit(music_delta, common_features, inference_unit)
    stroking_unit = _aggregate_unit(stroking_delta, common_features, inference_unit)

    rng = np.random.default_rng(RNG_SEED)
    rows: list[dict[str, Any]] = []
    for feature in common_features:
        music_values = pd.to_numeric(music_unit[feature], errors="coerce").to_numpy(dtype=float)
        stroking_values = pd.to_numeric(stroking_unit[feature], errors="coerce").to_numpy(dtype=float)
        music_valid = music_values[np.isfinite(music_values)]
        stroking_valid = stroking_values[np.isfinite(stroking_values)]
        comparable = bool(len(music_valid) >= 2 and len(stroking_valid) >= 2)
        music_mean = float(np.mean(music_valid)) if len(music_valid) else np.nan
        stroking_mean = (
            float(np.mean(stroking_valid)) if len(stroking_valid) else np.nan
        )
        music_p = _signflip_p(music_values, n_permutations, rng) if comparable else np.nan
        stroking_p = _signflip_p(stroking_values, n_permutations, rng) if comparable else np.nan
        difference_p = (
            _label_permutation_p(
                music_values, stroking_values, n_permutations, rng
            )
            if comparable
            else np.nan
        )
        pooled_values = np.concatenate([music_valid, stroking_valid])
        pooled_sd = (
            float(np.std(pooled_values, ddof=1))
            if comparable and len(pooled_values) >= 2
            else np.nan
        )
        if not np.isfinite(pooled_sd) or pooled_sd <= 0:
            pooled_sd = np.nan
        music_standardized = music_mean / pooled_sd if np.isfinite(pooled_sd) else np.nan
        stroking_standardized = (
            stroking_mean / pooled_sd if np.isfinite(pooled_sd) else np.nan
        )
        same_direction = bool(
            np.sign(music_mean) == np.sign(stroking_mean)
            and not np.isclose(music_mean, 0)
            and not np.isclose(stroking_mean, 0)
        )
        music_sig = bool(np.isfinite(music_p) and music_p < 0.05)
        stroking_sig = bool(np.isfinite(stroking_p) and stroking_p < 0.05)
        difference_sig = bool(np.isfinite(difference_p) and difference_p < 0.05)
        if not comparable:
            classification = "not_comparable"
        elif music_sig and stroking_sig and same_direction:
            classification = (
                "shared_direction_different_magnitude"
                if difference_sig
                else "shared_same_direction"
            )
        elif difference_sig and music_sig and not stroking_sig:
            classification = "music_enriched"
        elif difference_sig and stroking_sig and not music_sig:
            classification = "stroking_enriched"
        elif difference_sig:
            classification = "different"
        else:
            classification = "inconclusive"
        rows.append(
            {
                "feature": feature,
                "comparable": comparable,
                "music_n": int(len(music_valid)),
                "stroking_n": int(len(stroking_valid)),
                "music_mean_delta": music_mean,
                "music_sem": _sem(music_values),
                "music_standardized_delta": music_standardized,
                "music_standardized_sem": (
                    _sem(music_values) / pooled_sd if np.isfinite(pooled_sd) else np.nan
                ),
                "music_p_vs_zero": music_p,
                "stroking_mean_delta": stroking_mean,
                "stroking_sem": _sem(stroking_values),
                "stroking_standardized_delta": stroking_standardized,
                "stroking_standardized_sem": (
                    _sem(stroking_values) / pooled_sd if np.isfinite(pooled_sd) else np.nan
                ),
                "stroking_p_vs_zero": stroking_p,
                "music_minus_stroking": music_mean - stroking_mean,
                "between_stimulus_p": difference_p,
                "same_direction": same_direction,
                "classification": classification,
            }
        )
    statistics = pd.DataFrame(rows).sort_values(
        ["classification", "between_stimulus_p", "feature"]
    )
    statistics_path = output_dir / "cross_stimulus_feature_statistics.csv"
    statistics.to_csv(statistics_path, index=False, encoding="utf-8-sig")

    effect_music = statistics["music_mean_delta"].to_numpy(dtype=float)
    effect_stroking = statistics["stroking_mean_delta"].to_numpy(dtype=float)
    valid = (
        statistics["comparable"].to_numpy(dtype=bool)
        & np.isfinite(effect_music)
        & np.isfinite(effect_stroking)
    )
    spearman_r, spearman_p = spearmanr(effect_music[valid], effect_stroking[valid])
    denominator = np.linalg.norm(effect_music[valid]) * np.linalg.norm(effect_stroking[valid])
    cosine_similarity = (
        float(np.dot(effect_music[valid], effect_stroking[valid]) / denominator)
        if denominator > 0
        else np.nan
    )

    comparable_features = statistics.loc[statistics["comparable"], "feature"].tolist()
    if len(comparable_features) < 2:
        raise ValueError(
            "Fewer than two facial parameters contain usable values in both stimuli."
        )
    music_to_stroking = _cross_decode_direction(
        music_state, stroking_state, comparable_features, n_permutations, rng
    )
    stroking_to_music = _cross_decode_direction(
        stroking_state, music_state, comparable_features, n_permutations, rng
    )
    category_plot = _category_overview_plot(
        statistics, output_dir / "feature_classification_overview.png"
    )
    feature_plot = _feature_plot(
        statistics, output_dir / "standardized_cross_stimulus_effect_map.png"
    )
    feature_detail_plot = _feature_detail_plot(
        statistics, output_dir / "all_feature_effect_details.png"
    )
    cross_decode_plot = _cross_decode_plot(
        [
            ("Train Music → test Stroking", music_to_stroking),
            ("Train Stroking → test Music", stroking_to_music),
        ],
        output_dir / "bidirectional_cross_stimulus_decoding.png",
    )
    pca_plot = _pca_plot(
        music_state,
        stroking_state,
        comparable_features,
        output_dir / "pooled_pca_state_change.png",
    )

    category_counts = statistics["classification"].value_counts().to_dict()
    result = {
        "music_response_label": music_response,
        "stroking_response_label": stroking_response,
        "interpretation_guardrail": (
            "Music onset-to-video-end is treated as a music-associated response period. "
            "It is not assumed to be pleasure unless an independent pleasure annotation or "
            "cross-stimulus generalization supports that interpretation."
        ),
        "inference_unit": inference_unit,
        "n_permutations": int(n_permutations),
        "n_features": int(len(common_features)),
        "n_comparable_features": int(len(comparable_features)),
        "n_not_comparable_features": int(len(common_features) - len(comparable_features)),
        "n_music_videos": int(music_delta["video_id"].nunique()),
        "n_music_mice": int(music_delta["mouse_id"].nunique()),
        "n_stroking_videos": int(stroking_delta["video_id"].nunique()),
        "n_stroking_mice": int(stroking_delta["mouse_id"].nunique()),
        "representation_similarity": {
            "spearman_r": float(spearman_r),
            "spearman_p": float(spearman_p),
            "cosine_similarity": cosine_similarity,
            "interpretation": (
                "Similarity of the full baseline-to-response facial change vectors; "
                "positive values indicate shared direction across parameters."
            ),
        },
        "category_counts": {str(key): int(value) for key, value in category_counts.items()},
        "n_same_direction_descriptive": int(statistics["same_direction"].sum()),
        "classification_note": (
            "Unadjusted exploratory p values are reported. 'Inconclusive' is not evidence "
            "of equivalence; shared_same_direction requires both within-stimulus effects "
            "to reach p<0.05 in the same direction. 'Not comparable' means that one "
            "stimulus dataset did not contain at least two usable independent-unit values "
            "for that parameter."
        ),
        "feature_statistics": json.loads(statistics.to_json(orient="records")),
        "feature_statistics_csv": str(statistics_path),
        "category_plot": category_plot,
        "feature_plot": feature_plot,
        "feature_detail_plot": feature_detail_plot,
        "cross_decoding": {
            "music_to_stroking": {
                key: value
                for key, value in music_to_stroking.items()
                if key != "null_balanced_accuracy"
            },
            "stroking_to_music": {
                key: value
                for key, value in stroking_to_music.items()
                if key != "null_balanced_accuracy"
            },
            "plot": cross_decode_plot,
            "method": (
            "Each video contributes one baseline and one response vector. "
            "A balanced logistic model is trained in one stimulus and evaluated in "
            "the other; permutation swaps baseline/response labels within videos. "
            "Only parameters with usable measurements in both stimuli are decoded."
            ),
        },
        "pca_plot": pca_plot,
        "method_summary": (
            "Per-video baseline-to-response changes are aggregated to the selected "
            "independent unit; within-stimulus sign-flip and between-stimulus label "
            "permutations are run without FDR correction. Plotting-standardized effects "
            "divide both stimulus means by the same feature-specific pooled SD; raw "
            "baseline-corrected effects and p values remain in the CSV."
        ),
    }
    (output_dir / "cross_stimulus_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return result
