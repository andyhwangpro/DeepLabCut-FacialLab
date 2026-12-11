from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

from facial_classifier_web.cross_stimulus_analysis import (
    run_cross_stimulus_analysis,
)


def refresh(task_dir: Path) -> dict:
    result_path = task_dir / "result.json"
    if not result_path.exists():
        raise FileNotFoundError(f"Missing cross-stimulus result: {result_path}")
    previous = json.loads(result_path.read_text(encoding="utf-8"))
    raw = previous.get("raw_input_workflow") or {}
    output_dir = task_dir / "03_cross_stimulus_outputs"
    music_csv = Path(
        raw.get("music_parameter_csv")
        or task_dir
        / "01_music_preprocessing"
        / "binned_features_baseline_corrected.csv"
    )
    stroking_csv = Path(
        raw.get("stroking_parameter_csv")
        or task_dir
        / "02_stroking_preprocessing"
        / "binned_features_baseline_corrected.csv"
    )
    refreshed = run_cross_stimulus_analysis(
        music_csv,
        stroking_csv,
        output_dir,
        inference_unit=str(previous.get("inference_unit", "mouse")),
        n_permutations=int(previous.get("n_permutations", 500)),
    )
    for key in (
        "interpretation_guardrail",
        "raw_input_workflow",
        "output_dir",
        "download_url",
    ):
        if key in previous:
            refreshed[key] = previous[key]
    encoded = json.dumps(refreshed, indent=2, ensure_ascii=False)
    result_path.write_text(encoded, encoding="utf-8")
    (output_dir / "cross_stimulus_summary.json").write_text(
        encoded, encoding="utf-8"
    )
    return refreshed


def refresh_zip(task_dir: Path) -> Path:
    zip_path = task_dir.with_suffix(".zip")
    temporary_zip = zip_path.with_suffix(".zip.refreshing")
    temporary_zip.unlink(missing_ok=True)
    with zipfile.ZipFile(
        temporary_zip, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for path in task_dir.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(task_dir))
    temporary_zip.replace(zip_path)
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Refresh cross-stimulus figures from saved parameter tables."
    )
    parser.add_argument("task_dir", type=Path)
    parser.add_argument(
        "--refresh-zip",
        action="store_true",
        help="Atomically rebuild the task download ZIP after refreshing figures.",
    )
    args = parser.parse_args()
    task_dir = args.task_dir.resolve()
    result = refresh(task_dir)
    zip_path = refresh_zip(task_dir) if args.refresh_zip else None
    print(
        json.dumps(
            {
                "category_counts": result["category_counts"],
                "n_comparable_features": result["n_comparable_features"],
                "n_not_comparable_features": result["n_not_comparable_features"],
                "zip_path": str(zip_path) if zip_path is not None else None,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
