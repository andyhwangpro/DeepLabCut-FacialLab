from __future__ import annotations

import pandas as pd

from facial_classifier_web.app import ctrl_holdout_independence_report


def main() -> None:
    training = pd.DataFrame(
        {
            "mouse_id": ["M01", "M02", "M02"],
            "video_id": ["M01_T01", "M02_T01", "M02_T02"],
        }
    )
    holdout = pd.DataFrame(
        {
            "mouse_id": ["M03", "M04"],
            "video_id": ["M03_T01", "M04_T01"],
        }
    )
    report = ctrl_holdout_independence_report(training, holdout)
    assert report["passed"] is True
    assert report["n_train_mice"] == 2
    assert report["n_test_mice"] == 2
    assert report["n_overlapping_mice"] == 0

    overlapping = pd.DataFrame(
        {
            "mouse_id": ["M02", "M05"],
            "video_id": ["M02_T03", "M05_T01"],
        }
    )
    try:
        ctrl_holdout_independence_report(training, overlapping)
    except ValueError as exc:
        assert "overlap" in str(exc).lower()
        assert "m02" in str(exc).lower()
    else:
        raise AssertionError("Overlapping CTRL mice must be rejected.")

    # Video/trial-level validation permits the same mouse in train and test,
    # but the complete held-out video itself must be new.
    trial_report = ctrl_holdout_independence_report(
        training,
        overlapping,
        independence_unit="video",
    )
    assert trial_report["passed"] is True
    assert trial_report["n_overlapping_mice"] == 1
    assert trial_report["validation_scope"] == "held-out trials from known mice"

    repeated_video = pd.DataFrame(
        {"mouse_id": ["M02"], "video_id": ["M02_T01"]}
    )
    try:
        ctrl_holdout_independence_report(
            training,
            repeated_video,
            independence_unit="video",
        )
    except ValueError as exc:
        assert "videos/trials overlap" in str(exc).lower()
        assert "m02_t01" in str(exc).lower()
    else:
        raise AssertionError("Overlapping CTRL videos must be rejected.")

    print("CTRL holdout independence test OK")


if __name__ == "__main__":
    main()
