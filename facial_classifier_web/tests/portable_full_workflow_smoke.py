from __future__ import annotations

import argparse
import json
import mimetypes
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path


def multipart_body(
    fields: dict[str, str], files: list[tuple[str, Path]]
) -> tuple[bytes, str]:
    boundary = f"----DLCFacialLabSmoke{uuid.uuid4().hex}"
    chunks: list[bytes] = []

    def append_line(value: str = "") -> None:
        chunks.append(value.encode("utf-8") + b"\r\n")

    for name, value in fields.items():
        append_line(f"--{boundary}")
        append_line(f'Content-Disposition: form-data; name="{name}"')
        append_line()
        append_line(value)

    for field_name, path in files:
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        append_line(f"--{boundary}")
        append_line(
            f'Content-Disposition: form-data; name="{field_name}"; filename="{path.name}"'
        )
        append_line(f"Content-Type: {content_type}")
        append_line()
        chunks.append(path.read_bytes())
        chunks.append(b"\r\n")

    append_line(f"--{boundary}--")
    return b"".join(chunks), boundary


def request_json(
    url: str,
    *,
    method: str = "GET",
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
) -> dict[str, object]:
    request = urllib.request.Request(
        url,
        data=body,
        method=method,
        headers=headers or {},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc
    value = json.loads(payload)
    if not isinstance(value, dict):
        raise RuntimeError(f"Expected a JSON object from {url}, got {type(value).__name__}.")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Upload a real DLC+BORIS dataset and wait for a full pipeline result."
    )
    parser.add_argument("--server", default="http://127.0.0.1:8000")
    parser.add_argument("--boris", type=Path, required=True)
    parser.add_argument("--dlc", type=Path, action="append", required=True)
    parser.add_argument("--timeout-seconds", type=float, default=1200.0)
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    server = str(args.server).rstrip("/")
    boris = args.boris.resolve()
    dlc_paths = [path.resolve() for path in args.dlc]
    missing = [str(path) for path in [boris, *dlc_paths] if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing smoke-test inputs: " + ", ".join(missing))

    health = request_json(f"{server}/health", timeout=10)
    if health.get("status") != "ok" or health.get("app") != "DLC FacialLab":
        raise RuntimeError(f"Unexpected server health payload: {health}")

    fields = {
        "analysis_mode": "stroking",
        "baseline_seconds": "30",
        "feature_mode": "baseline_corrected",
        "statistics_unit": "video",
        "bin_seconds": "2",
        "pcutoff": "0.6",
        "balance_training_one_to_one": "true",
        "models": json.dumps(["Logistic Regression"]),
        "n_permutations": "8",
        "umap_n_neighbors": "10",
        "umap_min_dist": "0.1",
        "umap_view_mode": "both",
    }
    body, boundary = multipart_body(
        fields,
        [("boris_file", boris), *[("dlc_files", path) for path in dlc_paths]],
    )
    submitted = request_json(
        f"{server}/api/pipeline",
        method="POST",
        body=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        timeout=180,
    )
    task_id = str(submitted.get("task_id", "")).strip()
    if not task_id:
        raise RuntimeError(f"Pipeline submission did not return a task id: {submitted}")
    print(f"submitted task={task_id}", flush=True)

    deadline = time.monotonic() + float(args.timeout_seconds)
    last_update: tuple[object, object, object] | None = None
    while time.monotonic() < deadline:
        task = request_json(f"{server}/api/tasks/{task_id}", timeout=30)
        update = (task.get("status"), task.get("progress"), task.get("message"))
        if update != last_update:
            print(
                f"status={update[0]} progress={update[1]} message={update[2]}",
                flush=True,
            )
            last_update = update
        status = task.get("status")
        if status == "failed":
            raise RuntimeError(str(task.get("error") or task.get("message") or task))
        if status == "complete":
            result = task.get("result")
            if not isinstance(result, dict):
                raise RuntimeError("Completed pipeline did not contain a result object.")
            for required in ("workflow", "classifier", "umap"):
                if not isinstance(result.get(required), dict):
                    raise RuntimeError(f"Completed pipeline is missing result.{required}.")
            classifier = result["classifier"]
            workflow = result["workflow"]
            print(
                json.dumps(
                    {
                        "task_id": task_id,
                        "output_dir": result.get("output_dir"),
                        "n_dlc_files": workflow.get("n_dlc_files"),
                        "n_classifier_rows": workflow.get("n_classifier_rows"),
                        "best_model": classifier.get("best_model"),
                        "result_sections": sorted(result),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        time.sleep(float(args.poll_seconds))

    raise TimeoutError(f"Pipeline task {task_id} did not finish before the smoke-test timeout.")


if __name__ == "__main__":
    raise SystemExit(main())
