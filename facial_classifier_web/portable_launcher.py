from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
import webbrowser
from pathlib import Path


APP_NAME = "DLC FacialLab"
APP_ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = APP_ROOT / ".faciallab"
STATE_PATH = STATE_DIR / "server.json"
CONFIG_PATH = APP_ROOT / "faciallab_config.json"


def notify(title: str, message: str, *, error: bool = False) -> None:
    if os.environ.get("FACIAL_APP_NO_DIALOG", "0") == "1":
        stream = sys.stderr if error else sys.stdout
        print(f"{title}: {message}", file=stream)
        return
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        if error:
            messagebox.showerror(title, message, parent=root)
        else:
            messagebox.showinfo(title, message, parent=root)
        root.destroy()
    except Exception:
        stream = sys.stderr if error else sys.stdout
        print(f"{title}: {message}", file=stream)


def load_config() -> dict[str, object]:
    if not CONFIG_PATH.exists():
        return {}
    try:
        value = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Invalid configuration file: {CONFIG_PATH}\n{exc}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"Configuration must be a JSON object: {CONFIG_PATH}")
    return value


def default_output_dir() -> Path:
    configured = os.environ.get("FACIAL_APP_OUTPUT_DIR", "").strip()
    if configured:
        return Path(configured).expanduser()
    config_value = str(load_config().get("output_dir", "")).strip()
    if config_value:
        return Path(os.path.expandvars(config_value)).expanduser()
    documents = Path.home() / "Documents"
    if not documents.exists():
        documents = Path.home()
    return documents / "DLC_FacialLab_Outputs"


def ensure_writable(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    probe = directory / f".write_test_{uuid.uuid4().hex}"
    try:
        probe.write_text("ok", encoding="utf-8")
    finally:
        probe.unlink(missing_ok=True)


def health(port: int, timeout: float = 1.5) -> dict[str, object] | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, ValueError, urllib.error.URLError):
        return None
    return payload if isinstance(payload, dict) else None


def port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex(("127.0.0.1", port)) != 0


def choose_port(preferred: int) -> tuple[int, dict[str, object] | None]:
    for port in range(preferred, preferred + 20):
        existing = health(port)
        if existing and existing.get("app") == APP_NAME:
            return port, existing
        if port_is_free(port):
            return port, None
    raise RuntimeError(f"No free local port was found between {preferred} and {preferred + 19}.")


def ensure_conda_unpacked() -> None:
    runtime = APP_ROOT / "runtime"
    unpacker = runtime / "Scripts" / "conda-unpack.exe"
    marker = runtime / ".faciallab_unpacked"
    if not unpacker.exists() or marker.exists():
        return
    try:
        running_from_runtime = runtime.resolve() in Path(sys.executable).resolve().parents
    except OSError:
        running_from_runtime = False
    if running_from_runtime:
        raise RuntimeError(
            "The bundled runtime has not been initialized. Close this window and run "
            "START_DLC_FacialLab.cmd; it performs the one-time setup before Python starts."
        )
    result = subprocess.run(
        [str(unpacker)],
        cwd=runtime,
        capture_output=True,
        text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode != 0:
        raise RuntimeError(
            "The bundled Python environment could not be relocated.\n"
            f"{result.stdout}\n{result.stderr}"
        )
    marker.write_text("ok", encoding="utf-8")


def open_site(port: int) -> None:
    webbrowser.open(f"http://127.0.0.1:{port}/?portable=1", new=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Start the local DLC FacialLab server.")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-browser", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        ensure_conda_unpacked()
        config = load_config()
        preferred_port = args.port or int(
            os.environ.get("FACIAL_APP_PORT", str(config.get("port", 8000)))
        )
        output_dir = (args.output_dir or default_output_dir()).resolve()
        ensure_writable(output_dir)
        port, existing = choose_port(preferred_port)

        if existing and existing.get("app") == APP_NAME:
            if not args.no_browser:
                open_site(port)
            return 0

        STATE_DIR.mkdir(parents=True, exist_ok=True)
        logs_dir = output_dir / "_server_logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        instance_id = uuid.uuid4().hex
        log_path = logs_dir / time.strftime("faciallab_%Y%m%d.log")
        env = os.environ.copy()
        env["FACIAL_APP_OUTPUT_DIR"] = str(output_dir)
        env["FACIAL_APP_INSTANCE_ID"] = instance_id
        env["FACIAL_APP_MAX_WORKERS"] = str(config.get("analysis_workers", 2))
        env.setdefault("PYTHONUTF8", "1")
        cache_root = Path(env.get("LOCALAPPDATA", tempfile.gettempdir())) / "DLC_FacialLab"
        numba_cache = Path(env.get("NUMBA_CACHE_DIR", "") or cache_root / "numba_cache")
        matplotlib_cache = Path(env.get("MPLCONFIGDIR", "") or cache_root / "matplotlib")
        numba_cache.mkdir(parents=True, exist_ok=True)
        matplotlib_cache.mkdir(parents=True, exist_ok=True)
        env["NUMBA_CACHE_DIR"] = str(numba_cache)
        env.setdefault("MPLCONFIGDIR", str(matplotlib_cache))
        command = [
            sys.executable,
            "-m",
            "uvicorn",
            "facial_classifier_web.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
        with log_path.open("a", encoding="utf-8") as log_file:
            process = subprocess.Popen(
                command,
                cwd=APP_ROOT,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                creationflags=creation_flags,
                close_fds=True,
            )

        state = {
            "app": APP_NAME,
            "pid": process.pid,
            "port": port,
            "instance_id": instance_id,
            "output_dir": str(output_dir),
            "log_path": str(log_path),
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")

        deadline = time.time() + 120
        while time.time() < deadline:
            if process.poll() is not None:
                break
            current = health(port)
            if current and current.get("instance_id") == instance_id:
                if not args.no_browser:
                    open_site(port)
                return 0
            time.sleep(0.5)

        tail = ""
        try:
            tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-25:])
        except Exception:
            pass
        raise RuntimeError(
            "The local analysis server did not become ready.\n"
            f"Log: {log_path}\n\n{tail}"
        )
    except Exception as exc:
        notify(APP_NAME, str(exc), error=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
