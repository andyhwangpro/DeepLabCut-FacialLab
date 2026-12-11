from __future__ import annotations

import json
import os
import signal
import sys
import time
import urllib.request
from pathlib import Path


APP_NAME = "DLC FacialLab"
APP_ROOT = Path(__file__).resolve().parent.parent
STATE_PATH = APP_ROOT / ".faciallab" / "server.json"


def notify(message: str, *, error: bool = False) -> None:
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        if error:
            messagebox.showerror(APP_NAME, message, parent=root)
        else:
            messagebox.showinfo(APP_NAME, message, parent=root)
        root.destroy()
    except Exception:
        print(message, file=sys.stderr if error else sys.stdout)


def health(port: int) -> dict[str, object] | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.5) as response:
            value = json.loads(response.read().decode("utf-8"))
    except Exception:
        return None
    return value if isinstance(value, dict) else None


def main() -> int:
    quiet = "--quiet" in sys.argv[1:]

    def report(message: str, *, error: bool = False) -> None:
        if not quiet:
            notify(message, error=error)

    if not STATE_PATH.exists():
        report("DLC FacialLab is not running.")
        return 0
    try:
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        pid = int(state["pid"])
        port = int(state["port"])
        instance_id = str(state["instance_id"])
    except Exception as exc:
        report(f"The server state file is invalid:\n{exc}", error=True)
        return 1

    current = health(port)
    if not current or current.get("app") != APP_NAME or current.get("instance_id") != instance_id:
        STATE_PATH.unlink(missing_ok=True)
        report("The recorded DLC FacialLab process is no longer running.")
        return 0

    try:
        os.kill(pid, signal.SIGTERM)
    except OSError as exc:
        report(f"Could not stop DLC FacialLab:\n{exc}", error=True)
        return 1

    for _ in range(20):
        if health(port) is None:
            break
        time.sleep(0.25)
    STATE_PATH.unlink(missing_ok=True)
    report("DLC FacialLab has been stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
