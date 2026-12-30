"""Open Jarvis in its own app window, starting the server first if needed.

Chromium-family browsers (Brave, Chromium, Chrome, Edge, Vivaldi) get an app
window (no tabs or address bar) with a separate profile under
~/.local/share/jarvis/browser. That profile keeps the microphone permission
for Jarvis, and the flags below let the "Hey Jarvis" listener and spoken
replies start without a click and keep running while the window is in the
background. Other browsers get an ordinary window.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path

CHROMIUM_FAMILY = (
    "brave",
    "brave-browser",
    "chromium",
    "chromium-browser",
    "google-chrome-stable",
    "google-chrome",
    "microsoft-edge-stable",
    "vivaldi-stable",
)
OTHER_BROWSERS = ("firefox", "librewolf", "epiphany")
BROWSER_NAMES = {
    "brave": "Brave", "brave-browser": "Brave", "chromium": "Chromium",
    "chromium-browser": "Chromium", "google-chrome-stable": "Chrome", "google-chrome": "Chrome",
    "microsoft-edge-stable": "Edge", "vivaldi-stable": "Vivaldi", "firefox": "Firefox",
    "librewolf": "LibreWolf", "epiphany": "GNOME Web",
}


def browser_label(path: str) -> str:
    name = Path(path).name
    return BROWSER_NAMES.get(name, name)
CHROMIUM_FLAGS = (
    "--no-first-run",
    "--no-default-browser-check",
    "--class=jarvis",
    "--window-size=1280,860",
    # Voice replies and the wake word listener start without a click.
    "--autoplay-policy=no-user-gesture-required",
    # Keep listening and polling while the window is minimised or covered.
    "--disable-background-timer-throttling",
    "--disable-renderer-backgrounding",
    "--disable-backgrounding-occluded-windows",
)


def find_browser(
    environ: Mapping[str, str] = os.environ, which: Callable[[str], str | None] = shutil.which
) -> tuple[str, str] | None:
    """Return (path, kind) with kind "chromium" or "other"; JARVIS_BROWSER picks one."""

    chosen = environ.get("JARVIS_BROWSER", "").strip()
    if chosen:
        path = which(chosen)
        if path is None:
            return None
        name = Path(path).name
        return path, "chromium" if name in CHROMIUM_FAMILY else "other"
    for name in CHROMIUM_FAMILY:
        if path := which(name):
            return path, "chromium"
    for name in OTHER_BROWSERS:
        if path := which(name):
            return path, "other"
    return None


def browser_command(browser: str, kind: str, url: str, profile_dir: Path) -> list[str]:
    if kind == "chromium":
        return [browser, f"--app={url}", f"--user-data-dir={profile_dir}", *CHROMIUM_FLAGS]
    return [browser, "--new-window", url]


def server_up(url: str, timeout: float = 1.5) -> bool:
    request = urllib.request.Request(url + "/api/status", headers={"X-Jarvis-Client": "1"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return "workspace" in json.loads(response.read())
    except (OSError, ValueError):
        return False


def wait_for_server(url: str, seconds: float, up: Callable[[str], bool] = server_up) -> bool:
    deadline = time.monotonic() + seconds
    while True:
        if up(url):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.5)


def start_server(port: int, log_path: Path, service_installed: bool) -> None:
    """Start the login service if it is set up, otherwise a background server."""

    if service_installed:
        subprocess.run(
            ["systemctl", "--user", "start", "jarvis.service"], capture_output=True, timeout=30
        )
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "ab") as log:
        subprocess.Popen(
            [sys.executable, "-m", "jarvis", "serve", "--port", str(port)],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            cwd=Path.home(),
        )


def open_window(port: int, data_dir: Path, service_installed: bool) -> int:
    url = f"http://127.0.0.1:{port}"
    if not server_up(url):
        log_path = data_dir / "jarvis.log"
        print("Starting the Jarvis server…", flush=True)
        start_server(port, log_path, service_installed)
        # The first start after an install can take a while (pip, model loading).
        if not wait_for_server(url, 120):
            where = "journalctl --user -u jarvis" if service_installed else str(log_path)
            print(f"The Jarvis server did not start; see {where}", file=sys.stderr)
            return 1
    browser = find_browser()
    if browser is None:
        print(f"No browser found. Open {url} yourself.", file=sys.stderr)
        return 1
    path, kind = browser
    command = browser_command(path, kind, url, data_dir / "browser")
    subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    print(f"Opened {url} in {browser_label(path)}.")
    return 0
