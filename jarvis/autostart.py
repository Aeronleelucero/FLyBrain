"""Start Jarvis when you log in, and put it in the application menu.

Turning it on writes three files, all in your home folder (no sudo):
- ~/.config/systemd/user/jarvis.service      the server, started with your
  graphical session and restarted if it crashes; logs: journalctl --user -u jarvis
- ~/.config/autostart/jarvis.desktop          opens the Jarvis window at login
- ~/.local/share/applications/jarvis.desktop  "Jarvis" in the application menu

Turning it off disables the service and removes the login window entry; the
menu entry stays. `python -m jarvis uninstall` removes all three.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

from jarvis.window import browser_label, find_browser

REPO = Path(__file__).resolve().parent.parent
LAUNCHER = REPO / "run-jarvis.sh"
ICON = Path(__file__).resolve().parent / "static" / "icon.svg"
SERVICE = "jarvis.service"


class AutostartError(RuntimeError):
    pass


def _xdg(name: str, fallback: str) -> Path:
    value = os.environ.get(name, "").strip()
    return Path(value) if value else Path.home() / fallback


def unit_text(launcher: Path, port: int) -> str:
    return f"""[Unit]
Description=Jarvis assistant (local server on 127.0.0.1:{port})
After=graphical-session.target
PartOf=graphical-session.target
StartLimitIntervalSec=120
StartLimitBurst=3

[Service]
Type=simple
ExecStart="{launcher}" serve --port {port}
WorkingDirectory=%h
Environment=JARVIS_SERVICE=1
Restart=on-failure
RestartSec=5

[Install]
WantedBy=graphical-session.target
"""


def desktop_text(launcher: Path, port: int, icon: Path, autostart: bool) -> str:
    lines = [
        "[Desktop Entry]",
        "Type=Application",
        "Name=Jarvis",
        "Comment=Claude and Qwen assistant for your code and desktop",
        f'Exec="{launcher}" window --port {port}',
        f"Icon={icon}",
        "Terminal=false",
        "Categories=Development;Utility;",
        "StartupWMClass=jarvis",
    ]
    if autostart:
        lines.append("X-KDE-autostart-phase=2")
    return "\n".join(lines) + "\n"


class Autostart:
    def __init__(
        self,
        port: int = 8765,
        launcher: Path = LAUNCHER,
        icon: Path = ICON,
        run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
        config_home: Path | None = None,
        data_home: Path | None = None,
        has_systemctl: bool | None = None,
    ):
        self.port = port
        self.launcher = launcher
        self.icon = icon
        self._run = run
        config_home = config_home or _xdg("XDG_CONFIG_HOME", ".config")
        data_home = data_home or _xdg("XDG_DATA_HOME", ".local/share")
        self.unit_path = config_home / "systemd" / "user" / SERVICE
        self.autostart_path = config_home / "autostart" / "jarvis.desktop"
        self.menu_path = data_home / "applications" / "jarvis.desktop"
        self.has_systemctl = (
            shutil.which("systemctl") is not None if has_systemctl is None else has_systemctl
        )

    def _systemctl(self, *args: str) -> subprocess.CompletedProcess:
        return self._run(
            ["systemctl", "--user", *args], capture_output=True, text=True, timeout=30
        )

    def _state(self, verb: str) -> str:
        if not self.unit_path.exists():
            return ""
        try:
            return self._systemctl(verb, SERVICE).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    def supported(self) -> str | None:
        """None when login start can be set up, otherwise the reason it cannot."""

        if not self.has_systemctl:
            return "This system has no systemd, so Jarvis cannot start itself at login."
        try:
            probe = self._systemctl("is-system-running")
        except (OSError, subprocess.SubprocessError) as error:
            return f"The systemd user manager is not reachable: {error}"
        if probe.stdout.strip() in ("", "offline"):
            return "The systemd user manager is not running for this login."
        return None

    def status(self) -> dict:
        browser = find_browser()
        reason = self.supported()
        enabled = self._state("is-enabled") == "enabled" if reason is None else False
        return {
            "supported": reason is None,
            "reason": reason,
            "enabled": enabled and self.autostart_path.exists(),
            "service_enabled": enabled,
            "active": self._state("is-active") == "active" if reason is None else False,
            "window": self.autostart_path.exists(),
            "menu": self.menu_path.exists(),
            "this_is_service": os.environ.get("JARVIS_SERVICE") == "1",
            "browser": browser_label(browser[0]) if browser else None,
            "app_window": bool(browser and browser[1] == "chromium"),
            "port": self.port,
            "unit": str(self.unit_path),
        }

    def _write(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def install_menu(self) -> None:
        self._write(self.menu_path, desktop_text(self.launcher, self.port, self.icon, False))

    def enable(self) -> dict:
        reason = self.supported()
        if reason is not None:
            raise AutostartError(reason)
        if not self.launcher.exists():
            raise AutostartError(f"Launcher not found: {self.launcher}")
        self._write(self.unit_path, unit_text(self.launcher, self.port))
        self._write(self.autostart_path, desktop_text(self.launcher, self.port, self.icon, True))
        self.install_menu()
        for args in (("daemon-reload",), ("enable", SERVICE)):
            result = self._systemctl(*args)
            if result.returncode != 0:
                raise AutostartError(
                    f"systemctl --user {' '.join(args)} failed: "
                    f"{(result.stderr or result.stdout).strip()}"
                )
        return self.status()

    def disable(self) -> dict:
        """Stop starting at login. A running server keeps running until logout."""

        if self.unit_path.exists() and self.has_systemctl:
            self._systemctl("disable", SERVICE)
        self.autostart_path.unlink(missing_ok=True)
        return self.status()

    def uninstall(self) -> None:
        self.disable()
        if self.unit_path.exists():
            if self.has_systemctl:
                self._systemctl("stop", SERVICE)
            self.unit_path.unlink()
            if self.has_systemctl:
                self._systemctl("daemon-reload")
        self.menu_path.unlink(missing_ok=True)
