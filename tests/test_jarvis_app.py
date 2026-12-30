"""Offline tests for Jarvis settings, start at login and the app window."""

import stat
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from jarvis import Jarvis, JarvisConfig
from jarvis.autostart import Autostart, AutostartError, desktop_text, unit_text
from jarvis.server import create_app
from jarvis.settings import (
    FROM_FILE_MARKER,
    SettingsError,
    SettingsStore,
    apply_env_file,
    read_env_file,
    write_env_file,
)
from jarvis.window import browser_command, find_browser, wait_for_server

HEADERS = {"X-Jarvis-Client": "1"}


# ---- settings file ---------------------------------------------------------
def test_env_file_round_trip_is_private(tmp_path):
    path = tmp_path / "jarvis" / "env"
    write_env_file(path, {"ANTHROPIC_API_KEY": "sk-ant-x", "QWEN_MODEL": "qwen3"})
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert read_env_file(path) == {"ANTHROPIC_API_KEY": "sk-ant-x", "QWEN_MODEL": "qwen3"}


def test_read_env_file_skips_comments_and_strips_quotes(tmp_path):
    path = tmp_path / "env"
    path.write_text('# c\n\nexport QWEN_MODEL="qwen3"\nbroken line\nQWEN_API_KEY=a=b\n')
    assert read_env_file(path) == {"QWEN_MODEL": "qwen3", "QWEN_API_KEY": "a=b"}
    assert read_env_file(tmp_path / "missing") == {}


def test_environment_wins_over_file_and_restart_rereads_file(tmp_path):
    path = tmp_path / "env"
    write_env_file(path, {"QWEN_MODEL": "from-file", "QWEN_BASE_URL": "http://file:1/v1"})
    environ = {"QWEN_BASE_URL": "http://shell:2/v1"}
    overridden = apply_env_file(path, environ)
    assert overridden == {"QWEN_BASE_URL"}
    assert environ["QWEN_MODEL"] == "from-file"
    assert environ["QWEN_BASE_URL"] == "http://shell:2/v1"
    assert environ[FROM_FILE_MARKER] == "QWEN_MODEL"

    # Settings changed, then Jarvis re-execs itself with the same environment.
    write_env_file(path, {"QWEN_BASE_URL": "http://file:1/v1"})
    overridden = apply_env_file(path, environ)
    assert "QWEN_MODEL" not in environ
    assert overridden == {"QWEN_BASE_URL"}


def test_settings_store_hides_secrets_and_validates(tmp_path):
    store = SettingsStore(tmp_path / "env", overridden=frozenset({"QWEN_MODEL"}))
    workspace = tmp_path / "work"
    workspace.mkdir()
    view = store.update(
        {
            "ANTHROPIC_API_KEY": " sk-ant-secret ",
            "JARVIS_CLAUDE_EFFORT": "xhigh",
            "QWEN_BASE_URL": "http://gpu:8000/v1",
            "JARVIS_WORKSPACE": str(workspace),
        }
    )
    fields = {f["key"]: f for f in view["fields"]}
    assert fields["ANTHROPIC_API_KEY"] == {
        "key": "ANTHROPIC_API_KEY",
        "label": "Claude API key",
        "secret": True,
        "set": True,
        "value": None,
        "overridden": False,
    }
    assert fields["QWEN_MODEL"]["overridden"] is True
    assert "sk-ant-secret" not in str(view)
    assert read_env_file(store.path)["ANTHROPIC_API_KEY"] == "sk-ant-secret"

    # None keeps a value, "" removes it.
    store.update({"ANTHROPIC_API_KEY": None, "QWEN_BASE_URL": ""})
    stored = read_env_file(store.path)
    assert stored["ANTHROPIC_API_KEY"] == "sk-ant-secret"
    assert "QWEN_BASE_URL" not in stored

    for bad in (
        {"JARVIS_CLAUDE_EFFORT": "huge"},
        {"QWEN_BASE_URL": "gpu:8000"},
        {"JARVIS_WORKSPACE": str(tmp_path / "nope")},
        {"QWEN_MODEL": "a\nANTHROPIC_API_KEY=evil"},
        {"PATH": "/tmp"},
    ):
        with pytest.raises(SettingsError):
            store.update(bad)
    assert read_env_file(store.path)["ANTHROPIC_API_KEY"] == "sk-ant-secret"


def test_setdefault_keeps_existing_value(tmp_path):
    store = SettingsStore(tmp_path / "env")
    first, second = tmp_path / "a", tmp_path / "b"
    first.mkdir()
    second.mkdir()
    store.setdefault("JARVIS_WORKSPACE", str(first))
    store.setdefault("JARVIS_WORKSPACE", str(second))
    assert read_env_file(store.path)["JARVIS_WORKSPACE"] == str(first.resolve())


# ---- start at login --------------------------------------------------------
class FakeSystemctl:
    def __init__(self, running="running"):
        self.calls = []
        self.enabled = False
        self.running = running

    def __call__(self, command, **kwargs):
        args = command[2:]
        self.calls.append(tuple(args))
        out, code = "", 0
        if args[0] == "is-system-running":
            out = self.running
        elif args[0] == "enable":
            self.enabled = True
        elif args[0] == "disable":
            self.enabled = False
        elif args[0] == "is-enabled":
            out, code = ("enabled", 0) if self.enabled else ("disabled", 1)
        elif args[0] == "is-active":
            out, code = "inactive", 3
        return subprocess.CompletedProcess(command, code, out + "\n", "")


def make_autostart(tmp_path, systemctl, has_systemctl=True):
    launcher = tmp_path / "repo" / "run-jarvis.sh"
    launcher.parent.mkdir(parents=True)
    launcher.write_text("#!/bin/sh\n")
    return Autostart(
        port=8765,
        launcher=launcher,
        icon=tmp_path / "icon.svg",
        run=systemctl,
        config_home=tmp_path / "config",
        data_home=tmp_path / "data",
        has_systemctl=has_systemctl,
    )


def test_unit_and_desktop_files():
    unit = unit_text(Path("/r/run-jarvis.sh"), 8765)
    assert 'ExecStart="/r/run-jarvis.sh" serve --port 8765' in unit
    assert "WantedBy=graphical-session.target" in unit
    assert "Restart=on-failure" in unit
    desktop = desktop_text(Path("/r/run-jarvis.sh"), 8765, Path("/r/icon.svg"), autostart=True)
    assert 'Exec="/r/run-jarvis.sh" window --port 8765' in desktop
    assert desktop.startswith("[Desktop Entry]\nType=Application\nName=Jarvis\n")


def test_enable_and_disable(tmp_path):
    systemctl = FakeSystemctl()
    autostart = make_autostart(tmp_path, systemctl)
    assert autostart.status()["enabled"] is False

    state = autostart.enable()
    assert state["enabled"] is True and state["supported"] is True
    assert ("daemon-reload",) in systemctl.calls and ("enable", "jarvis.service") in systemctl.calls
    assert not any(call[0] in ("start", "restart") for call in systemctl.calls)
    assert autostart.unit_path == tmp_path / "config/systemd/user/jarvis.service"
    assert autostart.autostart_path.exists() and autostart.menu_path.exists()

    state = autostart.disable()
    assert state["enabled"] is False
    assert not autostart.autostart_path.exists()
    assert autostart.menu_path.exists()  # the menu entry stays

    autostart.uninstall()
    assert not autostart.unit_path.exists() and not autostart.menu_path.exists()


def test_enable_without_systemd_is_refused(tmp_path):
    autostart = make_autostart(tmp_path, FakeSystemctl(), has_systemctl=False)
    assert autostart.status()["supported"] is False
    with pytest.raises(AutostartError):
        autostart.enable()
    offline = make_autostart(tmp_path / "x", FakeSystemctl(running="offline"))
    assert "not running" in offline.supported()


# ---- app window ------------------------------------------------------------
def test_find_browser_prefers_chromium_family():
    paths = {"firefox": "/usr/bin/firefox", "brave": "/usr/bin/brave"}
    assert find_browser({}, paths.get) == ("/usr/bin/brave", "chromium")
    assert find_browser({}, {"firefox": "/usr/bin/firefox"}.get) == ("/usr/bin/firefox", "other")
    assert find_browser({}, {}.get) is None
    assert find_browser({"JARVIS_BROWSER": "firefox"}, paths.get) == ("/usr/bin/firefox", "other")


def test_browser_command_uses_app_window_and_own_profile(tmp_path):
    command = browser_command("/usr/bin/brave", "chromium", "http://127.0.0.1:8765", tmp_path)
    assert command[:3] == ["/usr/bin/brave", "--app=http://127.0.0.1:8765", f"--user-data-dir={tmp_path}"]
    assert "--autoplay-policy=no-user-gesture-required" in command
    assert browser_command("/usr/bin/firefox", "other", "http://x", tmp_path) == [
        "/usr/bin/firefox", "--new-window", "http://x",
    ]


def test_wait_for_server():
    answers = iter([False, False, True])
    assert wait_for_server("http://x", 5, lambda url: next(answers)) is True
    assert wait_for_server("http://x", 0, lambda url: False) is False


# ---- server routes ---------------------------------------------------------
def make_client(tmp_path, restarts=None, autostart=None):
    workspace = tmp_path / "work"
    workspace.mkdir()
    jarvis = Jarvis(JarvisConfig(workspace=workspace), claude_client=object(), computer=None)
    store = SettingsStore(tmp_path / "env")
    app = create_app(
        jarvis,
        inline=True,
        settings=store,
        autostart=autostart,
        restart=(lambda: restarts.append(1)) if restarts is not None else None,
    )
    return TestClient(app, base_url="http://127.0.0.1:8765"), store


def test_settings_routes(tmp_path):
    client, store = make_client(tmp_path)
    view = client.get("/api/settings", headers=HEADERS).json()
    assert view["can_restart"] is False
    assert {f["key"] for f in view["fields"]} >= {"ANTHROPIC_API_KEY", "QWEN_BASE_URL"}

    saved = client.post(
        "/api/settings", headers=HEADERS, json={"values": {"ANTHROPIC_API_KEY": "sk-ant-1"}}
    )
    assert saved.status_code == 200 and "sk-ant-1" not in saved.text
    assert read_env_file(store.path)["ANTHROPIC_API_KEY"] == "sk-ant-1"

    bad = client.post("/api/settings", headers=HEADERS, json={"values": {"PATH": "/tmp"}})
    assert bad.status_code == 400
    assert client.post("/api/settings", json={"values": {}}).status_code == 403


def test_autostart_and_restart_routes(tmp_path):
    restarts = []
    autostart = make_autostart(tmp_path, FakeSystemctl())
    client, store = make_client(tmp_path, restarts=restarts, autostart=autostart)

    assert client.get("/api/autostart", headers=HEADERS).json()["enabled"] is False
    state = client.post("/api/autostart", headers=HEADERS, json={"enabled": True}).json()
    assert state["enabled"] is True
    # The login service starts in the home folder, so the workspace is saved.
    assert read_env_file(store.path)["JARVIS_WORKSPACE"] == str((tmp_path / "work").resolve())
    assert client.post("/api/autostart", headers=HEADERS, json={"enabled": False}).json()[
        "enabled"
    ] is False

    assert client.post("/api/restart", headers=HEADERS).json() == {"ok": True}
    assert restarts == [1]
    assert client.get("/icon.svg").headers["content-type"].startswith("image/svg+xml")


def test_routes_without_autostart_or_restart(tmp_path):
    client, _ = make_client(tmp_path)
    assert client.get("/api/autostart", headers=HEADERS).json()["supported"] is False
    assert client.post("/api/autostart", headers=HEADERS, json={"enabled": True}).status_code == 409
    assert client.post("/api/restart", headers=HEADERS).status_code == 409
