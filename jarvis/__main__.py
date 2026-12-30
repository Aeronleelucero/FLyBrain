"""Start Jarvis.

  python -m jarvis [--workspace DIR] [--port 8765]   start the server
  python -m jarvis window                            open the Jarvis window (starts the server if needed)
  python -m jarvis autostart on|off|status           start Jarvis when you log in
  python -m jarvis uninstall                         remove the login service and menu entry
  python -m jarvis setup-voice                       download the voice models

Settings (API keys, Qwen server, workspace) live in ~/.config/jarvis/env; the
Settings window in the UI edits them. Environment variables win over the file.
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time

from jarvis.settings import SettingsStore, apply_env_file, settings_path

LOOPBACK = ("127.0.0.1", "localhost", "::1")


def _port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET) as probe:
        probe.settimeout(0.5)
        return probe.connect_ex((host, port)) == 0


def _restart_later() -> None:
    """Replace this process with a fresh Jarvis, after the HTTP reply is sent."""

    def run() -> None:
        time.sleep(0.5)
        sys.stdout.flush()
        sys.stderr.flush()
        os.execv(sys.executable, sys.orig_argv)

    threading.Thread(target=run, name="jarvis-restart", daemon=True).start()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="jarvis", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="serve",
        choices=["serve", "window", "autostart", "uninstall", "setup-voice"],
    )
    parser.add_argument("state", nargs="?", choices=["on", "off", "status"])
    parser.add_argument("--workspace", help="Folder Jarvis works in (default: current folder).")
    parser.add_argument("--host", default="127.0.0.1", help="Loopback address to bind.")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)

    overridden = apply_env_file()

    from jarvis.config import JarvisConfig

    try:
        config = JarvisConfig.from_env(args.workspace)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2

    if args.command == "setup-voice":
        from jarvis.voice import Voice

        return Voice(config.models_dir, config.stt_model, config.tts_voice).setup()

    if args.command in ("autostart", "uninstall", "window"):
        from jarvis.autostart import Autostart, AutostartError

        autostart = Autostart(port=args.port)
        if args.command == "window":
            from jarvis.window import open_window

            return open_window(args.port, config.data_dir, autostart.unit_path.exists())
        if args.command == "uninstall":
            autostart.uninstall()
            print("Removed the Jarvis login service, login window and menu entry.")
            return 0
        try:
            if args.state == "on":
                SettingsStore(settings_path()).setdefault("JARVIS_WORKSPACE", str(config.workspace))
                autostart.enable()
                print(f"Jarvis will start when you log in (workspace {config.workspace}).")
                print("Start it now without logging out: systemctl --user start jarvis")
            elif args.state == "off":
                autostart.disable()
                print("Jarvis will no longer start at login.")
        except AutostartError as error:
            print(error, file=sys.stderr)
            return 1
        state = autostart.status()
        print(
            "Start at login: "
            + ("on" if state["enabled"] else "off" if state["supported"] else state["reason"])
            + f"; server {'running' if state['active'] else 'not running'} as a service."
        )
        return 0

    if args.host not in LOOPBACK:
        print(
            "Jarvis can run shell commands on this machine, so it only listens on "
            "this computer (127.0.0.1 / localhost / ::1).",
            file=sys.stderr,
        )
        return 2
    if not config.workspace.is_dir():
        print(f"Workspace does not exist: {config.workspace}", file=sys.stderr)
        return 2
    if _port_in_use(args.host, args.port):
        from jarvis.window import server_up

        url = f"http://{args.host}:{args.port}"
        if server_up(url):
            print(f"Jarvis is already running at {url}. Open its window: ./run-jarvis.sh window")
        else:
            print(f"Port {args.port} is in use by another program; try --port.", file=sys.stderr)
        return 1

    import uvicorn

    from jarvis.autostart import Autostart
    from jarvis.orchestrator import Jarvis
    from jarvis.server import create_app
    from jarvis.voice import Voice

    jarvis = Jarvis(config)
    voice = Voice(config.models_dir, config.stt_model, config.tts_voice)
    voice_state = voice.status()
    print(f"Workspace: {config.workspace}")
    print(
        f"Claude:    {config.claude_model} (effort {config.claude_effort})"
        + ("" if config.claude_credentials_present() else "  -- no API key: add one in Settings")
    )
    print(f"Qwen:      {config.qwen_base_url or 'not configured (Settings, or QWEN_BASE_URL)'}")
    screen = jarvis.status()["screen"]
    print(
        "Screen:    "
        + (
            "not available"
            if not screen["available"]
            else "screenshots + mouse/keyboard" if screen["input"] else "screenshots only "
            "(mouse/keyboard: sudo bash jarvis/desktop/setup-uinput.sh)"
        )
    )
    print(f"Memory:    {jarvis.status()['memory']['dir'] or 'off'}")
    print(
        "Voice:     "
        + ("speech-to-text ready" if voice_state["stt"]["ready"] else "speech-to-text not set up")
        + ", "
        + ("Piper voice ready" if voice_state["tts"]["ready"] else "browser voice")
        + ("" if voice_state["stt"]["ready"] else "  (run: python -m jarvis setup-voice)")
    )
    print(f"Settings:  {settings_path()}")
    print(f"Open:      http://{args.host}:{args.port}", flush=True)
    app = create_app(
        jarvis,
        voice=voice,
        settings=SettingsStore(settings_path(), overridden),
        autostart=Autostart(port=args.port),
        restart=_restart_later,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
