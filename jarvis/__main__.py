"""Start Jarvis.

  python -m jarvis [--workspace DIR] [--port 8765]   start the server
  python -m jarvis setup-voice                       download the voice models
"""

from __future__ import annotations

import argparse
import sys

from jarvis.config import JarvisConfig
from jarvis.orchestrator import Jarvis
from jarvis.server import LOOPBACK_HOSTS, create_app
from jarvis.voice import Voice


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="jarvis", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", nargs="?", default="serve", choices=["serve", "setup-voice"])
    parser.add_argument("--workspace", help="Folder Jarvis works in (default: current folder).")
    parser.add_argument("--host", default="127.0.0.1", help="Loopback address to bind.")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)

    if args.command == "setup-voice":
        config = JarvisConfig.from_env(args.workspace)
        voice = Voice(config.models_dir, config.stt_model, config.tts_voice)
        return voice.setup()

    if args.host not in LOOPBACK_HOSTS:
        print(
            "Jarvis can run shell commands on this machine, so it only listens on "
            "this computer (127.0.0.1 / localhost / ::1).",
            file=sys.stderr,
        )
        return 2

    try:
        config = JarvisConfig.from_env(args.workspace)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    if not config.workspace.is_dir():
        print(f"Workspace does not exist: {config.workspace}", file=sys.stderr)
        return 2

    import uvicorn

    jarvis = Jarvis(config)
    voice = Voice(config.models_dir, config.stt_model, config.tts_voice)
    voice_state = voice.status()
    print(f"Workspace: {config.workspace}")
    print(
        f"Claude:    {config.claude_model} (effort {config.claude_effort})"
        + ("" if config.claude_credentials_present() else "  -- ANTHROPIC_API_KEY not set")
    )
    print(f"Qwen:      {config.qwen_base_url or 'not configured (set QWEN_BASE_URL)'}")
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
    print(f"Open:      http://{args.host}:{args.port}", flush=True)
    uvicorn.run(create_app(jarvis, voice=voice), host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
