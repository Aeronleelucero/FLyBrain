"""Jarvis configuration, read from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CLAUDE_MODEL = "claude-opus-5-5"
DEFAULT_STT_MODEL = "base.en"
DEFAULT_TTS_VOICE = "en_GB-alan-medium"
DEFAULT_CLAUDE_EFFORT = "high"
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")


def _env(name: str) -> str | None:
    value = os.environ.get(name, "").strip()
    return value or None


def _flag(name: str, default: bool = True) -> bool:
    value = _env(name)
    return default if value is None else value.lower() not in ("0", "false", "no", "off")


def default_data_dir() -> Path:
    base = _env("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "jarvis"


@dataclass(frozen=True)
class JarvisConfig:
    """Settings for one Jarvis process.

    Environment variables:
      ANTHROPIC_API_KEY     Claude API key (read by the Anthropic SDK).
      JARVIS_CLAUDE_MODEL   Claude model id (default claude-opus-5-5).
      JARVIS_CLAUDE_EFFORT  low | medium | high | xhigh | max (default high).
      QWEN_BASE_URL         OpenAI-compatible base URL, including /v1,
                            e.g. http://work-server:8000/v1
      QWEN_MODEL            Model name on that server (default: first listed).
      QWEN_API_KEY          Bearer token, if the server requires one.
      JARVIS_SCREEN         0 to leave out screen control entirely (default 1).
      JARVIS_DATA_DIR       Memory and voice models (default ~/.local/share/jarvis).
      JARVIS_MEMORY         0 to turn off long-term memory (default 1).
      JARVIS_STT_MODEL      Whisper model (default base.en; small.en is more accurate).
      JARVIS_TTS_VOICE      Piper voice (default en_GB-alan-medium).

    data_dir is None when built directly (as tests do), which turns memory off.
    """

    workspace: Path
    claude_model: str = DEFAULT_CLAUDE_MODEL
    claude_effort: str = DEFAULT_CLAUDE_EFFORT
    qwen_base_url: str | None = None
    qwen_model: str | None = None
    qwen_api_key: str | None = None
    screen_control: bool = True
    data_dir: Path | None = None
    memory: bool = True
    stt_model: str = DEFAULT_STT_MODEL
    tts_voice: str = DEFAULT_TTS_VOICE

    def __post_init__(self) -> None:
        if self.claude_effort not in EFFORT_LEVELS:
            raise ValueError(
                f"JARVIS_CLAUDE_EFFORT must be one of {EFFORT_LEVELS}, "
                f"got {self.claude_effort!r}."
            )

    @classmethod
    def from_env(cls, workspace: str | Path | None = None) -> JarvisConfig:
        root = Path(workspace or _env("JARVIS_WORKSPACE") or Path.cwd())
        return cls(
            workspace=root.expanduser().resolve(),
            claude_model=_env("JARVIS_CLAUDE_MODEL") or DEFAULT_CLAUDE_MODEL,
            claude_effort=_env("JARVIS_CLAUDE_EFFORT") or DEFAULT_CLAUDE_EFFORT,
            qwen_base_url=_env("QWEN_BASE_URL"),
            qwen_model=_env("QWEN_MODEL"),
            qwen_api_key=_env("QWEN_API_KEY"),
            screen_control=_flag("JARVIS_SCREEN"),
            data_dir=Path(_env("JARVIS_DATA_DIR") or default_data_dir()).expanduser().resolve(),
            memory=_flag("JARVIS_MEMORY"),
            stt_model=_env("JARVIS_STT_MODEL") or DEFAULT_STT_MODEL,
            tts_voice=_env("JARVIS_TTS_VOICE") or DEFAULT_TTS_VOICE,
        )

    @property
    def memory_dir(self) -> Path | None:
        return self.data_dir / "memory" if self.data_dir is not None and self.memory else None

    @property
    def models_dir(self) -> Path | None:
        return self.data_dir / "models" if self.data_dir is not None else None

    @property
    def qwen_configured(self) -> bool:
        return self.qwen_base_url is not None

    @staticmethod
    def claude_credentials_present() -> bool:
        return bool(_env("ANTHROPIC_API_KEY") or _env("ANTHROPIC_AUTH_TOKEN"))
