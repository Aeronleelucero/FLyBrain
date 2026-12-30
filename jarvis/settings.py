"""Jarvis settings file: ~/.config/jarvis/env.

The Settings window in the UI writes it, and every start of Jarvis reads it
(from a terminal, the app menu or the login service), so an API key typed once
is there after a reboot. The file holds secrets, so it is written with mode
0600. One KEY=value per line; # starts a comment.

A variable already set in the environment wins over the file, so
`QWEN_BASE_URL=... ./run-jarvis.sh` still works for a one-off run.
"""

from __future__ import annotations

import os
from collections.abc import MutableMapping
from dataclasses import dataclass
from pathlib import Path

from jarvis.config import EFFORT_LEVELS

# Keys this process took from the file, passed on when Jarvis restarts itself
# (os.execv keeps the environment), so the restarted process rereads the file
# instead of mistaking the old values for environment overrides.
FROM_FILE_MARKER = "_JARVIS_ENV_FROM_FILE"
MAX_VALUE = 4096


@dataclass(frozen=True)
class Field:
    key: str
    label: str
    secret: bool = False


FIELDS: tuple[Field, ...] = (
    Field("ANTHROPIC_API_KEY", "Claude API key", secret=True),
    Field("JARVIS_CLAUDE_MODEL", "Claude model"),
    Field("JARVIS_CLAUDE_EFFORT", "Claude effort"),
    Field("QWEN_BASE_URL", "Qwen server URL"),
    Field("QWEN_MODEL", "Qwen model"),
    Field("QWEN_API_KEY", "Qwen API key", secret=True),
    Field("JARVIS_WORKSPACE", "Workspace folder"),
)
FIELD_BY_KEY = {field.key: field for field in FIELDS}


class SettingsError(ValueError):
    pass


def config_dir() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME", "").strip() or str(Path.home() / ".config")
    return Path(base) / "jarvis"


def settings_path() -> Path:
    return config_dir() / "env"


def read_env_file(path: Path) -> dict[str, str]:
    """Parse KEY=value lines; blank lines, comments and malformed lines are skipped."""

    values: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return values
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        if key:
            values[key] = value
    return values


def write_env_file(path: Path, values: dict[str, str]) -> None:
    """Write atomically with mode 0600 (the file holds API keys)."""

    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Jarvis settings. Written by the Settings window; you can edit it by hand.",
        "# Keep it private: it holds API keys.",
    ]
    lines += [f"{key}={value}" for key, value in values.items()]
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        out.write("\n".join(lines) + "\n")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def apply_env_file(
    path: Path | None = None, environ: MutableMapping[str, str] | None = None
) -> frozenset[str]:
    """Load the file into the environment; return the keys the environment overrides."""

    environ = os.environ if environ is None else environ
    path = settings_path() if path is None else path
    for key in filter(None, environ.pop(FROM_FILE_MARKER, "").split(",")):
        environ.pop(key, None)
    overridden, applied = set(), []
    for key, value in read_env_file(path).items():
        if environ.get(key, "").strip():
            overridden.add(key)
        elif value:
            environ[key] = value
            applied.append(key)
    if applied:
        environ[FROM_FILE_MARKER] = ",".join(applied)
    return frozenset(overridden)


def _clean(key: str, value: str) -> str:
    value = value.strip()
    if len(value) > MAX_VALUE or any(c in value for c in "\n\r\0"):
        raise SettingsError(f"{FIELD_BY_KEY[key].label}: the value is not a single line.")
    if not value:
        return value
    if key == "JARVIS_CLAUDE_EFFORT" and value not in EFFORT_LEVELS:
        raise SettingsError(f"Claude effort must be one of: {', '.join(EFFORT_LEVELS)}.")
    if key == "QWEN_BASE_URL" and not value.startswith(("http://", "https://")):
        raise SettingsError("Qwen server URL must start with http:// or https://")
    if key == "JARVIS_WORKSPACE":
        folder = Path(value).expanduser()
        if not folder.is_dir():
            raise SettingsError(f"Workspace folder does not exist: {folder}")
        value = str(folder.resolve())
    return value


class SettingsStore:
    """What the Settings window reads and writes. Secrets are never sent back."""

    def __init__(self, path: Path, overridden: frozenset[str] = frozenset()):
        self.path = path
        self.overridden = overridden

    def view(self) -> dict:
        values = read_env_file(self.path)
        fields = []
        for field in FIELDS:
            stored = values.get(field.key, "")
            fields.append(
                {
                    "key": field.key,
                    "label": field.label,
                    "secret": field.secret,
                    "set": bool(stored),
                    "value": None if field.secret else stored,
                    "overridden": field.key in self.overridden,
                }
            )
        return {"path": str(self.path), "fields": fields}

    def update(self, changes: dict[str, str | None]) -> dict:
        """Apply changes: a string sets the key ("" removes it); None leaves it alone."""

        unknown = sorted(set(changes) - set(FIELD_BY_KEY))
        if unknown:
            raise SettingsError(f"Unknown setting: {', '.join(unknown)}")
        values = read_env_file(self.path)
        for key, value in changes.items():
            if value is None:
                continue
            cleaned = _clean(key, value)
            if cleaned:
                values[key] = cleaned
            else:
                values.pop(key, None)
        write_env_file(self.path, values)
        return self.view()

    def setdefault(self, key: str, value: str) -> None:
        values = read_env_file(self.path)
        if not values.get(key):
            values[key] = _clean(key, value)
            write_env_file(self.path, values)
