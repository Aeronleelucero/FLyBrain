"""Tools Jarvis can call, and which of them wait for the user's approval.

File and test tools reuse FlyCoder's actions, so they share its workspace
sandbox (paths cannot leave the workspace) and its state tracking.
"""

from __future__ import annotations

import difflib
import fnmatch
import json
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flycoder.actions import create_action_registry
from flycoder.state import CodingState
from flycoder.tools.filesystem import Workspace
from jarvis.qwen import QwenClient, QwenError

MAX_OUTPUT_CHARS = 60_000
MAX_LISTED_FILES = 2_000
SHELL_TIMEOUT_DEFAULT = 60
SHELL_TIMEOUT_MAX = 600

_JSON_TYPES = {"string": str, "integer": int}


class ToolError(Exception):
    """A tool failed in a way the model should be told about."""


def cap_output(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return (
        text[:limit]
        + f"\n\n[Output cut: showing the first {limit} of {len(text)} characters.]"
    )


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    properties: dict[str, dict]
    required: tuple[str, ...]
    needs_approval: bool
    handler: Callable[[dict], str]
    preview: Callable[[dict], str] | None = None

    def definition(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": {
                "type": "object",
                "properties": self.properties,
                "required": list(self.required),
                "additionalProperties": False,
            },
        }

    def validate(self, tool_input: Any) -> None:
        if not isinstance(tool_input, dict):
            raise ToolError("Tool input must be a JSON object.")
        unknown = set(tool_input) - set(self.properties)
        if unknown:
            raise ToolError(f"Unknown parameter(s): {', '.join(sorted(unknown))}.")
        for key in self.required:
            if key not in tool_input:
                raise ToolError(f"Missing required parameter: {key}.")
        for key, value in tool_input.items():
            expected = _JSON_TYPES.get(self.properties[key].get("type", ""))
            if expected and (
                not isinstance(value, expected) or isinstance(value, bool)
            ):
                raise ToolError(
                    f"Parameter {key} must be a {self.properties[key]['type']}."
                )


class ToolBox:
    """The set of tools offered to Claude for one Jarvis session."""

    def __init__(self, workspace: str | Path, qwen: QwenClient | None = None):
        self.workspace = Workspace(workspace)
        self.registry = create_action_registry()
        self.state = CodingState(task="jarvis session")
        self.qwen = qwen
        self._tools = {tool.name: tool for tool in self._build()}

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def definitions(self) -> list[dict]:
        return [tool.definition() for tool in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools)

    def needs_approval(self, name: str) -> bool:
        tool = self._tools.get(name)
        # Unknown tools are refused in run(); treat them as safe to report.
        return tool.needs_approval if tool else False

    def preview(self, name: str, tool_input: dict) -> str:
        """Describe what an action will do, for the approval card."""

        tool = self._tools.get(name)
        if tool is None or tool.preview is None:
            return json.dumps(tool_input, indent=2, ensure_ascii=False)
        try:
            return tool.preview(tool_input)
        except Exception as error:  # a preview must never block approval
            return f"(Preview unavailable: {error})\n" + json.dumps(
                tool_input, indent=2, ensure_ascii=False
            )

    def run(self, name: str, tool_input: dict) -> tuple[str, bool]:
        """Run a tool. Returns (result_text, is_error)."""

        tool = self._tools.get(name)
        if tool is None:
            return f"Unknown tool: {name}", True
        try:
            tool.validate(tool_input)
            return cap_output(tool.handler(tool_input)), False
        except ToolError as error:
            return str(error), True
        except Exception as error:
            return f"{type(error).__name__}: {error}", True

    def reset_state(self) -> None:
        self.state = CodingState(task="jarvis session")

    # ------------------------------------------------------------------
    # Tool definitions
    # ------------------------------------------------------------------

    def _build(self) -> list[Tool]:
        tools = [
            Tool(
                name="list_files",
                description=(
                    "List source files in the workspace (skips .git, virtualenvs, "
                    "caches and binaries). Call this to find files before reading "
                    "them. Use pattern to filter, e.g. 'flycoder/**/*.py' or '*.md'."
                ),
                properties={
                    "pattern": {
                        "type": "string",
                        "description": "Optional glob matched against relative paths.",
                    }
                },
                required=(),
                needs_approval=False,
                handler=self._list_files,
            ),
            Tool(
                name="read_file",
                description=(
                    "Read a UTF-8 text file in the workspace. Call this before "
                    "changing a file or when you need its exact contents."
                ),
                properties={
                    "path": {
                        "type": "string",
                        "description": "Path relative to the workspace root.",
                    }
                },
                required=("path",),
                needs_approval=False,
                handler=self._read_file,
            ),
            Tool(
                name="write_file",
                description=(
                    "Create or overwrite a text file in the workspace with the full "
                    "new contents. The user sees a diff and must approve it. Read "
                    "the file first when changing an existing one."
                ),
                properties={
                    "path": {
                        "type": "string",
                        "description": "Path relative to the workspace root.",
                    },
                    "content": {
                        "type": "string",
                        "description": "The complete new file contents.",
                    },
                },
                required=("path", "content"),
                needs_approval=True,
                handler=self._write_file,
                preview=self._preview_write,
            ),
            Tool(
                name="run_tests",
                description=(
                    "Run the workspace's pytest suite (pytest -q, 60 s limit) and "
                    "return the output. Call this after changing code, or when the "
                    "user asks whether tests pass. Needs the user's approval."
                ),
                properties={},
                required=(),
                needs_approval=True,
                handler=self._run_tests,
                preview=lambda _input: f"pytest -q\n(in {self.workspace.root})",
            ),
            Tool(
                name="run_shell",
                description=(
                    "Run a bash command in the workspace directory with the user's "
                    "permissions and return exit code, stdout and stderr. Use it for "
                    "git, build tools, searching (grep/rg) and anything the other "
                    "tools do not cover. Needs the user's approval."
                ),
                properties={
                    "command": {
                        "type": "string",
                        "description": "The bash command to run.",
                    },
                    "timeout_seconds": {
                        "type": "integer",
                        "description": (
                            f"Time limit, 1 to {SHELL_TIMEOUT_MAX}. "
                            f"Default {SHELL_TIMEOUT_DEFAULT}."
                        ),
                    },
                },
                required=("command",),
                needs_approval=True,
                handler=self._run_shell,
                preview=lambda tool_input: (
                    f"$ {tool_input.get('command', '')}\n(in {self.workspace.root})"
                ),
            ),
        ]
        if self.qwen is not None:
            tools.append(
                Tool(
                    name="ask_qwen",
                    description=(
                        "Send a prompt to the user's Qwen model on their work server "
                        "and return its answer. Call this when the user asks for "
                        "Qwen's input, or for a quick draft or second opinion. Qwen "
                        "cannot see this conversation or any files, so put all the "
                        "context it needs in the prompt."
                    ),
                    properties={
                        "prompt": {
                            "type": "string",
                            "description": "Complete, self-contained prompt.",
                        },
                        "system": {
                            "type": "string",
                            "description": "Optional system instruction for Qwen.",
                        },
                    },
                    required=("prompt",),
                    needs_approval=False,
                    handler=self._ask_qwen,
                )
            )
        return tools

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------

    def _action(self, name: str, **kwargs: Any):
        result = self.registry.execute(
            name, workspace=self.workspace, state=self.state, **kwargs
        )
        if not result.success and name != "run_tests":
            raise ToolError(result.message)
        return result

    def _list_files(self, tool_input: dict) -> str:
        files = self._action("inspect_files").data["files"]
        pattern = tool_input.get("pattern")
        if pattern:
            files = [path for path in files if fnmatch.fnmatch(path, pattern)]
        if not files:
            return "No matching files."
        shown = files[:MAX_LISTED_FILES]
        text = "\n".join(shown)
        if len(files) > len(shown):
            text += (
                f"\n\n[Showing {len(shown)} of {len(files)} files; "
                "use pattern to narrow the list.]"
            )
        return text

    def _read_file(self, tool_input: dict) -> str:
        result = self._action("read_file", file_path=tool_input["path"])
        return result.data["content"]

    def _write_file(self, tool_input: dict) -> str:
        result = self._action(
            "write_code",
            file_path=tool_input["path"],
            content=tool_input["content"],
        )
        return result.message

    def _preview_write(self, tool_input: dict) -> str:
        path = tool_input.get("path", "")
        new = tool_input.get("content", "")
        try:
            old = self.workspace.read_file(path)
        except FileNotFoundError:
            return f"New file: {path} ({len(new.splitlines())} lines)\n\n" + cap_output(
                new, 20_000
            )
        diff = difflib.unified_diff(
            old.splitlines(keepends=True),
            new.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
        )
        text = "".join(diff)
        return cap_output(text, 20_000) if text else f"No changes to {path}."

    def _run_tests(self, _tool_input: dict) -> str:
        result = self._action("run_tests")
        output = (result.data or {}).get("output", "")
        return f"{result.message}\n\n{output}".strip()

    def _run_shell(self, tool_input: dict) -> str:
        timeout = tool_input.get("timeout_seconds", SHELL_TIMEOUT_DEFAULT)
        if not 1 <= timeout <= SHELL_TIMEOUT_MAX:
            raise ToolError(f"timeout_seconds must be between 1 and {SHELL_TIMEOUT_MAX}.")
        try:
            completed = subprocess.run(
                ["bash", "-c", tool_input["command"]],
                cwd=self.workspace.root,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise ToolError(f"Command timed out after {timeout} s.") from error
        parts = [f"exit code: {completed.returncode}"]
        if completed.stdout:
            parts.append(f"stdout:\n{completed.stdout}")
        if completed.stderr:
            parts.append(f"stderr:\n{completed.stderr}")
        return "\n\n".join(parts)

    def _ask_qwen(self, tool_input: dict) -> str:
        messages = []
        if tool_input.get("system"):
            messages.append({"role": "system", "content": tool_input["system"]})
        messages.append({"role": "user", "content": tool_input["prompt"]})
        try:
            return self.qwen.chat(messages) or "(Qwen returned an empty answer.)"
        except QwenError as error:
            raise ToolError(str(error)) from error
