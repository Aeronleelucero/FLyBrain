"""Offline tests for Jarvis: fake Claude client, mocked Qwen server."""

import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from jarvis import Jarvis, JarvisConfig
from jarvis.__main__ import main as jarvis_main
from jarvis.qwen import QwenClient, QwenError
from jarvis.server import create_app
from jarvis.tools import ToolBox


def text(value):
    return SimpleNamespace(type="text", text=value)


def tool_use(call_id, name, tool_input):
    return SimpleNamespace(type="tool_use", id=call_id, name=name, input=tool_input)


def reply(*content, stop_reason=None):
    if stop_reason is None:
        stop_reason = "tool_use" if any(b.type == "tool_use" for b in content) else "end_turn"
    return SimpleNamespace(content=list(content), stop_reason=stop_reason, stop_details=None)


class FakeClaude:
    """Returns scripted responses and records every request."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **params):
        # Copy the message list: Jarvis keeps appending to the same list.
        self.requests.append({**params, "messages": list(params["messages"])})
        return self.responses.pop(0)


@pytest.fixture
def workspace(tmp_path):
    (tmp_path / "hello.py").write_text("print('hi')\n")
    return tmp_path


def make_jarvis(workspace, claude, qwen=None, computer=None):
    return Jarvis(
        JarvisConfig(workspace=workspace), claude_client=claude, qwen=qwen, computer=computer
    )


def fake_qwen(answer="Qwen says hi", fail=False):
    def handler(request):
        if fail:
            return httpx.Response(500, text="boom")
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "qwen3-coder"}]})
        body = json.loads(request.content)
        assert body["model"] == "qwen3-coder"
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": f"<think>hmm</think>{answer}"}}]},
        )

    return QwenClient("http://qwen.test/v1", transport=httpx.MockTransport(handler))


def test_safe_tool_runs_without_approval(workspace):
    claude = FakeClaude(
        reply(text("Reading."), tool_use("t1", "read_file", {"path": "hello.py"})),
        reply(text("It prints hi.")),
    )
    jarvis = make_jarvis(workspace, claude)
    result = jarvis.send("what does hello.py do?")

    assert result["status"] == "done"
    kinds = [e["kind"] for e in result["events"]]
    assert kinds == ["user", "assistant", "tool_call", "tool_result", "assistant"]
    tool_result = claude.requests[1]["messages"][-1]["content"][0]
    assert tool_result == {
        "type": "tool_result",
        "tool_use_id": "t1",
        "content": "print('hi')\n",
    }


def test_request_shape(workspace):
    claude = FakeClaude(reply(text("hello")))
    make_jarvis(workspace, claude).send("hi")
    request = claude.requests[0]
    assert request["model"] == "claude-opus-5-5"
    assert request["fallbacks"] == "default"
    assert request["betas"] == ["server-side-fallback-2026-07-01"]
    assert request["output_config"] == {"effort": "high"}
    assert str(workspace) in request["system"]
    names = [tool["name"] for tool in request["tools"]]
    assert names == ["list_files", "read_file", "write_file", "run_tests", "run_shell"]


def test_risky_tool_waits_and_runs_after_approval(workspace):
    claude = FakeClaude(
        reply(tool_use("w1", "write_file", {"path": "hello.py", "content": "print('bye')\n"})),
        reply(text("Done.")),
    )
    jarvis = make_jarvis(workspace, claude)
    result = jarvis.send("change it to bye")

    assert result["status"] == "awaiting_approval"
    assert (workspace / "hello.py").read_text() == "print('hi')\n"
    preview = result["pending"][0]["preview"]
    assert "-print('hi')" in preview and "+print('bye')" in preview

    result = jarvis.decide({"w1": True})
    assert result["status"] == "done"
    assert (workspace / "hello.py").read_text() == "print('bye')\n"
    assert jarvis.pending == []


def test_declined_tool_is_reported_to_claude(workspace):
    claude = FakeClaude(
        reply(tool_use("s1", "run_shell", {"command": "touch made.txt"})),
        reply(text("OK, I won't.")),
    )
    jarvis = make_jarvis(workspace, claude)
    jarvis.send("make a file")
    result = jarvis.decide({"s1": False})

    assert not (workspace / "made.txt").exists()
    sent = claude.requests[1]["messages"][-1]["content"][0]
    assert sent["is_error"] is True and sent["tool_use_id"] == "s1"
    assert result["events"][0]["kind"] == "tool_declined"


def test_new_message_while_pending_declines_and_keeps_history_valid(workspace):
    claude = FakeClaude(
        reply(tool_use("s1", "run_shell", {"command": "rm -rf /tmp/whatever"})),
        reply(text("Sure.")),
    )
    jarvis = make_jarvis(workspace, claude)
    jarvis.send("clean up")
    jarvis.send("actually never mind")

    last_user = claude.requests[1]["messages"][-1]["content"]
    assert last_user[0]["type"] == "tool_result" and last_user[0]["is_error"]
    assert last_user[1] == {"type": "text", "text": "actually never mind"}


def test_shell_runs_in_workspace(workspace):
    claude = FakeClaude(
        reply(tool_use("s1", "run_shell", {"command": "pwd"})),
        reply(text("Done.")),
    )
    jarvis = make_jarvis(workspace, claude)
    jarvis.send("where am I")
    result = jarvis.decide({"s1": True})
    output = next(e for e in result["events"] if e["kind"] == "tool_result")["text"]
    assert "exit code: 0" in output and str(workspace) in output


def test_workspace_escape_is_refused(workspace):
    toolbox = ToolBox(workspace)
    output, is_error = toolbox.run("read_file", {"path": "../../etc/passwd"})
    assert is_error and "outside the workspace" in output


def test_tool_input_validation(workspace):
    toolbox = ToolBox(workspace)
    assert toolbox.run("read_file", {})[1]
    assert toolbox.run("read_file", {"path": 3})[1]
    assert toolbox.run("read_file", {"path": "hello.py", "extra": 1})[1]
    assert toolbox.run("run_shell", {"command": "true", "timeout_seconds": 9999})[1]
    assert toolbox.run("nope", {}) == ("Unknown tool: nope", True)


def test_api_error_is_reported_not_raised(workspace):
    class Broken(FakeClaude):
        def _create(self, **params):
            raise RuntimeError("Could not resolve authentication method: api_key")

    result = make_jarvis(workspace, Broken()).send("hi")
    assert result["status"] == "error"
    assert "ANTHROPIC_API_KEY" in result["events"][-1]["text"]


def test_qwen_mode_and_ask_qwen_tool(workspace):
    qwen = fake_qwen()
    claude = FakeClaude(
        reply(tool_use("q1", "ask_qwen", {"prompt": "say hi"})),
        reply(text("Qwen said hi.")),
    )
    jarvis = make_jarvis(workspace, claude, qwen=qwen)

    result = jarvis.send("hello qwen", mode="qwen")
    assert result["events"][-1] == {"kind": "assistant", "source": "qwen", "text": "Qwen says hi"}
    assert claude.requests == []  # Qwen mode never calls Claude

    result = jarvis.send("ask qwen to say hi")
    assert result["status"] == "done"  # ask_qwen needs no approval
    assert any(e.get("text") == "Qwen says hi" for e in result["events"])
    assert "ask_qwen" in claude.requests[0]["system"]


def test_qwen_errors(workspace):
    jarvis = make_jarvis(workspace, FakeClaude(), qwen=fake_qwen(fail=True))
    result = jarvis.send("hi", mode="qwen")
    assert result["status"] == "error" and jarvis.qwen_history == []
    with pytest.raises(QwenError):
        fake_qwen(fail=True).chat([{"role": "user", "content": "x"}])

    unconfigured = make_jarvis(workspace, FakeClaude())
    assert unconfigured.send("hi", mode="qwen")["status"] == "error"


def test_server_routes_and_local_only_guards(workspace):
    claude = FakeClaude(reply(text("Hello from Claude.")))
    app = create_app(
        make_jarvis(workspace, claude), allowed_hosts=frozenset({"testserver"}), inline=True
    )
    client = TestClient(app)
    headers = {"X-Jarvis-Client": "1"}

    assert "JARVIS" in client.get("/").text
    assert client.get("/api/status").status_code == 403  # API GETs need the header too
    assert client.get("/api/status", headers=headers).json()["workspace"] == str(workspace)
    assert client.post("/api/chat", json={"text": "hi"}).status_code == 403
    assert client.post("/api/chat", json={"text": "hi"}, headers=headers).json() == {"started": True}
    assert client.post("/api/chat", json={"text": ""}, headers=headers).status_code == 422

    events = client.get("/api/events?since=0", headers=headers).json()
    assert events["events"][-1]["text"] == "Hello from Claude."
    assert events["busy"] is False and events["status"] == "done"
    assert events["screen"]["available"] is False
    later = client.get(f"/api/events?since={events['next']}&epoch={events['epoch']}", headers=headers)
    assert later.json()["events"] == []

    assert client.post("/api/screen-mode", json={"mode": "auto"}, headers=headers).status_code == 409
    assert client.get("/api/screen/latest", headers=headers).status_code == 404
    assert client.post("/api/stop", headers=headers).json() == {"ok": True}
    reset = client.post("/api/reset", headers=headers).json()
    assert reset["ok"] is True
    stale = client.get(f"/api/events?since=99&epoch={events['epoch']}", headers=headers).json()
    assert stale["events"] == [] and stale["epoch"] == reset["epoch"]

    rebinding = TestClient(create_app(make_jarvis(workspace, FakeClaude())))
    assert rebinding.get("/api/status", headers=headers).status_code == 403  # Host not loopback


def test_cli_refuses_non_loopback_host():
    assert jarvis_main(["--host", "0.0.0.0"]) == 2
