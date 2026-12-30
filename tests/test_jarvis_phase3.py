"""Offline tests for Jarvis memory and voice (no models, no network)."""

import io
import math
import struct
import wave
from types import SimpleNamespace

import pytest
from anthropic.tools.memory import BetaLocalFilesystemMemoryTool
from fastapi.testclient import TestClient

from jarvis import Jarvis, JarvisConfig
from jarvis.server import create_app
from jarvis.voice import VoiceError, decode_audio, speakable, split_wake
from tests.test_jarvis import FakeClaude, reply, text

HEADERS = {"X-Jarvis-Client": "1"}


def memory_call(call_id, **command):
    return SimpleNamespace(type="tool_use", id=call_id, name="memory", input=command)


def make_jarvis(tmp_path, claude):
    memory = BetaLocalFilesystemMemoryTool(base_path=str(tmp_path / "data" / "memory"))
    workspace = tmp_path / "work"
    workspace.mkdir()
    return Jarvis(
        JarvisConfig(workspace=workspace), claude_client=claude, computer=None, memory=memory
    )


def sine_wav(seconds=0.5, rate=22_050):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        frames = [int(8000 * math.sin(2 * math.pi * 440 * i / rate)) for i in range(int(seconds * rate))]
        out.writeframes(struct.pack(f"<{len(frames)}h", *frames))
    return buffer.getvalue()


# ---------------------------------------------------------------- memory

def test_memory_off_without_a_data_dir(tmp_path):
    jarvis = Jarvis(JarvisConfig(workspace=tmp_path), claude_client=FakeClaude(), computer=None)
    assert jarvis.memory is None and "memory" not in jarvis.status()["tools"]


def test_memory_tool_saves_and_reads_notes(tmp_path):
    claude = FakeClaude(
        reply(memory_call("m1", command="view", path="/memories")),
        reply(
            memory_call(
                "m2", command="create", path="/memories/user.md",
                file_text="- Prefers Python\n- Works on FlyBrain\n",
            )
        ),
        reply(text("Noted.")),
    )
    jarvis = make_jarvis(tmp_path, claude)
    result = jarvis.send("Remember that I prefer Python.")

    assert result["status"] == "done"  # memory calls need no approval
    request = claude.requests[0]
    assert {"type": "memory_20250818", "name": "memory"} in request["tools"]
    assert "/memories" in request["system"] and "secrets" in request["system"]
    memory_events = [e for e in result["events"] if e["kind"] == "memory"]
    assert [e["command"] for e in memory_events] == ["view", "create"]
    assert not memory_events[1]["is_error"]

    files = jarvis.list_memories()
    assert files == [
        {"path": "/memories/user.md", "size": 37, "content": "- Prefers Python\n- Works on FlyBrain\n"}
    ]
    jarvis.reset()  # a new conversation keeps the notes
    assert jarvis.list_memories()[0]["path"] == "/memories/user.md"


def test_memory_refuses_paths_outside_its_folder(tmp_path):
    claude = FakeClaude(
        reply(memory_call("m1", command="create", path="/memories/../escape.md", file_text="x")),
        reply(text("Could not.")),
    )
    jarvis = make_jarvis(tmp_path, claude)
    jarvis.send("save this")
    sent = claude.requests[1]["messages"][-1]["content"][0]
    assert sent["is_error"] is True
    assert not (tmp_path / "data" / "memory" / "escape.md").exists()
    assert not (tmp_path / "data" / "escape.md").exists()


def test_delete_memory(tmp_path):
    jarvis = make_jarvis(tmp_path, FakeClaude())
    jarvis.memory.call({"command": "create", "path": "/memories/a.md", "file_text": "x"})
    with pytest.raises(ValueError):
        jarvis.delete_memory("/memories")
    with pytest.raises(ValueError):
        jarvis.delete_memory("/etc/passwd")
    jarvis.delete_memory("/memories/a.md")
    assert jarvis.list_memories() == []


# ----------------------------------------------------------------- voice

def test_speakable_strips_code_and_markdown():
    said = speakable("**Done.** See `run.py`.\n\n```python\nprint(1)\n```\n- one\n- two")
    assert said == "Done. See run.py. one two The rest is on screen."
    long = speakable("This is a sentence. " * 100, limit=100)
    assert len(long) < 140 and long.endswith("The rest is on screen.")
    assert speakable("Open https://example.com now") == "Open a link now"


def test_decode_audio_resamples_to_16k_mono():
    samples = decode_audio(sine_wav(seconds=0.5))
    assert samples.dtype.name == "float32"
    assert abs(len(samples) - 8000) < 400
    assert 0.1 < float(abs(samples).max()) <= 1.0
    with pytest.raises(VoiceError):
        decode_audio(b"definitely not audio")


@pytest.mark.parametrize(
    "heard, expected",
    [
        ("Hey Jarvis, open the terminal.", (True, "Open the terminal")),
        ("Hey Jarvis!", (True, "")),
        ("Jarvis, what time is it?", (True, "What time is it")),
        ("Um, hey Jarvis, run the tests", (True, "Run the tests")),
        ("OK Jarvis stop", (True, "Stop")),
        ("Hey, Jervis, open Firefox", (True, "Open Firefox")),
        ("I asked Jarvis about it yesterday", (False, "")),
        ("Tell Jarvis hi", (False, "")),
        ("The weather is nice today.", (False, "")),
        ("", (False, "")),
    ],
)
def test_split_wake(heard, expected):
    assert split_wake(heard) == expected


class FakeVoice:
    def __init__(self):
        self.spoken = []

    def status(self):
        return {"stt": {"model": "base.en", "installed": True, "ready": True},
                "tts": {"voice": "test", "installed": True, "ready": True}}

    def transcribe(self, audio):
        if audio == b"bad":
            raise VoiceError("Could not read the recording.")
        return "open the terminal"

    def speak(self, text_):
        self.spoken.append(text_)
        return b"RIFF....WAVE"

    def wake(self, audio):
        heard = audio.decode()
        woken, command = split_wake(heard)
        return {"heard": heard, "wake": woken, "command": command}


def test_server_voice_and_memory_routes(tmp_path):
    jarvis = make_jarvis(tmp_path, FakeClaude())
    jarvis.memory.call({"command": "create", "path": "/memories/user.md", "file_text": "hi"})
    voice = FakeVoice()
    client = TestClient(
        create_app(jarvis, allowed_hosts=frozenset({"testserver"}), inline=True, voice=voice)
    )

    assert client.get("/api/voice/status", headers=HEADERS).json()["stt"]["ready"] is True
    heard = client.post("/api/voice/transcribe", content=b"webm-bytes", headers=HEADERS)
    assert heard.json() == {"text": "open the terminal"}
    assert client.post("/api/voice/transcribe", content=b"bad", headers=HEADERS).status_code == 409
    audio = client.post("/api/voice/speak", json={"text": "Hello"}, headers=HEADERS)
    assert audio.headers["content-type"] == "audio/wav" and audio.content.startswith(b"RIFF")
    assert voice.spoken == ["Hello"]
    woke = client.post("/api/voice/wake", content=b"Hey Jarvis, run the tests", headers=HEADERS)
    assert woke.json() == {"heard": "Hey Jarvis, run the tests", "wake": True, "command": "Run the tests"}
    other = client.post("/api/voice/wake", content=b"just talking", headers=HEADERS).json()
    assert other["wake"] is False

    files = client.get("/api/memory", headers=HEADERS).json()
    assert files["enabled"] and files["files"][0]["path"] == "/memories/user.md"
    bad = client.post("/api/memory/delete", json={"path": "/memories/../x"}, headers=HEADERS)
    assert bad.status_code == 400
    ok = client.post("/api/memory/delete", json={"path": "/memories/user.md"}, headers=HEADERS)
    assert ok.json() == {"ok": True}
    assert client.get("/api/memory", headers=HEADERS).json()["files"] == []

    no_voice = TestClient(create_app(jarvis, allowed_hosts=frozenset({"testserver"}), inline=True))
    assert no_voice.post("/api/voice/speak", json={"text": "x"}, headers=HEADERS).status_code == 409
    assert no_voice.post("/api/voice/wake", content=b"x", headers=HEADERS).status_code == 409
    assert no_voice.get("/api/voice/status", headers=HEADERS).json()["stt"]["ready"] is False
