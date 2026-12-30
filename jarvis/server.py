"""Local web server for the Jarvis UI.

Jarvis can run shell commands and drive the desktop, so the server only
accepts requests that:
- arrive with a loopback Host header (blocks DNS-rebinding attacks), and
- for every /api/ request, carry the X-Jarvis-Client header. Browsers cannot add a
  custom header cross-origin without a CORS preflight, which this server
  never grants, so other websites cannot drive Jarvis.

A turn runs in a background thread; the UI polls /api/events for progress
and can call /api/stop at any time.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from jarvis.autostart import Autostart, AutostartError
from jarvis.orchestrator import Jarvis
from jarvis.settings import SettingsError, SettingsStore
from jarvis.voice import MAX_AUDIO_BYTES, Voice, VoiceError

STATIC_DIR = Path(__file__).parent / "static"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
CLIENT_HEADER = "x-jarvis-client"


class ChatRequest(BaseModel):
    text: str = Field(min_length=1, max_length=200_000)
    mode: Literal["claude", "qwen"] = "claude"


class DecideRequest(BaseModel):
    decisions: dict[str, bool]


class ScreenModeRequest(BaseModel):
    mode: Literal["off", "ask", "auto"]


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20_000)


class MemoryDeleteRequest(BaseModel):
    path: str = Field(min_length=1, max_length=1_000)


class SettingsUpdate(BaseModel):
    # A string sets the value ("" removes it); null leaves it unchanged.
    values: dict[str, str | None]


class AutostartRequest(BaseModel):
    enabled: bool


def _hostname(host_header: str) -> str:
    if host_header.startswith("["):  # [::1]:8765
        return host_header[1:].split("]", 1)[0]
    return host_header.rsplit(":", 1)[0] if host_header.count(":") == 1 else host_header


class TurnRunner:
    """Runs one Jarvis turn at a time, in the background or inline (tests)."""

    def __init__(self, inline: bool = False):
        self.inline = inline
        self._thread: threading.Thread | None = None
        self._guard = threading.Lock()
        self.last_status: str | None = None

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, work: Callable[[], dict]) -> bool:
        with self._guard:
            if self.busy:
                return False

            def run() -> None:
                self.last_status = work()["status"]

            if self.inline:
                run()
            else:
                self._thread = threading.Thread(target=run, name="jarvis-turn", daemon=True)
                self._thread.start()
            return True


def create_app(
    jarvis: Jarvis,
    allowed_hosts: frozenset[str] = LOOPBACK_HOSTS,
    inline: bool = False,
    voice: Voice | None = None,
    settings: SettingsStore | None = None,
    autostart: Autostart | None = None,
    restart: Callable[[], None] | None = None,
) -> FastAPI:
    app = FastAPI(title="Jarvis", docs_url=None, redoc_url=None)
    runner = TurnRunner(inline=inline)

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        host = _hostname(request.headers.get("host", ""))
        if host not in allowed_hosts:
            return JSONResponse({"detail": "Host not allowed."}, status_code=403)
        # Every API call, GETs included (screenshots, transcript), needs the
        # header; only the HTML page itself can be fetched without it.
        if request.url.path.startswith("/api/") and request.headers.get(CLIENT_HEADER) != "1":
            return JSONResponse({"detail": "Missing X-Jarvis-Client header."}, status_code=403)
        return await call_next(request)

    def busy_response() -> JSONResponse:
        return JSONResponse({"detail": "Jarvis is busy with a turn."}, status_code=409)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    @app.get("/icon.svg")
    def icon() -> Response:
        return Response((STATIC_DIR / "icon.svg").read_bytes(), media_type="image/svg+xml")

    @app.get("/api/status")
    def status() -> dict:
        return {**jarvis.status(), "busy": runner.busy}

    @app.get("/api/events")
    def events(since: int = Query(0, ge=0), epoch: int = Query(0, ge=0)) -> dict:
        if epoch != jarvis.epoch:
            since = 0  # the conversation was reset; resend from the start
        transcript = jarvis.transcript
        busy = runner.busy
        return {
            "epoch": jarvis.epoch,
            "events": transcript[since:],
            "next": len(transcript),
            "busy": busy,
            "status": runner.last_status,
            "pending": [] if busy else jarvis.status()["pending"],
            "screen": jarvis.status()["screen"],
        }

    @app.post("/api/chat")
    def chat(body: ChatRequest):
        if not runner.start(lambda: jarvis.send(body.text, mode=body.mode)):
            return busy_response()
        return {"started": True}

    @app.post("/api/decide")
    def decide(body: DecideRequest):
        if not runner.start(lambda: jarvis.decide(body.decisions)):
            return busy_response()
        return {"started": True}

    @app.post("/api/stop")
    def stop() -> dict:
        jarvis.request_stop()
        return {"ok": True}

    @app.post("/api/screen-mode")
    def screen_mode(body: ScreenModeRequest):
        if jarvis.computer is None and body.mode != "off":
            return JSONResponse(
                {"detail": "Screen control is not available in this session."}, status_code=409
            )
        jarvis.set_screen_mode(body.mode)
        return {"mode": jarvis.screen_mode}

    @app.post("/api/reset")
    def reset():
        if runner.busy:
            return busy_response()
        jarvis.reset()
        return {"ok": True, "epoch": jarvis.epoch}

    @app.get("/api/screen/latest")
    def latest_screen() -> Response:
        data = jarvis.computer.latest_jpeg if jarvis.computer is not None else None
        if data is None:
            return Response(status_code=404)
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    # ---- voice ----------------------------------------------------------
    @app.get("/api/voice/status")
    def voice_status() -> dict:
        if voice is None:
            return {"stt": {"ready": False}, "tts": {"ready": False}}
        return voice.status()

    @app.post("/api/voice/transcribe")
    async def transcribe(request: Request):
        if voice is None:
            return JSONResponse({"detail": "Voice is not set up."}, status_code=409)
        audio = await request.body()
        if len(audio) > MAX_AUDIO_BYTES:
            return JSONResponse({"detail": "Recording is too long."}, status_code=413)
        try:
            from starlette.concurrency import run_in_threadpool

            text = await run_in_threadpool(voice.transcribe, audio)
        except VoiceError as error:
            return JSONResponse({"detail": str(error)}, status_code=409)
        return {"text": text}

    @app.post("/api/voice/wake")
    async def wake(request: Request):
        """Check one phrase the browser's voice detector cut out for "Hey Jarvis"."""

        if voice is None:
            return JSONResponse({"detail": "Voice is not set up."}, status_code=409)
        audio = await request.body()
        if len(audio) > MAX_AUDIO_BYTES:
            return JSONResponse({"detail": "Recording is too long."}, status_code=413)
        try:
            from starlette.concurrency import run_in_threadpool

            return await run_in_threadpool(voice.wake, audio)
        except VoiceError as error:
            return JSONResponse({"detail": str(error)}, status_code=409)

    @app.post("/api/voice/speak")
    def speak(body: SpeakRequest):
        if voice is None:
            return JSONResponse({"detail": "Voice is not set up."}, status_code=409)
        try:
            audio = voice.speak(body.text)
        except VoiceError as error:
            return JSONResponse({"detail": str(error)}, status_code=409)
        return Response(audio, media_type="audio/wav", headers={"Cache-Control": "no-store"})

    # ---- memory ---------------------------------------------------------
    @app.get("/api/memory")
    def memories() -> dict:
        return {"enabled": jarvis.memory is not None, "files": jarvis.list_memories()}

    @app.post("/api/memory/delete")
    def delete_memory(body: MemoryDeleteRequest):
        if runner.busy:
            return busy_response()
        try:
            jarvis.delete_memory(body.path)
        except Exception as error:
            message = str(getattr(error, "content", None) or error)
            return JSONResponse({"detail": message}, status_code=400)
        return {"ok": True}

    # ---- settings, login start, restart -----------------------------------
    @app.get("/api/settings")
    def get_settings():
        if settings is None:
            return JSONResponse({"detail": "Settings are not available."}, status_code=409)
        return {**settings.view(), "can_restart": restart is not None}

    @app.post("/api/settings")
    def save_settings(body: SettingsUpdate):
        if settings is None:
            return JSONResponse({"detail": "Settings are not available."}, status_code=409)
        try:
            view = settings.update(body.values)
        except SettingsError as error:
            return JSONResponse({"detail": str(error)}, status_code=400)
        return {**view, "can_restart": restart is not None}

    @app.get("/api/autostart")
    def autostart_status() -> dict:
        if autostart is None:
            return {"supported": False, "reason": "Not available in this session."}
        return autostart.status()

    @app.post("/api/autostart")
    def set_autostart(body: AutostartRequest):
        if autostart is None:
            return JSONResponse({"detail": "Not available in this session."}, status_code=409)
        try:
            if body.enabled:
                if settings is not None:
                    # The login service starts in your home folder; keep this workspace.
                    settings.setdefault("JARVIS_WORKSPACE", str(jarvis.config.workspace))
                return autostart.enable()
            return autostart.disable()
        except (AutostartError, SettingsError, OSError) as error:
            return JSONResponse({"detail": str(error)}, status_code=409)

    @app.post("/api/restart")
    def restart_jarvis():
        if restart is None:
            return JSONResponse({"detail": "Restart is not available."}, status_code=409)
        if runner.busy:
            return busy_response()
        restart()
        return {"ok": True}

    @app.get("/api/qwen/health")
    def qwen_health() -> dict:
        if jarvis.qwen is None:
            return {"ok": False, "error": "QWEN_BASE_URL is not set."}
        return jarvis.qwen.health()

    return app
