"""Local speech for Jarvis: Whisper speech-to-text and Piper text-to-speech.

Both run on this laptop's CPU; no audio leaves the machine.

- Speech-to-text uses faster-whisper (MIT), loaded in this process.
- Text-to-speech uses Piper. piper-tts is GPL-3.0, so Jarvis does not import
  it: it runs the separate `piper` program and reads the WAV it writes. Piper
  is an optional install (`pip install piper-tts`); without it the browser's
  own speech synthesis is used.

Models are downloaded once by `python -m jarvis setup-voice` into
<data dir>/models.
"""

from __future__ import annotations

import io
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from jarvis.config import DEFAULT_STT_MODEL, DEFAULT_TTS_VOICE

MAX_AUDIO_BYTES = 25 * 1024 * 1024
MAX_SPOKEN_CHARS = 700


class VoiceError(RuntimeError):
    """Raised when speech-to-text or text-to-speech cannot run."""


def speakable(text: str, limit: int = MAX_SPOKEN_CHARS) -> str:
    """Turn a chat reply into something worth hearing.

    Code blocks are not read out, markdown is stripped, and long replies are
    cut at a sentence boundary.
    """

    has_code = "```" in text
    text = re.sub(r"```.*?(```|$)", " ", text, flags=re.DOTALL)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)  # [label](url) -> label
    text = re.sub(r"https?://\S+", "a link", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"(\*\*|__|~~|\*)", "", text)
    text = re.sub(r"^\s{0,3}(#{1,6}\s+|[-*+]\s+|\d+\.\s+|>\s?)", "", text, flags=re.MULTILINE)
    text = re.sub(r"\|", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    cut = len(text) > limit
    if cut:
        head = text[:limit]
        end = max(head.rfind(". "), head.rfind("! "), head.rfind("? "))
        text = head[: end + 1] if end > limit // 3 else head.rsplit(" ", 1)[0] + "…"
    if has_code or cut:
        text = (text + " The rest is on screen.").strip()
    return text


def decode_audio(data: bytes, sampling_rate: int = 16_000):
    """Decode any container the browser records (WebM/Opus, Ogg, WAV) to mono
    float32 samples at 16 kHz, the input Whisper expects.

    faster-whisper has its own decoder, but 1.2.1 passes an argument that
    PyAV 19 removed, so Jarvis decodes with PyAV's current API itself.
    """

    import av
    import numpy as np

    resampler = av.AudioResampler(format="s16", layout="mono", rate=sampling_rate)
    chunks = []
    try:
        with av.open(io.BytesIO(data), mode="r") as container:
            for frame in container.decode(audio=0):
                for out in resampler.resample(frame):
                    chunks.append(out.to_ndarray().reshape(-1))
            for out in resampler.resample(None):
                chunks.append(out.to_ndarray().reshape(-1))
    except (av.error.FFmpegError, StopIteration, IndexError) as error:
        raise VoiceError(f"Could not read the recording: {error}") from error
    if not chunks:
        raise VoiceError("The recording has no audio.")
    return np.concatenate(chunks).astype(np.float32) / 32768.0


# "Hey Jarvis", "OK Jarvis", "Jarvis," ... and the spellings Whisper sometimes
# produces for the name.
_WAKE = re.compile(
    r"\b(?:(?:hey|hi|hello|okay|ok|yo)[\s,]+)?(?:jarvis|jarvas|jervis|javis|jarvus)\b[\s,.!?:;-]*",
    re.IGNORECASE,
)
# Teaches Whisper the name's spelling without putting the wake phrase itself
# in its mouth (a prompt of "Hey Jarvis" could make noise read as a wake).
WAKE_PROMPT = "The user talks to an assistant named Jarvis."
# Only filler words may come before the name: "um, hey Jarvis" wakes,
# "I asked Jarvis" does not.
_FILLERS = {"um", "uh", "erm", "hmm", "oh", "so", "okay", "ok", "well", "and", "hey", "hi", "yo"}


def split_wake(text: str) -> tuple[bool, str]:
    """(woken, command): whether text starts with the wake phrase, and the rest.

    "Hey Jarvis, open the terminal" -> (True, "open the terminal")
    "Hey Jarvis."                   -> (True, "")
    "I asked Jarvis about it"       -> (False, "")
    """

    match = _WAKE.search(text)
    if match is None:
        return False, ""
    before = [word.strip(" ,.!?;:-").lower() for word in text[: match.start()].split()]
    if any(word and word not in _FILLERS for word in before):
        return False, ""
    command = text[match.end() :].strip(" \t,.!?;:-")
    if command and command[0].islower():
        command = command[0].upper() + command[1:]
    return True, command


class SpeechToText:
    def __init__(self, model_name: str, models_dir: Path):
        self.model_name = model_name
        self.models_dir = Path(models_dir) / "whisper"
        self._model = None
        self._lock = threading.Lock()

    @staticmethod
    def installed() -> bool:
        try:
            import faster_whisper  # noqa: F401
        except ImportError:
            return False
        return True

    def downloaded(self) -> bool:
        if not self.installed():
            return False
        from faster_whisper.utils import download_model

        try:
            download_model(self.model_name, cache_dir=str(self.models_dir), local_files_only=True)
        except Exception:
            return False
        return True

    def download(self) -> None:
        from faster_whisper.utils import download_model

        download_model(self.model_name, cache_dir=str(self.models_dir))

    def _load(self):
        if self._model is None:
            if not self.installed():
                raise VoiceError("Speech-to-text needs faster-whisper: pip install -e '.[voice]'")
            if not self.downloaded():
                raise VoiceError(
                    f"Whisper model {self.model_name!r} is not downloaded. "
                    "Run: python -m jarvis setup-voice"
                )
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_name,
                device="cpu",
                compute_type="int8",
                download_root=str(self.models_dir),
                local_files_only=True,
            )
        return self._model

    def transcribe(self, audio: bytes, prompt: str | None = None) -> str:
        """Transcribe one recording. prompt biases Whisper towards words it
        should expect (used to make it spell "Jarvis" reliably)."""

        if not audio:
            raise VoiceError("No audio received.")
        if len(audio) > MAX_AUDIO_BYTES:
            raise VoiceError("Recording is too long; keep voice messages under a few minutes.")
        with self._lock:  # one transcription at a time on the CPU
            model = self._load()
            samples = decode_audio(audio)
            try:
                segments, _info = model.transcribe(
                    samples,
                    beam_size=1,
                    vad_filter=True,
                    condition_on_previous_text=False,
                    initial_prompt=prompt,
                )
                return " ".join(segment.text.strip() for segment in segments).strip()
            except Exception as error:
                raise VoiceError(f"Could not transcribe the recording: {error}") from error


class TextToSpeech:
    def __init__(self, voice: str, models_dir: Path):
        self.voice = voice
        self.models_dir = Path(models_dir) / "piper"

    @property
    def model_path(self) -> Path:
        return self.models_dir / f"{self.voice}.onnx"

    @staticmethod
    def program() -> str | None:
        beside_python = Path(sys.executable).with_name("piper")
        if beside_python.exists():
            return str(beside_python)
        return shutil.which("piper")

    def installed(self) -> bool:
        return self.program() is not None

    def downloaded(self) -> bool:
        return self.model_path.exists() and self.model_path.with_suffix(".onnx.json").exists()

    def available(self) -> bool:
        return self.installed() and self.downloaded()

    def download(self) -> None:
        if not self.installed():
            raise VoiceError("Piper is not installed: pip install piper-tts")
        self.models_dir.mkdir(parents=True, exist_ok=True)
        completed = subprocess.run(
            [sys.executable, "-m", "piper.download_voices", "--download-dir", str(self.models_dir), self.voice],
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        if completed.returncode != 0 or not self.downloaded():
            raise VoiceError(f"Could not download Piper voice {self.voice}: {completed.stderr.strip()[-500:]}")

    def synthesize(self, text: str) -> bytes:
        if not self.available():
            raise VoiceError("Piper voice is not set up. Run: python -m jarvis setup-voice")
        if not text.strip():
            raise VoiceError("Nothing to say.")
        try:
            completed = subprocess.run(
                [self.program(), "-m", str(self.model_path), "-f", "-"],
                input=text.encode("utf-8"),
                capture_output=True,
                timeout=120,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise VoiceError("Piper took too long to speak.") from error
        if completed.returncode != 0 or not completed.stdout.startswith(b"RIFF"):
            raise VoiceError(f"Piper failed: {completed.stderr.decode(errors='replace').strip()[-300:]}")
        return completed.stdout


class Voice:
    """Speech-to-text and text-to-speech for one Jarvis process."""

    def __init__(self, models_dir: Path, stt_model: str = DEFAULT_STT_MODEL, tts_voice: str = DEFAULT_TTS_VOICE):
        self.models_dir = Path(models_dir)
        self.stt = SpeechToText(stt_model, self.models_dir)
        self.tts = TextToSpeech(tts_voice, self.models_dir)

    def status(self) -> dict:
        return {
            "stt": {
                "model": self.stt.model_name,
                "installed": self.stt.installed(),
                "ready": self.stt.downloaded(),
            },
            "tts": {
                "voice": self.tts.voice,
                "installed": self.tts.installed(),
                "ready": self.tts.available(),
            },
        }

    def transcribe(self, audio: bytes) -> str:
        return self.stt.transcribe(audio)

    def speak(self, text: str) -> bytes:
        return self.tts.synthesize(speakable(text))

    def wake(self, audio: bytes) -> dict:
        """Check one spoken phrase for the wake word."""

        heard = self.stt.transcribe(audio, prompt=WAKE_PROMPT)
        woken, command = split_wake(heard)
        return {"heard": heard, "wake": woken, "command": command}

    def setup(self, log=print) -> int:
        """Download the models. Returns a process exit code."""

        code = 0
        if self.stt.installed():
            log(f"Whisper {self.stt.model_name}: downloading (about 150 MB for base.en)…")
            try:
                self.stt.download()
                log(f"Whisper {self.stt.model_name}: ready in {self.stt.models_dir}")
            except Exception as error:
                log(f"Whisper download failed: {error}")
                code = 1
        else:
            log("Whisper: not installed. Run: pip install -e '.[voice]'")
            code = 1
        if self.tts.installed():
            log(f"Piper {self.tts.voice}: downloading (about 60 MB)…")
            try:
                self.tts.download()
                log(f"Piper {self.tts.voice}: ready in {self.tts.models_dir}")
            except VoiceError as error:
                log(str(error))
                code = 1
        else:
            log(
                "Piper: not installed, so Jarvis will use the browser's voice. For the "
                "better local voice: pip install piper-tts (GPL-3.0, installed separately), "
                "then run setup-voice again."
            )
        return code
