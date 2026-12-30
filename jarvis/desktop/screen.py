"""Screen capture and image sizing for the computer toolset.

The computer toolset rejects screenshots larger than the model's image
limits instead of shrinking them, so every image is resized here first.
Claude's click coordinates are then in the resized image's pixel space and
are scaled back to screen pixels by the input driver.
"""

from __future__ import annotations

import base64
import io
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass

from PIL import Image

# Claude 4.7 and later process images up to 2576 px / 4784 visual tokens;
# older models up to 1568 px / 1568 tokens. Screenshots are also kept at
# 2000 px or less per side, as Anthropic recommends for computer use.
HIGH_RES = (2576, 4784)
STANDARD_RES = (1568, 1568)
COMPUTER_USE_MAX_EDGE = 2000
_STANDARD_MODELS = ("claude-haiku-4-5", "claude-sonnet-4-6", "claude-opus-4-6", "claude-sonnet-4-5")

JPEG_QUALITY = 85


def image_limits(model: str) -> tuple[int, int]:
    edge, tokens = STANDARD_RES if model.startswith(_STANDARD_MODELS) else HIGH_RES
    return min(edge, COMPUTER_USE_MAX_EDGE), tokens


def fits(width: int, height: int, max_edge: int, max_tokens: int) -> bool:
    return (
        math.ceil(width / 28) * 28 <= max_edge
        and math.ceil(height / 28) * 28 <= max_edge
        and math.ceil(width / 28) * math.ceil(height / 28) <= max_tokens
    )


def resized_size(width: int, height: int, max_edge: int, max_tokens: int) -> tuple[int, int]:
    """The largest aspect-preserving size that fits the limits (no upscaling)."""

    if fits(width, height, max_edge, max_tokens):
        return width, height
    if height > width:
        h, w = resized_size(height, width, max_edge, max_tokens)
        return w, h
    aspect = width / height
    lo, hi = 1, width
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if fits(mid, max(round(mid / aspect), 1), max_edge, max_tokens):
            lo = mid
        else:
            hi = mid
    return lo, max(round(lo / aspect), 1)


def upscaled_size(width: int, height: int, max_edge: int, max_tokens: int) -> tuple[int, int]:
    """The largest aspect-preserving size within the limits, upscaling if needed."""

    scale = max_edge / max(width, height)
    big_w, big_h = max(round(width * scale), 1), max(round(height * scale), 1)
    return resized_size(big_w, big_h, max_edge, max_tokens)


class ScreenError(RuntimeError):
    """Raised when no screenshot backend works in this session."""


def detect_backend() -> str | None:
    """Return the screenshot command available in this desktop session."""

    if os.environ.get("WAYLAND_DISPLAY") or os.environ.get("DISPLAY"):
        if shutil.which("spectacle"):
            return "spectacle"
        if shutil.which("grim"):
            return "grim"
    return None


def capture(backend: str, timeout: float = 15.0) -> Image.Image:
    """Capture all screens as one RGB image, in physical pixels."""

    with tempfile.TemporaryDirectory(prefix="jarvis-shot-") as folder:
        path = os.path.join(folder, "screen.png")
        if backend == "spectacle":
            # -b background (no window), -n no notification, -f all screens
            command = ["spectacle", "-b", "-n", "-f", "-o", path]
        elif backend == "grim":
            command = ["grim", path]
        else:
            raise ScreenError(f"Unknown screenshot backend: {backend}")
        try:
            completed = subprocess.run(
                command, capture_output=True, text=True, timeout=timeout, check=False
            )
        except subprocess.TimeoutExpired as error:
            raise ScreenError(f"{backend} timed out taking a screenshot.") from error
        if completed.returncode != 0 or not os.path.exists(path):
            raise ScreenError(
                f"{backend} could not take a screenshot: "
                f"{(completed.stderr or completed.stdout).strip()[:300]}"
            )
        with Image.open(path) as image:
            return image.convert("RGB")


@dataclass
class Frame:
    """One screenshot: the physical-pixel image and the size Claude sees."""

    image: Image.Image
    sent_size: tuple[int, int]

    @property
    def screen_size(self) -> tuple[int, int]:
        return self.image.size

    def to_screen(self, x: int, y: int) -> tuple[int, int]:
        """Map a point in the sent image to physical screen pixels."""

        sent_w, sent_h = self.sent_size
        screen_w, screen_h = self.screen_size
        x = min(max(x, 0), sent_w - 1)
        y = min(max(y, 0), sent_h - 1)
        return (
            min(int((x + 0.5) * screen_w / sent_w), screen_w - 1),
            min(int((y + 0.5) * screen_h / sent_h), screen_h - 1),
        )

    def to_screen_box(self, region: list[int]) -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = region
        if x1 <= x0 or y1 <= y0:
            raise ValueError("region must be [x0, y0, x1, y1] with x1 > x0 and y1 > y0.")
        left, top = self.to_screen(x0, y0)
        right, bottom = self.to_screen(x1, y1)
        return left, top, max(right, left + 1), max(bottom, top + 1)


def encode_jpeg(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    return buffer.getvalue()


def b64(data: bytes) -> str:
    return base64.standard_b64encode(data).decode("ascii")
