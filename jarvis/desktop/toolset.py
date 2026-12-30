"""The computer toolset (computer_toolset_20260801) driven on this desktop.

Built on the Anthropic SDK's BetaAbstractComputerToolset20260801: the SDK
declares the toolset to the API, parses each member call and renders its
tool_result; this class performs the actions with screen.py and uinput.py.

Approval is decided by Jarvis before a call reaches this class. The SDK's
confirm hook checks that decision again, so no action runs unapproved even
if it is called some other way.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from anthropic.tools import ToolError
from anthropic.tools.computer import (
    BetaAbstractComputerToolset20260801,
    BetaComputerConfirmContext,
    BetaScreenshotResult,
    BetaToolsetCallContext,
)
from PIL import Image

from jarvis.desktop.screen import (
    Frame,
    ScreenError,
    b64,
    capture,
    detect_backend,
    encode_jpeg,
    image_limits,
    resized_size,
    upscaled_size,
)
from jarvis.desktop.uinput import (
    BTN_LEFT,
    BTN_MIDDLE,
    BTN_RIGHT,
    InputError,
    VirtualInput,
    parse_combo,
    uinput_available,
)

OBSERVE_MEMBERS = frozenset({"screenshot", "zoom", "wait"})
INPUT_MEMBERS = (
    "key", "hold_key", "type", "mouse_move", "left_mouse_down", "left_mouse_up",
    "left_click", "left_click_drag", "right_click", "middle_click",
    "double_click", "triple_click", "scroll",
)
MAX_WAIT_SECONDS = 60
MAX_HOLD_SECONDS = 30
MAX_TYPE_CHARS = 20_000


def desktop_available() -> tuple[bool, str]:
    if detect_backend() is None:
        return False, "No screenshot tool found (needs spectacle or grim in a desktop session)."
    return True, "ok"


class DesktopComputer(BetaAbstractComputerToolset20260801):
    def __init__(
        self,
        model: str,
        authorize: Callable[[str], bool],
        stop_event: threading.Event | None = None,
        backend: str | None = None,
        input_driver: Any = None,
        grab: Callable[[], Image.Image] | None = None,
    ):
        self.backend = backend or detect_backend()
        if input_driver is None:
            self.input_ok, self.input_reason = uinput_available()
            input_driver = VirtualInput() if self.input_ok else None
        else:
            self.input_ok, self.input_reason = True, "ok"
        self.input = input_driver
        self._grab = grab or (lambda: capture(self.backend))
        self._limits = image_limits(model)
        self._authorize = authorize
        self._stop = stop_event or threading.Event()
        self.frame: Frame | None = None
        self.latest_jpeg: bytes | None = None  # last full screenshot, for the UI
        self.screenshots = 0
        configs = None if self.input_ok else {name: {"enabled": False} for name in INPUT_MEMBERS}
        super().__init__(configs=configs, confirm=self._confirm)

    # ------------------------------------------------------------------
    def _confirm(self, context: BetaComputerConfirmContext) -> bool:
        tool_use = context.tool_use
        return tool_use is not None and self._authorize(tool_use.id)

    def describe(self, name: str, tool_input: dict) -> str:
        """One line for the approval card."""

        point = tool_input.get("coordinate")
        mods = f" holding {tool_input['text']}" if tool_input.get("text") and name not in ("key", "type", "hold_key") else ""
        where = f" at ({point[0]}, {point[1]})" if point else ""
        if name == "type":
            return f"Type: {tool_input.get('text', '')!r}"
        if name == "key":
            repeat = tool_input.get("repeat") or 1
            return f"Press {tool_input.get('text', '')}" + (f" × {repeat}" if repeat > 1 else "")
        if name == "hold_key":
            return f"Hold {tool_input.get('text', '')} for {tool_input.get('duration')} s"
        if name == "left_click_drag":
            start = tool_input.get("start_coordinate") or ["?", "?"]
            return f"Drag from ({start[0]}, {start[1]}) to ({point[0]}, {point[1]}){mods}"
        if name == "scroll":
            return (
                f"Scroll {tool_input.get('scroll_direction')} "
                f"{tool_input.get('scroll_amount')} click(s){where}{mods}"
            )
        return f"{name.replace('_', ' ').capitalize()}{where}{mods}"

    # ------------------------------------------------------------------
    # helpers
    def _require_frame(self) -> Frame:
        if self.frame is None:
            raise ToolError("Take a screenshot first, so coordinates refer to the current screen.")
        return self.frame

    def _require_input(self) -> VirtualInput:
        if self.input is None:
            raise ToolError(f"Mouse and keyboard control is not set up: {self.input_reason}")
        return self.input

    def _move(self, coordinate: list[int] | None) -> None:
        frame = self._require_frame()
        if coordinate is not None:
            x, y = frame.to_screen(*coordinate)
            self._require_input().move(x, y, frame.screen_size)

    @contextmanager
    def _held(self, combo: str | None) -> Iterator[None]:
        if not combo:
            yield
            return
        driver = self._require_input()
        held = driver.keys_down(parse_combo(combo), self._require_frame().screen_size)
        try:
            yield
        finally:
            driver.keys_up(held)

    def _sleep(self, seconds: float) -> None:
        if self._stop.wait(seconds):
            raise ToolError("Stopped by the user.")

    def _click(self, input: Any, button: int, count: int) -> None:
        try:
            with self._held(getattr(input, "text", None)):
                self._move(input.coordinate)
                frame = self._require_frame()
                self._require_input().click(button, count, frame.screen_size)
        except InputError as error:
            raise ToolError(str(error)) from error

    def _shot(self, image: Image.Image, size: tuple[int, int], full: bool) -> BetaScreenshotResult:
        sent = image if image.size == size else image.resize(size, Image.Resampling.LANCZOS)
        data = encode_jpeg(sent)
        if full:
            self.latest_jpeg = data
            self.screenshots += 1
        return BetaScreenshotResult(data=b64(data), media_type="image/jpeg")

    def _capture(self) -> Image.Image:
        try:
            return self._grab()
        except ScreenError as error:
            raise ToolError(str(error)) from error

    # ------------------------------------------------------------------
    # observe members
    def screenshot(self, context: BetaToolsetCallContext, input: Any) -> BetaScreenshotResult:
        image = self._capture()
        size = resized_size(*image.size, *self._limits)
        self.frame = Frame(image=image, sent_size=size)
        return self._shot(image, size, full=True)

    def zoom(self, context: BetaToolsetCallContext, input: Any) -> BetaScreenshotResult:
        frame = self._require_frame()
        try:
            box = frame.to_screen_box(input.region)
        except ValueError as error:
            raise ToolError(str(error)) from error
        image = self._capture()
        if image.size != frame.screen_size:
            raise ToolError("The screen size changed; take a new screenshot.")
        crop = image.crop(box)
        return self._shot(crop, upscaled_size(*crop.size, *self._limits), full=False)

    def wait(self, context: BetaToolsetCallContext, input: Any) -> None:
        self._sleep(min(max(input.duration, 0), MAX_WAIT_SECONDS))

    # ------------------------------------------------------------------
    # input members
    def left_click(self, context, input) -> None:
        self._click(input, BTN_LEFT, 1)

    def right_click(self, context, input) -> None:
        self._click(input, BTN_RIGHT, 1)

    def middle_click(self, context, input) -> None:
        self._click(input, BTN_MIDDLE, 1)

    def double_click(self, context, input) -> None:
        self._click(input, BTN_LEFT, 2)

    def triple_click(self, context, input) -> None:
        self._click(input, BTN_LEFT, 3)

    def mouse_move(self, context, input) -> None:
        self._move(input.coordinate)

    def left_mouse_down(self, context, input) -> None:
        self._require_input().button(BTN_LEFT, True, self._require_frame().screen_size)

    def left_mouse_up(self, context, input) -> None:
        self._require_input().button(BTN_LEFT, False, self._require_frame().screen_size)

    def left_click_drag(self, context, input) -> None:
        frame = self._require_frame()
        driver = self._require_input()
        start = frame.to_screen(*input.start_coordinate)
        end = frame.to_screen(*input.coordinate)
        try:
            with self._held(getattr(input, "text", None)):
                driver.move(*start, frame.screen_size)
                driver.button(BTN_LEFT, True, frame.screen_size)
                steps = 15
                for step in range(1, steps + 1):
                    time.sleep(0.015)
                    driver.move(
                        round(start[0] + (end[0] - start[0]) * step / steps),
                        round(start[1] + (end[1] - start[1]) * step / steps),
                        frame.screen_size,
                    )
                driver.button(BTN_LEFT, False, frame.screen_size)
        except InputError as error:
            raise ToolError(str(error)) from error

    def scroll(self, context, input) -> None:
        amount = min(max(input.scroll_amount, 1), 50)
        try:
            with self._held(getattr(input, "text", None)):
                self._move(input.coordinate)
                self._require_input().scroll(
                    input.scroll_direction, amount, self._require_frame().screen_size
                )
        except InputError as error:
            raise ToolError(str(error)) from error

    def key(self, context, input) -> None:
        repeat = min(max(input.repeat or 1, 1), 100)
        try:
            self._require_input().press(input.text, self._require_frame().screen_size, repeat)
        except InputError as error:
            raise ToolError(str(error)) from error

    def hold_key(self, context, input) -> None:
        driver = self._require_input()
        try:
            held = driver.keys_down(parse_combo(input.text), self._require_frame().screen_size)
        except InputError as error:
            raise ToolError(str(error)) from error
        try:
            self._sleep(min(max(input.duration, 0), MAX_HOLD_SECONDS))
        finally:
            driver.keys_up(held)

    def type(self, context, input) -> None:
        if len(input.text) > MAX_TYPE_CHARS:
            raise ToolError(f"Text is longer than {MAX_TYPE_CHARS} characters; type it in parts.")
        try:
            self._require_input().type_text(input.text, self._require_frame().screen_size)
        except InputError as error:
            raise ToolError(str(error)) from error

    def close(self) -> None:
        super().close()
        if self.input is not None and hasattr(self.input, "close"):
            self.input.close()
