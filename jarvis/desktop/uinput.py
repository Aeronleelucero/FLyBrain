"""Virtual keyboard and pointer through Linux /dev/uinput (pure Python).

Wayland compositors do not let programs move the mouse or type into other
windows, but they accept input devices. This module creates two:

- a keyboard, and
- an absolute pointer (like a virtual machine's tablet: absolute X/Y axes,
  three buttons and a wheel). The compositor maps its axes onto the whole
  desktop, so a click lands exactly where requested, with no pointer
  acceleration involved.

It needs write access to /dev/uinput; see jarvis/desktop/setup-uinput.sh.
Typing goes through key codes and assumes a US keyboard layout.
"""

from __future__ import annotations

import fcntl
import os
import struct
import time

# --- linux/input-event-codes.h -------------------------------------------
EV_SYN, EV_KEY, EV_REL, EV_ABS = 0x00, 0x01, 0x02, 0x03
SYN_REPORT = 0
REL_HWHEEL, REL_WHEEL = 0x06, 0x08
ABS_X, ABS_Y = 0x00, 0x01
BTN_LEFT, BTN_RIGHT, BTN_MIDDLE = 0x110, 0x111, 0x112
BUS_VIRTUAL = 0x06

# --- linux/uinput.h --------------------------------------------------------
UI_DEV_CREATE = 0x5501
UI_DEV_DESTROY = 0x5502
UI_SET_EVBIT = 0x40045564
UI_SET_KEYBIT = 0x40045565
UI_SET_RELBIT = 0x40045566
UI_SET_ABSBIT = 0x40045567
ABS_CNT = 0x40
UINPUT_PATH = "/dev/uinput"

# struct input_event on 64-bit Linux: timeval (2 x long), u16 type, u16 code, s32 value
_EVENT = struct.Struct("llHHi")

KEY_CODES: dict[str, int] = {
    "escape": 1, "esc": 1,
    "1": 2, "2": 3, "3": 4, "4": 5, "5": 6, "6": 7, "7": 8, "8": 9, "9": 10, "0": 11,
    "minus": 12, "-": 12, "equal": 13, "=": 13,
    "backspace": 14, "tab": 15,
    "q": 16, "w": 17, "e": 18, "r": 19, "t": 20, "y": 21, "u": 22, "i": 23, "o": 24, "p": 25,
    "bracketleft": 26, "[": 26, "bracketright": 27, "]": 27,
    "return": 28, "enter": 28, "kp_enter": 96,
    "ctrl": 29, "control": 29, "ctrl_l": 29, "control_l": 29,
    "a": 30, "s": 31, "d": 32, "f": 33, "g": 34, "h": 35, "j": 36, "k": 37, "l": 38,
    "semicolon": 39, ";": 39, "apostrophe": 40, "'": 40, "grave": 41, "`": 41,
    "shift": 42, "shift_l": 42, "backslash": 43, "\\": 43,
    "z": 44, "x": 45, "c": 46, "v": 47, "b": 48, "n": 49, "m": 50,
    "comma": 51, ",": 51, "period": 52, ".": 52, "slash": 53, "/": 53,
    "shift_r": 54, "kp_multiply": 55,
    "alt": 56, "alt_l": 56, "space": 57, " ": 57, "caps_lock": 58, "capslock": 58,
    "f1": 59, "f2": 60, "f3": 61, "f4": 62, "f5": 63, "f6": 64, "f7": 65, "f8": 66,
    "f9": 67, "f10": 68, "num_lock": 69, "scroll_lock": 70, "f11": 87, "f12": 88,
    "ctrl_r": 97, "control_r": 97, "print": 99, "sysrq": 99, "alt_r": 100, "altgr": 100,
    "home": 102, "up": 103, "page_up": 104, "pageup": 104, "prior": 104,
    "left": 105, "right": 106, "end": 107, "down": 108,
    "page_down": 109, "pagedown": 109, "next": 109,
    "insert": 110, "delete": 111, "del": 111,
    "xf86audiomute": 113, "xf86audiolowervolume": 114, "xf86audioraisevolume": 115,
    "pause": 119,
    "super": 125, "super_l": 125, "meta": 125, "win": 125, "cmd": 125, "super_r": 126,
    "menu": 127,
    "xf86audionext": 163, "xf86audioplay": 164, "xf86audioprev": 165,
}

# US layout: characters that need shift, and the unshifted key that makes them.
_SHIFTED = {
    "!": "1", "@": "2", "#": "3", "$": "4", "%": "5", "^": "6", "&": "7", "*": "8",
    "(": "9", ")": "0", "_": "-", "+": "=", "{": "[", "}": "]", "|": "\\",
    ":": ";", '"': "'", "~": "`", "<": ",", ">": ".", "?": "/",
}
KEY_ALIASES = {"plus": "+", "underscore": "_", "asterisk": "*", "at": "@"}
SHIFT = KEY_CODES["shift"]


class InputError(RuntimeError):
    """Raised for input the driver cannot produce."""


def char_to_key(char: str) -> tuple[int, bool]:
    """(key code, needs shift) for one character on a US layout."""

    if char == "\n":
        return KEY_CODES["return"], False
    if char == "\t":
        return KEY_CODES["tab"], False
    if "A" <= char <= "Z":
        return KEY_CODES[char.lower()], True
    if char in _SHIFTED:
        return KEY_CODES[_SHIFTED[char]], True
    if char in KEY_CODES and len(char) == 1:
        return KEY_CODES[char], False
    raise InputError(
        f"Cannot type {char!r}: only US-keyboard ASCII characters can be typed."
    )


def parse_combo(combo: str) -> list[tuple[int, bool]]:
    """Parse 'ctrl+shift+t' into key codes (with shift flags), modifiers first."""

    combo = combo.strip()
    if combo == "+":
        names = ["+"]
    elif combo.endswith("++"):  # "ctrl++" means ctrl and the + key
        names = combo[:-2].split("+") + ["+"]
    else:
        names = combo.split("+")
    if not combo or any(not name.strip() for name in names):
        raise InputError(f"Invalid key combination: {combo!r}.")
    keys = []
    for name in (name.strip() for name in names):
        key = KEY_ALIASES.get(name.lower(), name)
        if len(key) == 1:
            # Key names are case-insensitive: "ctrl+T" is ctrl+t.
            keys.append(char_to_key(key.lower() if key.isalpha() else key))
        elif key.lower() in KEY_CODES:
            keys.append((KEY_CODES[key.lower()], False))
        else:
            raise InputError(f"Unknown key name: {name!r}.")
    return keys


class _Device:
    def __init__(self, name: str, keys: list[int], rel: list[int], absolute: dict[int, int]):
        self.fd = os.open(UINPUT_PATH, os.O_WRONLY | os.O_NONBLOCK)
        try:
            if keys:
                fcntl.ioctl(self.fd, UI_SET_EVBIT, EV_KEY)
                for code in keys:
                    fcntl.ioctl(self.fd, UI_SET_KEYBIT, code)
            if rel:
                fcntl.ioctl(self.fd, UI_SET_EVBIT, EV_REL)
                for code in rel:
                    fcntl.ioctl(self.fd, UI_SET_RELBIT, code)
            absmax = [0] * ABS_CNT
            if absolute:
                fcntl.ioctl(self.fd, UI_SET_EVBIT, EV_ABS)
                for code, maximum in absolute.items():
                    fcntl.ioctl(self.fd, UI_SET_ABSBIT, code)
                    absmax[code] = maximum
            # struct uinput_user_dev: name[80], input_id, ff_effects_max,
            # absmax[64], absmin[64], absfuzz[64], absflat[64]
            header = struct.pack(
                "80sHHHHi", name.encode()[:79], BUS_VIRTUAL, 0x1209, 0x4A56, 1, 0
            )
            zeros = struct.pack(f"{ABS_CNT}i", *([0] * ABS_CNT))
            os.write(
                self.fd,
                header + struct.pack(f"{ABS_CNT}i", *absmax) + zeros * 3,
            )
            fcntl.ioctl(self.fd, UI_DEV_CREATE)
        except Exception:
            os.close(self.fd)
            raise

    def emit(self, events: list[tuple[int, int, int]]) -> None:
        payload = b"".join(_EVENT.pack(0, 0, t, c, v) for t, c, v in events)
        payload += _EVENT.pack(0, 0, EV_SYN, SYN_REPORT, 0)
        os.write(self.fd, payload)

    def close(self) -> None:
        try:
            fcntl.ioctl(self.fd, UI_DEV_DESTROY)
        finally:
            os.close(self.fd)


def uinput_available() -> tuple[bool, str]:
    if not os.path.exists(UINPUT_PATH):
        return False, "/dev/uinput does not exist (load the uinput kernel module)."
    if not os.access(UINPUT_PATH, os.W_OK):
        return False, (
            "No write access to /dev/uinput. Run: sudo bash jarvis/desktop/setup-uinput.sh"
        )
    return True, "ok"


class VirtualInput:
    """Keyboard and absolute pointer sized to the screen in physical pixels."""

    KEY_DELAY = 0.012
    CLICK_GAP = 0.08

    def __init__(self):
        self._keyboard: _Device | None = None
        self._pointer: _Device | None = None
        self._size: tuple[int, int] | None = None
        self.position: tuple[int, int] | None = None

    # ---- devices ------------------------------------------------------
    def _ensure(self, screen_size: tuple[int, int]) -> None:
        created = False
        if self._keyboard is None:
            self._keyboard = _Device("Jarvis virtual keyboard", list(range(1, 249)), [], {})
            created = True
        if self._pointer is None or self._size != screen_size:
            if self._pointer is not None:
                self._pointer.close()
            width, height = screen_size
            self._pointer = _Device(
                "Jarvis virtual pointer",
                [BTN_LEFT, BTN_RIGHT, BTN_MIDDLE],
                [REL_WHEEL, REL_HWHEEL],
                {ABS_X: width - 1, ABS_Y: height - 1},
            )
            self._size = screen_size
            created = True
        if created:
            time.sleep(0.6)  # give the compositor time to pick up the new devices

    def close(self) -> None:
        for device in (self._keyboard, self._pointer):
            if device is not None:
                device.close()
        self._keyboard = self._pointer = None

    # ---- pointer ------------------------------------------------------
    def move(self, x: int, y: int, screen_size: tuple[int, int]) -> None:
        self._ensure(screen_size)
        self._pointer.emit([(EV_ABS, ABS_X, x), (EV_ABS, ABS_Y, y)])
        self.position = (x, y)

    def button(self, code: int, pressed: bool, screen_size: tuple[int, int]) -> None:
        self._ensure(screen_size)
        self._pointer.emit([(EV_KEY, code, 1 if pressed else 0)])

    def click(self, code: int, count: int, screen_size: tuple[int, int]) -> None:
        for index in range(count):
            if index:
                time.sleep(self.CLICK_GAP)
            self.button(code, True, screen_size)
            time.sleep(0.02)
            self.button(code, False, screen_size)

    def scroll(self, direction: str, amount: int, screen_size: tuple[int, int]) -> None:
        self._ensure(screen_size)
        axis, step = {
            "up": (REL_WHEEL, 1), "down": (REL_WHEEL, -1),
            "right": (REL_HWHEEL, 1), "left": (REL_HWHEEL, -1),
        }[direction]
        for _ in range(amount):
            self._pointer.emit([(EV_REL, axis, step)])
            time.sleep(0.03)

    # ---- keyboard -----------------------------------------------------
    def keys_down(self, keys: list[tuple[int, bool]], screen_size: tuple[int, int]) -> list[int]:
        self._ensure(screen_size)
        held: list[int] = []
        for code, shift in keys:
            for item in ([SHIFT] if shift and SHIFT not in held else []) + [code]:
                if item not in held:
                    self._keyboard.emit([(EV_KEY, item, 1)])
                    held.append(item)
                    time.sleep(self.KEY_DELAY)
        return held

    def keys_up(self, held: list[int]) -> None:
        for code in reversed(held):
            self._keyboard.emit([(EV_KEY, code, 0)])
            time.sleep(self.KEY_DELAY)

    def press(self, combo: str, screen_size: tuple[int, int], repeat: int = 1) -> None:
        keys = parse_combo(combo)
        for _ in range(repeat):
            self.keys_up(self.keys_down(keys, screen_size))

    def type_text(self, text: str, screen_size: tuple[int, int]) -> None:
        strokes = [char_to_key(char) for char in text]  # validate everything first
        for stroke in strokes:
            self.keys_up(self.keys_down([stroke], screen_size))
