"""Offline tests for Jarvis screen control: fake screen, fake input device."""

import threading
from types import SimpleNamespace

import pytest
from PIL import Image

from jarvis import Jarvis, JarvisConfig
from jarvis.desktop.screen import Frame, fits, resized_size, upscaled_size
from jarvis.desktop.toolset import DesktopComputer
from jarvis.desktop.uinput import (
    KEY_CODES,
    SHIFT,
    InputError,
    VirtualInput,
    char_to_key,
    parse_combo,
)
from tests.test_jarvis import FakeClaude, reply, text


def screen_call(call_id, name, **tool_input):
    return SimpleNamespace(
        type="tool_use", id=call_id, name=name, input=tool_input, toolset_name="computer"
    )


class FakeInput:
    """Records what the virtual devices would have done."""

    def __init__(self):
        self.log = []
        self.position = None

    def move(self, x, y, size):
        self.log.append(("move", x, y))
        self.position = (x, y)

    def button(self, code, pressed, size):
        self.log.append(("button", code, pressed))

    def click(self, code, count, size):
        self.log.append(("click", code, count))

    def scroll(self, direction, amount, size):
        self.log.append(("scroll", direction, amount))

    def keys_down(self, keys, size):
        self.log.append(("down", [code for code, _ in keys]))
        return [code for code, _ in keys]

    def keys_up(self, held):
        self.log.append(("up", held))

    def press(self, combo, size, repeat=1):
        parse_combo(combo)
        self.log.append(("press", combo, repeat))

    def type_text(self, value, size):
        [char_to_key(c) for c in value]
        self.log.append(("type", value))


SCREEN = (3000, 1500)  # larger than the image limits, so it gets resized


def make_jarvis(workspace, claude, mode="ask"):
    holder = {}
    stop = threading.Event()
    driver = FakeInput()
    computer = DesktopComputer(
        "claude-opus-5-5",
        authorize=lambda call_id: holder["jarvis"]._authorize_screen(call_id),
        stop_event=stop,
        input_driver=driver,
        grab=lambda: Image.new("RGB", SCREEN, "navy"),
    )
    jarvis = Jarvis(JarvisConfig(workspace=workspace), claude_client=claude, computer=computer)
    holder["jarvis"] = jarvis
    jarvis.set_screen_mode(mode)
    return jarvis, driver


@pytest.fixture
def workspace(tmp_path):
    return tmp_path


# ---------------------------------------------------------------- sizing

def test_screenshot_sizes_fit_the_limits():
    assert resized_size(1920, 1080, 2000, 4784) == (1920, 1080)
    width, height = resized_size(*SCREEN, 2000, 4784)
    assert fits(width, height, 2000, 4784) and abs(width / height - 2) < 0.01
    zoom = upscaled_size(200, 100, 2000, 4784)
    assert zoom[0] > 200 and fits(*zoom, 2000, 4784)


def test_frame_maps_coordinates_back_to_the_screen():
    frame = Frame(image=Image.new("RGB", (3000, 1500)), sent_size=(1500, 750))
    assert frame.to_screen(0, 0) == (1, 1)
    assert frame.to_screen(750, 375) == (1501, 751)
    assert frame.to_screen(5000, -4) == (2999, 1)  # clamped onto the screen


def test_key_parsing():
    assert parse_combo("ctrl+shift+Escape") == [(29, False), (42, False), (1, False)]
    assert parse_combo("ctrl+T") == [(29, False), (KEY_CODES["t"], False)]
    assert parse_combo("ctrl++") == [(29, False), (KEY_CODES["="], True)]
    assert parse_combo("Return") == [(28, False)]
    assert char_to_key("A") == (KEY_CODES["a"], True)
    assert char_to_key("?") == (KEY_CODES["/"], True)
    with pytest.raises(InputError):
        parse_combo("hyper+q")
    with pytest.raises(InputError):
        char_to_key("é")


def test_real_driver_holds_shift_only_when_needed():
    sent = []
    driver = VirtualInput()
    driver._keyboard = SimpleNamespace(emit=lambda events: sent.append(events[0]))
    driver._pointer = SimpleNamespace(emit=lambda events: None)
    driver._size = (10, 10)
    driver.KEY_DELAY = 0
    driver.type_text("aB", (10, 10))
    a, b = KEY_CODES["a"], KEY_CODES["b"]
    assert sent == [(1, a, 1), (1, a, 0), (1, SHIFT, 1), (1, b, 1), (1, b, 0), (1, SHIFT, 0)]


# ------------------------------------------------------------ toolset

def test_toolset_declaration():
    computer = DesktopComputer(
        "claude-opus-5-5", authorize=lambda _: True, input_driver=FakeInput(),
        grab=lambda: Image.new("RGB", (100, 100)),
    )
    entry = computer.to_dict()
    assert entry["type"] == "computer_toolset_20260801"
    assert "name" not in entry
    assert entry["configs"] == {"cursor_position": {"enabled": False}}


def test_confirm_hook_refuses_calls_jarvis_did_not_clear():
    computer = DesktopComputer(
        "claude-opus-5-5", authorize=lambda _: False, input_driver=FakeInput(),
        grab=lambda: Image.new("RGB", (100, 100)),
    )
    result = computer.tool_result(screen_call("x", "screenshot"))
    assert result["is_error"] is True and result["toolset_name"] == "computer"


# ------------------------------------------------------- orchestration

def test_first_message_announces_screen_mode(workspace):
    claude = FakeClaude(reply(text("ok")), reply(text("ok")))
    jarvis, _ = make_jarvis(workspace, claude, mode="off")
    jarvis.send("hi")
    first = claude.requests[0]["messages"][0]["content"]
    assert first[0]["text"].startswith("[Jarvis] Screen control is off")
    assert claude.requests[0]["tools"][-1]["type"] == "computer_toolset_20260801"
    assert "computer tools" in claude.requests[0]["system"]

    jarvis.send("again")  # unchanged mode is not repeated
    assert len(claude.requests[1]["messages"][-1]["content"]) == 1


def test_ask_mode_screenshot_runs_and_click_waits_for_approval(workspace):
    claude = FakeClaude(
        reply(screen_call("s1", "screenshot")),
        reply(text("I see a blue screen."), screen_call("c1", "left_click", coordinate=[100, 50])),
        reply(text("Clicked.")),
    )
    jarvis, driver = make_jarvis(workspace, claude, mode="ask")
    result = jarvis.send("click the corner")

    assert result["status"] == "awaiting_approval"
    shot_result = claude.requests[1]["messages"][-1]["content"][0]
    assert shot_result["toolset_name"] == "computer"
    image = next(b for b in shot_result["content"] if b["type"] == "image")
    assert image["source"]["media_type"] == "image/jpeg"
    assert any(e["kind"] == "screenshot" for e in result["events"])
    assert jarvis.computer.latest_jpeg is not None
    pending = result["pending"][0]
    assert pending["computer"] and pending["preview"] == "Left click at (100, 50)"
    assert driver.log == []  # nothing clicked yet

    result = jarvis.decide({"c1": True})
    assert result["status"] == "done"
    sent_w, _ = jarvis.computer.frame.sent_size
    expected = jarvis.computer.frame.to_screen(100, 50)
    assert driver.log == [("move", *expected), ("click", 0x110, 1)]
    assert sent_w < SCREEN[0]  # coordinates were scaled from the resized image
    click_result = claude.requests[2]["messages"][-1]["content"][0]
    assert click_result["toolset_name"] == "computer" and not click_result.get("is_error")


def test_declined_screen_action(workspace):
    claude = FakeClaude(
        reply(screen_call("s1", "screenshot"), screen_call("t1", "type", text="hello")),
        reply(text("OK.")),
    )
    jarvis, driver = make_jarvis(workspace, claude, mode="ask")
    jarvis.send("type hello")
    jarvis.decide({"t1": False})
    results = claude.requests[1]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["s1", "t1"]
    assert results[1]["is_error"] and results[1]["toolset_name"] == "computer"
    assert driver.log == []


def test_auto_mode_runs_actions_without_approval(workspace):
    claude = FakeClaude(
        reply(
            screen_call("s1", "screenshot"),
            screen_call("k1", "key", text="ctrl+l"),
            screen_call("t1", "type", text="flybrain\n"),
        ),
        reply(text("Done.")),
    )
    jarvis, driver = make_jarvis(workspace, claude, mode="auto")
    assert jarvis.send("search")["status"] == "done"
    assert ("press", "ctrl+l", 1) in driver.log and ("type", "flybrain\n") in driver.log


def test_off_mode_refuses_screen_calls(workspace):
    claude = FakeClaude(reply(screen_call("s1", "screenshot")), reply(text("It is off.")))
    jarvis, _ = make_jarvis(workspace, claude, mode="off")
    jarvis.send("look at my screen")
    result = claude.requests[1]["messages"][-1]["content"][0]
    assert result["is_error"] and "off" in result["content"]
    assert result["toolset_name"] == "computer"
    assert jarvis.computer.screenshots == 0


def test_failed_action_skips_the_rest_of_the_batch(workspace):
    claude = FakeClaude(
        reply(screen_call("c1", "left_click", coordinate=[1, 1]), screen_call("t1", "type", text="x")),
        reply(text("Need a screenshot first.")),
    )
    jarvis, driver = make_jarvis(workspace, claude, mode="auto")
    jarvis.send("click")
    first, second = claude.requests[1]["messages"][-1]["content"]
    assert first["is_error"] and "screenshot first" in str(first["content"])
    assert second["is_error"] and second["content"].startswith("Not executed")
    assert driver.log == []


def test_stop_ends_the_turn(workspace):
    class StopAfterFirst(FakeClaude):
        def _create(self, **params):
            response = super()._create(**params)
            jarvis.request_stop()
            return response

    claude = StopAfterFirst(
        reply(screen_call("s1", "screenshot"), screen_call("s2", "screenshot")),
        reply(text("never sent")),
    )
    jarvis, _ = make_jarvis(workspace, claude, mode="auto")
    result = jarvis.send("keep looking")
    assert result["status"] == "stopped"
    assert len(claude.requests) == 1
    results = jarvis.messages[-1]["content"]
    assert all(r["is_error"] and r["toolset_name"] == "computer" for r in results)
    assert jarvis.computer.screenshots == 0
