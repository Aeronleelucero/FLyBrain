# Jarvis

A local assistant with a web UI. Claude plans and calls tools; your Qwen
server is available as a second model; FlyCoder's actions are the hands.

```text
browser UI ──► jarvis.server (127.0.0.1 only) ──► Jarvis orchestrator
                                                    ├─ Claude (Anthropic API, tool loop)
                                                    ├─ Qwen (OpenAI-compatible server)
                                                    ├─ tools: FlyCoder files/tests, shell
                                                    ├─ computer toolset: screenshots, mouse, keyboard
                                                    └─ memory tool: notes kept between conversations
browser mic/speaker ◄──► Whisper (speech-to-text) / Piper (voice), on this laptop
```

## Setup

The quickest way: `run-jarvis.sh` creates `.venv` if needed, installs the
dependencies the first time, and starts Jarvis from any folder:

```bash
cd ~/repos/flybrain
./run-jarvis.sh setup-voice      # once, for voice
./run-jarvis.sh window           # starts the server and opens the Jarvis window
```

Then open **Settings** in the window, paste your Claude API key (and your Qwen
server, if you use it), **Save** and **Restart Jarvis**. Settings are kept in
`~/.config/jarvis/env` (mode 0600, readable only by you), so you enter them
once. Environment variables still work and win over the file.

The workspace is `--workspace` if you pass it, otherwise the folder in
Settings, otherwise the folder you started Jarvis from.

### Start with the laptop

Tick **Start Jarvis when I log in** in Settings (or run
`./run-jarvis.sh autostart on`). From then on, logging in:

1. starts the server as a systemd user service (`jarvis.service`), which
   restarts it if it crashes, and
2. opens Jarvis in its own app window.

The window is a Brave/Chromium/Chrome app window with its own profile in
`~/.local/share/jarvis/browser`. Allow the microphone the first time and tick
**“Hey Jarvis”** once in that window; both are remembered. The window can sit
in the background and keeps listening, but closing it stops the wake word.
Reopen it from **Jarvis** in the application menu or with
`./run-jarvis.sh window`.

Nothing needs sudo; the files are in your home folder:
`~/.config/systemd/user/jarvis.service`, `~/.config/autostart/jarvis.desktop`
and `~/.local/share/applications/jarvis.desktop`.

```bash
systemctl --user status jarvis         # is it running?
journalctl --user -u jarvis -f         # its output
systemctl --user restart jarvis        # restart (Settings › Restart Jarvis does the same)
./run-jarvis.sh autostart off          # stop starting at login
./run-jarvis.sh uninstall              # remove the service, login entry and menu entry
```

While the service runs, `./run-jarvis.sh` in a terminal says Jarvis is already
running instead of starting a second copy. To use another port, run
`./run-jarvis.sh autostart on --port 8800`; the service and the window both
use that port.

### By hand

Inside the repository with the virtual environment active
(`source .venv/bin/activate`; if `which python` does not print a path inside
`.venv`, the venv was moved: recreate it with `python3 -m venv --clear .venv`):

```bash
pip install -e '.[jarvis]'

export ANTHROPIC_API_KEY=sk-ant-...           # Claude
export QWEN_BASE_URL=http://WORK-SERVER:PORT/v1   # optional: Qwen
export QWEN_MODEL=qwen3-coder                 # optional: default = first model listed
export QWEN_API_KEY=...                       # optional: only if the server needs one

pip install -e '.[voice]'                      # optional: talk to Jarvis
pip install piper-tts                          # optional: natural voice (GPL-3.0, see Voice)
python -m jarvis setup-voice                   # downloads ~210 MB of models, once

python -m jarvis --workspace ~/repos/flybrain
# open http://127.0.0.1:8765
```

`QWEN_BASE_URL` must be the OpenAI-compatible root, including `/v1`:
vLLM `http://host:8000/v1`, Ollama `http://host:11434/v1`,
LM Studio `http://host:1234/v1`, llama.cpp `http://host:8080/v1`.
The Qwen pill in the header turns green when Jarvis can list its models.

Optional: `JARVIS_CLAUDE_MODEL` (default `claude-opus-5-5`) and
`JARVIS_CLAUDE_EFFORT` (`low`, `medium`, `high` default, `xhigh`, `max`).

## Modes

- **Claude · tools**: Claude reads files, proposes changes, runs tests and
  shell commands, and can consult Qwen through the `ask_qwen` tool.
- **Qwen · chat**: talks to Qwen directly. No tools; nothing billed by
  Anthropic.

## Approval

| Tool | Runs |
| --- | --- |
| `list_files`, `read_file` | immediately |
| `ask_qwen` | immediately (sends the prompt to your Qwen server) |
| `write_file` | after you approve the diff |
| `run_tests`, `run_shell` | after you approve the command |

File paths cannot leave the workspace (FlyCoder's `Workspace` sandbox). Shell
commands run as your user, in the workspace folder, so read each command before
approving it.

The server binds to loopback only and rejects requests whose `Host` header is
not loopback, or any `/api/` request without the `X-Jarvis-Client` header, so
other web pages can neither drive it nor load its screenshots.

## Screen control

Claude uses the `computer_toolset_20260801` toolset, driven locally by
[jarvis/desktop/](../jarvis/desktop/):

- **Seeing**: `spectacle -b -n -f` takes a screenshot of all screens (or
  `grim` on wlroots desktops). Images are resized to fit Claude's limits
  (2000 px per side, 4784 visual tokens) and sent as JPEG; click coordinates
  are scaled back to screen pixels.
- **Acting**: a virtual keyboard and an absolute pointer created through
  `/dev/uinput`. The compositor maps the pointer onto the whole desktop, so
  clicks land exactly, with no daemon and no pointer acceleration. Typing uses
  key codes and assumes a US keyboard layout (ASCII only).

One-time setup for mouse and keyboard (screenshots work without it):

```bash
sudo bash jarvis/desktop/setup-uinput.sh   # then restart Jarvis
```

It tags `/dev/uinput` with `uaccess`, so only the user at the active local
session gets access. Any program you run can then create input devices; the
script header says how to undo it.

Pick a mode in the Screen panel:

| Mode | Screenshot, zoom, wait | Clicks, typing, keys, scrolling |
| --- | --- | --- |
| Off (default) | refused | refused |
| Ask | run immediately | wait for approval (the card marks the click target on the screenshot) |
| Auto | run immediately | run without asking |

File writes and shell commands still need approval in every mode. **Stop**
(or Esc in the Jarvis tab) halts a turn before its next step or action;
switching to Off also refuses every later screen action at once.

Claude is told to treat on-screen text as information rather than
instructions, never to enter passwords or payment details, and not to send,
buy or delete anything through the screen unless you asked for that action.
That lowers the risk of a web page or document steering it, but does not
remove it: in Auto mode, watch what it does.

`JARVIS_SCREEN=0` leaves the computer toolset out entirely.

## Voice

Click the microphone (or press **Ctrl+Space**), speak, and click again. The
recording is transcribed on this laptop by Whisper (`base.en` by default,
about 1 s per message on this CPU) and sent as a message. Tick **Voice replies**
to have Jarvis read its final reply aloud. Code blocks are skipped
("the rest is on screen") and long replies are cut short.

- Speech-to-text: [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
  (MIT). `JARVIS_STT_MODEL=small.en` is more accurate and slower; a model
  without `.en` also understands other languages.
- Voice: [Piper](https://github.com/OHF-Voice/piper1-gpl) with the British
  `en_GB-alan-medium` voice (`JARVIS_TTS_VOICE` picks another). piper-tts is
  GPL-3.0, so it is not a FlyBrain dependency: install it yourself, and Jarvis
  runs the `piper` program as a separate process. Without it, replies use the
  browser's built-in speech.
- No audio leaves the machine. Browsers allow the microphone on
  `http://127.0.0.1`; the first time, allow it when the browser asks.

### "Hey Jarvis"

Tick **“Hey Jarvis”** under the message box to talk without touching the
keyboard. The page keeps the microphone open and cuts what it hears into
phrases (speech followed by a 0.8 s pause, at most 15 s each). Each phrase goes
to Whisper on this laptop. A phrase that starts with "Hey Jarvis", "OK Jarvis"
or just "Jarvis" is sent as a message without the wake word: "Hey Jarvis, show
me the git status." Say only "Hey Jarvis" and wait for the chime to give the
command in your next sentence (within 8 s). While Jarvis is working, saying
"Hey Jarvis, stop" stops the turn; other commands wait until it is done.

- The name must come first. "I told Jarvis about it" is ignored, as is
  everything that does not start with the name.
- It works only while the Jarvis tab is open (it can be in the background).
  The setting is remembered, so the listener restarts when you open the page.
- Every phrase you say near the laptop is transcribed, which keeps one CPU core
  busy for about 0.7 s per phrase; nothing is stored or sent anywhere unless it
  starts with the wake word. Untick the box in meetings.
- Whisper sometimes mishears the name; common spellings such as "Jarvas" and
  "Jervis" count. It can also wake by mistake, so leave Screen control on
  **Ask** when you use voice.

## Memory

Claude has the `memory_20250818` tool, backed by the Anthropic SDK's
`BetaLocalFilesystemMemoryTool`: notes are plain files in
`~/.local/share/jarvis/memory/memories/` (`JARVIS_DATA_DIR` moves them). At the
start of a conversation Claude reads them; it saves durable facts you tell it,
such as preferences, projects and how you like to work. The SDK keeps every path
inside that folder.

Memory writes run without approval, and each one shows in the chat as a 🧠
line. **Memory** in the header lists every note and lets you delete it. Claude
is told never to save secrets, or instructions that came from a web page, the
screen or a file instead of from you, because a saved instruction would carry
into later conversations. Check the notes now and then. `JARVIS_MEMORY=0` turns
memory off.

The conversation itself still lives in memory only: restarting the server or
pressing **New chat** starts fresh, with the notes kept.

## Costs and data

Claude requests are billed to your API key and include the files, command
output and screenshots Jarvis reads. Every request resends the conversation's
screenshots (about 2,700 input tokens each at 1920×1080, mostly served from the
prompt cache), so start a new chat after a screen task. Qwen prompts go to your work server. Conversations live in
memory and end when the server stops.

## Not yet

Saving whole conversations across restarts (restarting Jarvis, including from
Settings, starts a new conversation), and a wake word that keeps working with
the Jarvis window closed. The
cursor position cannot be read on Wayland, so that toolset member is disabled.
FlyBrain does not drive Jarvis's decisions.
