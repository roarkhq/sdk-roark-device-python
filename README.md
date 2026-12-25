# roark-device

Run your Roark-hosted voice agent on a Raspberry Pi or other local hardware. Say the wake word, talk to the agent, and the device goes back to listening when the call ends.

```
idle ──"hey jarvis"──▶ chime ──▶ call starts (WebRTC) ──▶ talk ──▶ call ends ──▶ idle
```

The agent itself runs on Roark. The device supplies the microphone, the speaker and the wake word, and joins the agent over WebRTC. Nothing runs a language model locally.

> **Status: alpha.** Device sessions are being rolled out. If `run` exits with
> "device sessions may not be enabled", your project does not have them yet.
> Device **tools**, where the agent calls functions that run on the Pi, need
> them too. See [Device tools](#device-tools).

## Quickstart (Raspberry Pi OS, Pi 4 or 5)

roark-device needs **Python 3.11 or newer**. Raspberry Pi OS Bookworm ships 3.11. On macOS the built-in `python3` is 3.9, and pip there only says "No matching distribution found", so install a newer Python first (`brew install python@3.12`, or `uv python install 3.12`) and point pipx at it (`pipx install --python python3.12 ...`).

```bash
sudo apt install -y libportaudio2 pipx
pipx install 'roark-device[wakeword]'

export ROARK_API_KEY=...     # an API key with the "Start conversations" permission
export ROARK_AGENT_ID=...    # the agent's id, from its page in Roark

roark-device test-mic        # check levels, hear yourself back
roark-device run             # say "hey jarvis"
```

No wake word handy? `roark-device run --push-to-talk` starts a call each time you press Enter.

Each call prints its conversation id and a link to its transcript in the Roark app:

```
● Call started: conversation 8d6b9a3e-2c41-4f7a-b0e5-6a1c2d3e4f50
  https://platform.roark.ai/calls/8d6b9a3e-2c41-4f7a-b0e5-6a1c2d3e4f50/transcript
■ Call ended (agent ended, 42s): conversation 8d6b9a3e-2c41-4f7a-b0e5-6a1c2d3e4f50
  https://platform.roark.ai/calls/8d6b9a3e-2c41-4f7a-b0e5-6a1c2d3e4f50/transcript  (the transcript opens once Roark has recorded the call)
```

The link opens in the project selected in the app. It is printed only for Roark's public API; with another `base_url`, set `app_url` in the config or you get the id alone.

### A fast edit, run, listen loop

`roark-device run --once` waits for one wake word (or one press with `--push-to-talk`), holds that call, then exits:

| Exit code | Meaning |
|---|---|
| `0` | The call connected and ended normally |
| `1` | The call could not start (after retries), never connected, or dropped |
| `78` | A refusal only a configuration change fixes: device sessions off, a bad key, an unknown agent |
| `130` | Interrupted before a call |

```bash
# change the agent in Roark, then:
roark-device run --once --push-to-talk && echo "call ok"
```

If Roark refuses the call, `run` prints one line saying why and what to do, for example:

```
Roark refused the call (HTTP 403 forbidden): Device sessions are not enabled for this project. Device sessions may not be enabled for this project yet; ask Roark to turn them on.
```

To end a call, say "goodbye" or "stop listening", or stay silent for 30 seconds. The call also ends when the agent ends it. A stop phrase hangs up at once, so the agent does not get to say goodbye back.

### Hardware

- A Raspberry Pi 4 or 5 running 64-bit Raspberry Pi OS (bookworm or later).
- A microphone and a speaker. A USB speakerphone (microphone and speaker in one) is the easiest. A ReSpeaker HAT or a USB microphone with any speaker also works.
- A network where WebRTC can reach out (a normal home network is fine).

`roark-device devices` lists what PortAudio sees. Pick a device by index or by part of its name with `--input-device USB` / `--output-device USB`, or in the config file.

## Configuration

Credentials come from the environment: `ROARK_API_KEY` and `ROARK_AGENT_ID` (`ROARK_BASE_URL` too, if you need it). Everything else goes in one `roark-device.toml`, looked up in this order:

1. `--config <path>` or `$ROARK_DEVICE_CONFIG`
2. `./roark-device.toml`
3. `~/.config/roark-device/roark-device.toml`
4. `/etc/roark-device/roark-device.toml`

See [`deploy/roark-device.toml.example`](deploy/roark-device.toml.example) for every setting and its default. The main ones:

| Setting | Default | What it does |
|---|---|---|
| `wake_word` | `hey_jarvis` | `hey_jarvis`, `alexa`, `hey_mycroft`, `hey_rhasspy`, a path to your own `.onnx` model, `push-to-talk` or `porcupine` |
| `wake_threshold` | `0.5` | Raise it if the device wakes by itself, lower it if it misses you |
| `input_device` / `output_device` | system default | PortAudio index or part of the name |
| `half_duplex` | `true` | Mutes the microphone while the agent speaks, so it never hears itself |
| `echo_cancellation` | `false` | SpeexDSP echo cancellation (the `[aec]` extra). Lets you talk over the agent |
| `silence_timeout_secs` | `30` | Ends the call after this long with nobody speaking |
| `max_call_secs` | `600` | Ends any call after this long |
| `stop_phrases` | `goodbye`, `stop listening`, … | Saying one ends the call |
| `app_url` | `https://platform.roark.ai` for the public API | Where the printed conversation links point |

Keep the API key out of the TOML file. Put it in the environment, or in a systemd `EnvironmentFile` only the service can read (below).

## Run it at boot (systemd)

```bash
sudo install -d -m 755 /etc/roark-device
sudo install -m 644 deploy/roark-device.toml.example /etc/roark-device/roark-device.toml
sudo install -m 600 -o pi deploy/roark-device.env.example /etc/roark-device/roark-device.env
sudo nano /etc/roark-device/roark-device.env           # fill in ROARK_API_KEY and ROARK_AGENT_ID
sudo install -m 644 deploy/roark-device.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now roark-device
journalctl -u roark-device -f
```

The unit runs as `pi`. Edit `User=` and the `ExecStart` path if yours differs. For push-to-talk on a GPIO pin (`push_to_talk_gpio`) on a Raspberry Pi, add `SupplementaryGroups=gpio` under `[Service]`. A configuration problem (no key, an unknown agent, device sessions not enabled) exits with code 78, and the unit does not restart on it. Network failures are retried.

## How it works

1. **Wake.** The wake-word engine listens to 20 ms frames of 16 kHz audio. It is not fed during a call, so the agent's voice cannot wake it.
2. **Start the call.** `POST /v1/agent/{agentId}/conversations` with `channel: "device"` mints a single-use token, which then opens the session (`/v1/web/voice/sessions`). The hosted agent sends a WebRTC offer and the device answers it with [pipecat](https://github.com/pipecat-ai/pipecat)'s `SmallWebRTCConnection` (aiortc underneath). Only the connection is used, not a pipecat pipeline. Device sessions send no `Origin` header.
3. **Talk.** Microphone audio goes out as 48 kHz Opus. The agent's audio is played back, and its events (transcripts, latency, the end of the call) arrive on the data channel. The device sends a `ping` every second so the agent knows it is still there.
4. **End.** The call ends on the agent's `ended` event, a stop phrase, silence, the length cap, or a lost connection. A dropped call is never resumed: the device ends the session (which stops billing) and goes back to idle.

**Retries.** Each wake gets up to 4 attempts to start the call, with exponential backoff and jitter between them (1 s, 2 s, 4 s, capped at 30 s, respecting `Retry-After`). These are network errors, 5xx responses, `429 quota_exceeded` (too many open sessions), `429 too_many_requests` and an agent that doesn't offer in time. Refusals that waiting can't fix are never retried, and the API's error `code` decides which is which:

- `forbidden` (device sessions not enabled), `unauthorized` (the key), `insufficient_permissions`, `resource_not_found` (the agent): `run` stops with exit code 78. A spent or lapsed session token after the mint is different: a new session fixes it, so that is retried.
- `insufficient_credits` and `spend_cap_reached`: the device plays the error tone and goes back to idle. Topping up or raising the cap takes effect at the next wake.

## Use it from Python

```python
import asyncio
from roark_device import RoarkDevice
from roark_device.wakeword import OpenWakeWordEngine

device = RoarkDevice(api_key="...", agent_id="...", wake_word=OpenWakeWordEngine("hey_jarvis"))
asyncio.run(device.run())
```

`on_event` receives typed agent events (`TranscriptEvent`, `TurnLatencyEvent`, `EndedEvent`, …), mirroring the web SDK. `on_state` receives `idle`, `connecting`, `in_call` and `stopped`, which is handy for an LED. `await device.talk()` runs a single call without a wake word. See [`examples/basic.py`](examples/basic.py).

### Pieces you can swap

- **Audio:** anything implementing `roark_device.audio.AudioIO` (16 kHz mono int16 frames in, audio at any rate out). `SoundDeviceAudio` is the default. `MemoryAudio` scripts a microphone for tests.
- **Wake word:** anything implementing `WakeWordEngine` (`feed(frame) -> bool`, `reset()`). The options are listed below.
  - `OpenWakeWordEngine` is the default. It runs openWakeWord's ONNX models on onnxruntime.
  - `PushToTalk` triggers on Enter (`listen_keyboard()`), a GPIO button (`listen_gpio(17)`, `[gpio]` extra), or `press()` from your own code.
  - `PorcupineEngine` uses Picovoice Porcupine (`[porcupine]` extra and a Picovoice access key).

## Wake words

The default engine runs [openWakeWord](https://github.com/dscripka/openWakeWord)'s pre-trained models directly on onnxruntime, with its exact streaming pipeline. The `openwakeword` package itself is not used: it requires `tflite-runtime` on Linux, which has no wheels for Python 3.12 or later. The models (about 5 MB) download on first use, or ahead of time with `roark-device download-models`, into `~/.cache/roark-device/openwakeword` (`$ROARK_DEVICE_MODEL_DIR` overrides). Each file's SHA-256 is checked.

openWakeWord's pre-trained models are licensed by their author under **CC BY-NC-SA 4.0 (non-commercial)**. For a commercial product, [train your own](https://github.com/dscripka/openWakeWord#training-new-models) and set `wake_word = "/path/to/model.onnx"`, or use Porcupine.

## Echo

A Pi's speaker is close to its microphone, so by default the device is **half-duplex**: while the agent speaks (plus 350 ms of echo tail), the microphone sends silence. The agent never hears itself, but you can't interrupt it. To talk over the agent:

- use a headset, or a speakerphone with hardware echo cancellation, and set `half_duplex = false`; or
- install SpeexDSP echo cancellation and set `echo_cancellation = true` and `half_duplex = false`:
  ```bash
  sudo apt install -y libspeexdsp-dev swig
  pipx inject roark-device speexdsp   # or: pip install 'roark-device[aec]'
  ```
  How well it works depends on the room and the hardware. Tune it on the device.

## Device tools

Your agent can call tools that run on the device: a Home Assistant on the LAN, a GPIO pin, a local script. The agent stays on Roark; only the tool's body runs on the Pi, so whatever it touches never has to be reachable from the internet.

```python
@device.tool(changes_data=True, timeout=5)
async def turn_on(
    entity_id: Annotated[
        str, Param("The entity, e.g. light.kitchen", pattern=r"^light\.[a-z0-9_]+$")
    ],
) -> str:
    """Turn on a light."""
    ...
    return "Turned on the kitchen light."
```

`@device.tool` builds each tool's JSON schema from its type hints, `Param(...)` and docstring. To offer tools:

1. **Print their entries:** `roark-device tools my_tools.py` (a path, or `module[:attribute]`) prints one `{"type": "device", ...}` entry per tool.
2. **Add the entries to the agent's tools** in Roark. The agent can only call tools it has an entry for, and an agent takes at most 16 device tools (the SDK refuses a 17th with a clear message).
3. **Run with them:** `roark-device run --tools my_tools.py`, or `tools = ["my_tools.py"]` in roark-device.toml. A module can offer a `ToolRegistry`, a `RoarkDevice`, or a `device_tools(config)` function, which can read its own table of the config file (`config.section("my_tools")`).

During a call the agent sends `tool_call_request` on the data channel and the device answers with `tool_call_result`:

- Arguments are checked against the tool's own schema before the handler runs; anything off is an error result, not a call.
- An unknown tool name, a handler exception, or a handler that runs past its `timeout` (1 to 30 s, default 10) becomes an error result the agent can say back. The device answers just before the agent stops waiting.
- A tool with `changes_data=True` is not cancelled when it runs late or the call ends, so a half-done change still finishes. Read-only tools are cancelled.
- A result is a string (or JSON-able value, sent as JSON). Keep it short: the agent reads it out. Roark truncates results past 4,000 characters; `None` reads as "Done.".

[`examples/home_assistant`](examples/home_assistant) is a complete example: lights, switches, a thermostat and sensors over Home Assistant's REST API.

## Footprint and arm64

The install is about 250 MB on disk (measured on macOS with Python 3.12). Most of it is onnxruntime, PyAV and pipecat's own dependencies, which is fine on a Pi 4 or 5 with a 16 GB or larger card. Every runtime dependency publishes **arm64 (aarch64) Linux wheels** for the versions pip resolves on Python 3.11 to 3.13 (checked against PyPI), so `pipx install` on Raspberry Pi OS needs no compiler. The exception is the optional `[aec]` extra, which builds against SpeexDSP. CI runs on x86-64 Linux only. There is no arm64 job yet (an emulated one would take too long to be worth it), so arm64 is checked by hand on a Pi before each release.

## Development

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e '.[dev,wakeword]'
roark-device download-models   # optional: runs the wake-word tests against the real models
ruff check . && ruff format --check . && mypy && pytest
```

The tests never call a real Roark API. The handshake runs against a fake API on 127.0.0.1, and one test runs a real WebRTC call over localhost against an aiortc peer that plays the hosted agent.

## License

MIT. See [LICENSE](LICENSE).
