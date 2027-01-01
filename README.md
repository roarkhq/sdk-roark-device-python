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
| `wake_word` | `hey_jarvis` | `hey_jarvis`, `alexa`, `hey_mycroft`, `okay_nabu` (microWakeWord, bundled), a path to your own microWakeWord `.json` or openWakeWord `.onnx` model, `push-to-talk` or `porcupine` |
| `wake_threshold` | the model's own | Raise it if the device wakes by itself, lower it if it misses you. microWakeWord's `hey_jarvis` fires above 0.97; openWakeWord's default is 0.5. The scales differ, so don't carry a value from one engine to the other |
| `input_device` / `output_device` | system default | PortAudio index or part of the name |
| `half_duplex` | `true` | Mutes the microphone while the agent speaks, so it never hears itself |
| `session_tools` | `false` | Sends the device's tools with each call (up to 64, full JSON Schema) for an agent whose `deviceToolSource` is `DEVICE`. See [Session tools and context](#session-tools-and-context) |
| `context` | none | Text added to the agent's prompt for each call (up to 8 KB). See [Session tools and context](#session-tools-and-context) |
| `echo_cancellation` | `false` | SpeexDSP echo cancellation (the `[aec]` extra). Lets you talk over the agent |
| `silence_timeout_secs` | `30` | Ends the call after this long with nobody speaking |
| `max_call_secs` | `600` | Ends any call after this long |
| `stop_phrases` | `goodbye`, `stop listening`, … | Saying one ends the call |
| `app_url` | `https://platform.roark.ai` for the public API | Where the printed conversation links point |
| `timezone` | detected | The device's IANA time zone (`Europe/Malta`), so the agent knows the local time. Also `$ROARK_TIMEZONE`. See [Local time](#local-time) |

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

**A session opened ahead (`warm_session=True`).** Starting a call takes a mint, an open and a connect, and only the connect starts the agent. With `RoarkDevice(warm_session=True)` (`warm_session = true` in roark-device.toml, or `roark-device run --warm-session`), `run()` does the mint and the open while it is idle, so the wake word goes straight to the connect. That's about a second sooner from a home connection.

- **What's sent at the wake.** The tools and context are sent at the wake, so they are current. If the context function fails then, the context is cleared rather than left as it was at the mint.
- **Prewarm.** The session is opened with `prewarm: false`, so Roark doesn't reserve an agent VM for a call that may be an hour away. Nothing is billed until the connect.
- **Fallback.** If the warm session can't start (refused, or no offer within 10 s), a fresh one is minted.
- **Its hour.** The session token lasts an hour from the open request. Past that, Roark refuses the call's status polls and its final `/end`, even mid-call. So a warm session is used only while a call of `max_call_secs` would still end inside that hour, with 80 s to spare: `min(50 min, 3600 - max_call_secs - 80)`. At the default 600 s that's 48 min 40 s. A `max_call_secs` that leaves less than a minute is a `ConfigError`.
- **Suspend.** The age is counted on a clock that runs through a suspend (`CLOCK_BOOTTIME` on Linux). Elsewhere a suspend can make it look younger than it is. A session Roark has expired is refused at the connect and replaced by a fresh one.
- **Replacement.** The next session is opened 15 s before the current one's limit, and the old one is ended once the new one is open. So for a second or so about every 48 minutes the device holds two slots. That's deliberate, so the device is never left without one.
- **Exit and crashes.** At exit the session is ended, including one still being opened. The device waits up to 10 s for that. An open that takes longer still holds its slot until the session token expires. A device that crashes ends nothing, and its slot frees when the session token expires, up to an hour later.
- **A refused replacement.** If the project's slots are full when the replacement opens, Roark refuses it and the device tries again every minute. The current session is ended once it would pass its limit before the next try. Until a replacement opens, wakes start cold.

**Device slots.** A warm session holds one of the project's device-session slots the whole time it waits. Roark allows 3 by default, counted per project and per API key.

- Three warm devices on one key take all three, so every other device call on that key is refused with `429 quota_exceeded`. That includes `roark-device eval`, `talk()` and those devices' own cold starts.
- A fourth warm device keeps retrying its open every minute, and its wake is refused too.
- Turn warm sessions on for at most two devices per key, give each device its own key, or ask Roark for more slots.

**Persistent mode (`persistent=True`).** The device holds one lasting WebRTC connection to Roark's device edge (`persistent = true` in roark-device.toml, or `roark-device run --persistent`). A wake word goes out on its data channel, and the mic starts on the same tick, including the detector's last 200 ms. A call then needs no mint, no session open and no ICE: the edge buffers what you say while it attaches an agent.

- **Device id.** The edge allows one connection per device, so the id must survive restarts. `device_id` is generated once and kept in `$STATE_DIRECTORY/device-id` (the systemd unit sets `StateDirectory=roark-device`), else `~/.local/state/roark-device/device-id`, unless you pass one (or set `ROARK_DEVICE_ID`). A second device with the same id replaces the first.
- **Fallback.** While the link is down or reconnecting, or when the edge doesn't take a wake within `edge_wake_ack_secs` (3 s), the call runs the usual way (mint and join, or `warm_session`), and what was heard meanwhile goes out first. `device.fallback_reason` says why the last call didn't use the edge; it is set before `on_state` hears `connecting` for the fallback call.
- **With `warm_session`.** The warm session is held only while the edge link is down, so the two never hold two device slots.
- **Idle.** Between conversations the track sends no audio at all. The connection is refreshed when the edge asks (deploys, the TURN refresh, and a weekly maximum age), and only while idle.
- **Tokens.** Each connect takes a single-use token from `POST /v1/devices/connections`. For a staging edge, pass `edge_tickets=` a function that returns an `EdgeTicket`.


**Relay servers.** The device answers the agent's offer once it has gathered its network candidates, including a relay (TURN) allocation. aiortc uses only the first relay URL it can, and Roark passes on its TURN provider's list as it comes, so the device picks the relay itself.

- **UDP first.** By default the UDP relay goes first, and the device waits at most 1 s for it (aioice alone waits 5 s). A healthy UDP relay answers in about 0.1 s.
- **TLS after a failed call.** If a call can't connect and its answer had no relay candidate, UDP is most likely blocked. From then on the device puts the TLS relay (`turns:`, port 443 first) ahead and waits up to 3 s, since TCP and TLS take 4 or 5 round trips.
- **Left out.** A relay slower than its limit is left out, and a warning says so.
- **Changing the limit.** On a network that can only reach the agent through a slow relay, set `ice_gather_timeout_secs` in roark-device.toml, or `ROARK_ICE_GATHER_TIMEOUT_SECS` (seconds, or `none` for aioice's 5 s; empty means the defaults), or call `roark_device.set_ice_gather_timeout()`. Each one covers every transport and the whole process.
- **Fail-safe.** The limit is applied by wrapping one aioice method. An aioice without that method, or without its `timeout` parameter, is left alone with one warning, so calls still work, at aioice's 5 s.

## Use it from Python

```python
import asyncio
from roark_device import RoarkDevice
from roark_device.wakeword import MicroWakeWordEngine

device = RoarkDevice(api_key="...", agent_id="...", wake_word=MicroWakeWordEngine("hey_jarvis"))
asyncio.run(device.run())
```

`on_event` receives typed agent events (`TranscriptEvent`, `TurnLatencyEvent`, `EndedEvent`, …), mirroring the web SDK. `TurnStateEvent` says whose turn it is (`user_speaking`, `bot_speaking`, `thinking`, `idle`), sent on each change. Its `interrupted` state means the user cut the agent off: flush queued agent audio (cascade agents only; speech-to-speech agents never send it). An event type this SDK version does not know yet comes through as `OtherEvent`, with its `type` and the whole message in `raw`. `on_state` receives `idle`, `connecting`, `in_call` and `stopped`, which is handy for an LED. `await device.talk()` runs a single call without a wake word, on its own: don't call it while `run()` is going. Inside `run()`, use these instead:

- `device.trigger()` starts a call as if the wake word had been heard, for a button or a tap on a screen. It counts only while the device is listening (`idle`) and returns whether it was taken. It is safe from any thread.
- `device.end_call()` ends the call in progress, or the one starting, and keeps listening, with no end tone (`EndReason.ENDED_BY_DEVICE`). `device.stop()` ends any call and leaves `run()`. Call both from the event loop's thread; from another thread use `loop.call_soon_threadsafe(device.end_call)`.

See [`examples/basic.py`](examples/basic.py).

### Pieces you can swap

- **Audio:** anything implementing `roark_device.audio.AudioIO` (16 kHz mono int16 frames in, audio at any rate out). `SoundDeviceAudio` is the default. `MemoryAudio` scripts a microphone for tests. `VirtualAudio` is `SoundDeviceAudio` on virtual streams (a real-time scripted mic, a recording speaker), for the [simulator](#simulator-the-whole-device-headless).
- **Wake word:** anything implementing `WakeWordEngine` (`feed(frame) -> bool`, `reset()`). The options are listed below.
  - `MicroWakeWordEngine` is the default. It runs a microWakeWord TFLite streaming model through pymicro-wakeword: `hey_jarvis` (the default), `alexa`, `hey_mycroft`, `okay_nabu`, or the path to a `.json` manifest of your own.
  - `OpenWakeWordEngine` runs an openWakeWord `.onnx` model of your own on onnxruntime (`[openwakeword]` extra).
  - `PushToTalk` triggers on Enter (`listen_keyboard()`), a GPIO button (`listen_gpio(17)`, `[gpio]` extra), or `press()` from your own code.
  - `PorcupineEngine` uses Picovoice Porcupine (`[porcupine]` extra and a Picovoice access key).

## A screen for the device

`roark-device run --ui` (or `ui = true` in roark-device.toml) serves a screen at
`http://localhost:8787`: an orb that follows the microphone and the speaker, live captions,
action chips, confirmation cards, toasts and timers. Open it full screen in a kiosk browser on
the device, for example `chromium --kiosk http://localhost:8787`. A tap on the orb starts a call
and a tap during one ends it. Nothing in it goes through the cloud.

To put it over a page of your own (a dashboard, a kiosk app), load the element from the device:

```html
<script src="http://localhost:8787/roark-device-ui.js"></script>
<roark-device-ui mode="overlay"></roark-device-ui>
```

`mode="overlay"` stays invisible while idle. Theme it with the CSS properties `--roark-font`,
`--roark-accent` and `--roark-bottom`.

A tap opens the microphone, so the stream is guarded. It listens on 127.0.0.1, and a browser
page may join it only from the device's own page or an origin in `ui_origins` (list the
dashboard that embeds the element, e.g. `ui_origins = ["http://homeassistant.local:8123"]`).
If other machines should reach it (`ui_host = "0.0.0.0"`), also set `ui_token` and open
`http://<device>:8787/?token=<ui_token>`.

From Python, and to show your own chips and cards from a tool:

```python
from roark_device.ui import DeviceUI

ui = DeviceUI()
device = RoarkDevice(api_key, agent_id, audio=ui.wrap_audio(audio))
ui.attach(device)


@device.tool
async def set_light(name: str, on: bool) -> str:
    ui.action("light", "Turning on" if on else "Turning off", detail=name, icon="light")
    ...
    ui.action(
        "light", "Turned on" if on else "Turned off", detail=name, icon="light", status="done"
    )
    return "done"


async with ui:
    await device.run()
```

The page is one client of a small, versioned event stream at `ws://localhost:8787/events`
(see [`src/roark_device/ui/PROTOCOL.md`](src/roark_device/ui/PROTOCOL.md)), so a screen of your
own, in any toolkit, can read the same stream. Captions arrive one per turn, with only that
turn's words.

## Wake words

The default engine is [microWakeWord](https://github.com/kahrendt/microWakeWord), through [pymicro-wakeword](https://github.com/OHF-Voice/pymicro-wakeword) (the `[wakeword]` extra). It runs one small quantized TFLite streaming model (52 KB for `hey_jarvis`) on 10 ms audio features, with the TFLite C library bundled in the wheel. Nothing is downloaded. Its score is the mean of the model's last five probabilities, and it fires above the model's cutoff (0.97 for `hey_jarvis`). On a Mac it used about 18 times less CPU than openWakeWord's three-model pipeline did (0.04 against 0.67 CPU-seconds per minute of audio). Wheels are manylinux_2_35 (Raspberry Pi OS Bookworm or later, x86-64, arm64 and 32-bit arm) and macOS 15 or later.

**Licenses.** pymicro-wakeword is Apache-2.0, and its bundled models are the ESPHome [micro-wake-word-models](https://github.com/esphome/micro-wake-word-models) collection, Apache-2.0 including the trained weights. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

**openWakeWord** still runs a model of your own: `wake_word = "/path/to/model.onnx"` (and the `[openwakeword]` extra). Its engine runs openWakeWord's exact streaming pipeline on onnxruntime, without the `openwakeword` package, which needs `tflite-runtime` and has no Linux wheels for Python 3.12 or later. Its two shared feature models download on first use, or with `roark-device download-models`, into `~/.cache/roark-device/openwakeword` (`$ROARK_DEVICE_MODEL_DIR` overrides), SHA-256 checked. openWakeWord's *pre-trained* wake models (`hey_jarvis_v0.1` and the rest) are **CC BY-NC-SA 4.0 (non-commercial)**. This package no longer names or downloads them. Releases up to 0.6.0 did. [docs/wake-word-training.md](docs/wake-word-training.md) has the notes for training a wake word of our own.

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

### Session tools and context

An agent set to take its device tools from the device (`deviceToolSource: DEVICE`) needs no tool entries in Roark: with `RoarkDevice(session_tools=True)` the device sends its tools with each call. That allows up to 64 tools instead of 16, each with its full JSON Schema (arrays, objects, integers and enums included). The built-ins your tools leave in place go too. Roark refuses a call outright if any one tool breaks its limits, so the device sends only tools that fit. Descriptions are cut to 1,024 characters. Tools with a reserved name (such as `end_call` or `handoff_to_...`) or no description are left out, along with every tool past 64 tools or 64 KB of JSON. Each change is logged as a warning.

`RoarkDevice(context=...)` adds text to the agent's prompt for each call, such as a snapshot of the home. Pass a string, or a function that the device calls at each call so the text is fresh. An async function runs on the event loop, and a plain function runs in a worker thread so a blocking fetch does not stall audio. Either gets 3 s (`CONTEXT_TIMEOUT_SECS`). Up to 8 KB is sent, and anything longer is cut with a warning. If the function raises, runs out of time or returns something other than a string, the call goes ahead without context and the log says why.

```python
device = RoarkDevice(api_key, agent_id, session_tools=True, context=home_snapshot)
```

From the command line, `roark-device run --tools my_tools.py --session-tools` (or `eval ... --session-tools`) sends the `--tools` this way. So does `session_tools = true` in roark-device.toml. A fixed `context = "..."` there goes with each call too.

Both go with the mint. An API from before these fields refuses them with a 400 saying the key is unrecognized, and the device then mints again without them. Any other 400 (an invalid tool schema, say) fails the call. A refused `tools` is logged as a warning, because the agent is left with only the tools configured on it.

[`examples/home_assistant`](examples/home_assistant) is a complete example: lights, switches, a thermostat and sensors over Home Assistant's REST API.

### Built-in tools

The device answers two tools on its own, so an agent made from Roark's Home assistant template works out of the box with no tools file:

- `get_time`: the device's local time, for example "It's Friday, 6:09 PM (CET).".
- `get_weather(location)`: the current weather for a city, from [Open-Meteo](https://open-meteo.com) (no API key; it gives up after 8 s).

A built-in only answers when the agent calls a tool by that name and none of your `--tools` modules defines it. Define `get_time` or `get_weather` yourself and yours is used instead. A tool that is neither yours nor built in still gets an error result. `roark-device tools` lists the built-ins your tools leave in place (on stderr, apart from your own entries), and `roark-device tools --builtin` prints their entries to add to an agent that does not have them yet.

### Local time

Roark tells the agent the device's local time when each session starts, so it can answer "what time is it?" or "what day is it?" without a tool call. With each call the device sends its time zone (an IANA name such as `Europe/Malta`) and its current offset from UTC. The zone is `timezone` in roark-device.toml (or `$ROARK_TIMEZONE`) when set. Otherwise the device detects it from `$TZ`, `/etc/timezone`, the `/etc/localtime` link, and [`tzlocal`](https://pypi.org/project/tzlocal/) if installed. `roark-device run` prints which zone it found. If none is found, only the UTC offset is sent: set `timezone` then, so the agent gets daylight saving changes right. On a Pi, `sudo raspi-config` → Localisation Options → Timezone sets the system zone.

Against a Roark API from before this, the device mints again without these fields, logs one line saying so, and the call goes ahead. The agent then falls back to `get_time` when it has the tool.

## Evals: scripted conversations

`roark-device eval` runs scripted conversations against your agent from the device. Each scenario is a real device call: the same mint, WebRTC and data channel as `run`, and your device tools really run. So each scenario shows up in Roark as a normal call that your collectors and reports score, and locally it passes or fails on its own expectations. Only the microphone and the speaker are scripted, so it needs no audio hardware and runs in CI.

```bash
roark-device eval examples/evals --tools examples/evals/tools.py
```

Progress goes to stderr as the calls run, and the report to stdout at the end (abridged):

```
[1/2] Time from the device
● Call started: conversation 51d117f2-82b0-4b67-a7f9-925aacec682d
  https://platform.roark.ai/calls/51d117f2-82b0-4b67-a7f9-925aacec682d/transcript
  agent: Hi there, I'm Home Helper. How can I help?
  [turn 1] What time is it right now?
  you: What time is it right now?
  agent: It's just after six, 6:09 PM, on Friday.
  [turn 2] Thanks, goodbye.
  you: Thanks, goodbye.
PASS  Time from the device  (21s, stop phrase)
[2/2] Weather in Valletta
...

PASS  Time from the device  (21s, stop phrase)
      conversation 51d117f2-82b0-4b67-a7f9-925aacec682d
      https://platform.roark.ai/calls/51d117f2-82b0-4b67-a7f9-925aacec682d/transcript
      turn 1: answered after 2310 ms
      tool get_time {} → It's Friday, 6:09 PM (CET). (1 ms)
PASS  Weather in Valletta  (24s, stop phrase)
      ...

2 passed, 0 failed, 0 errors in 52s
```

A scenario is a TOML file. Paths are relative to it, and unknown keys are refused, so a typo cannot pass silently:

```toml
name = "Weather in Valletta"
# wake_audio = "audio/hey_jarvis.wav"   # optional: wake the device with the real wake word first

[[turns]]
say = "What's the weather like in Valletta?"   # text, rendered by a local TTS
agent_says = ["Valletta"]                       # optional: what the agent's answer to this turn contains

[[turns]]
audio = "audio/thanks.wav"     # or a recording: a 16-bit PCM WAV, any rate
say = "Thank you, that's all." # with audio, the text is only for the report

[expect]
max_duration_secs = 90
agent_says = ["degrees"]                 # anywhere in the agent's transcript
agent_matches = ['\d+ ?(degrees|°)']     # regexes, case-insensitive
agent_never_says = ["sorry"]
forbid_tools = ["unlock_door"]
# end_reason = ["agent_ended", "session_ended", "stop_phrase", "hung_up"]   # the default
# every_turn_answered = true             # the default
# only_listed_tools = false              # the default

[[expect.tools]]                         # a device tool the agent should call
name = "get_weather"
args = { location = "Valletta" }         # these keys, with these values; others are ignored
# times = 1                              # exactly; the default is at least once
# ok = true                              # it answered without an error (the default)
```

How a scenario runs:

1. The call starts at once, or, with `wake_audio`, when the configured wake word (`wake_word`, `--wake-word`) fires on that recording.
2. The agent greets. The scripted user waits for the greeting to end, or `first_turn_wait_secs` (8) if there is none.
3. Each turn plays in real time once the agent's previous turn is over: the agent spoke and then stayed quiet for `agent_quiet_secs` (1.5), with no device tool still running. Only audible agent audio counts, since the agent's track sends silent frames between words. A turn the agent has not started answering within `reply_timeout_secs` (20) is unanswered.
4. The call ends when the agent ends it, when a turn says a stop phrase ("goodbye", "that's all" and the rest of `stop_phrases`), or when the eval hangs up after the agent answers the last turn (`hang_up = true`, the default). After `timeout_secs` (180) the call is ended whatever is happening.

Text turns need a local TTS, never a cloud one: `say` on macOS, `espeak-ng` or `espeak` on Linux (`sudo apt install espeak-ng`), or any command with `--tts-command 'piper -m voice.onnx -f {out}'` (the text arrives on stdin and as `{text}`). Renders are cached in `~/.cache/roark-device/tts`. For CI, a recorded WAV per turn needs nothing installed and sounds like a person; synthetic voices are clear but flat.

`roark-device eval --check` reads every scenario, renders its text, checks that the expected device tools are loaded and that any `wake_audio` fires the wake word, all without a call or credentials. It is a cheap first CI step.

The microphone is open while the agent speaks (full duplex), since nothing scripted can echo. `--half-duplex` mutes it while the agent speaks, as `run` does by default.

The eval reads the same configuration as `run`: `ROARK_API_KEY`, `ROARK_AGENT_ID` (or `--agent`), and roark-device.toml, including `tools` and `stop_phrases`. Other options: `-k TEXT` runs the matching scenarios only, `--fail-fast` stops at the first that does not pass, `--json PATH` (or `-` for stdout) and `--junit PATH` write reports, and `--save-audio DIR` keeps what the agent said as a WAV per scenario. The JSON report has, per scenario: the status, the conversation id and its transcript link, the end reason, the duration, each turn with its reply latency, the transcript, every device tool round trip (arguments, result or error, handler time) and every check.

| Exit code | Meaning |
|---|---|
| `0` | Every scenario passed |
| `1` | A scenario failed its checks, or its call could not start or dropped |
| `78` | A configuration problem: a bad scenario file, no TTS for a text turn, an expected tool not loaded, missing credentials, or a refusal only a configuration change fixes (device sessions off, a bad key, an unknown agent), which stops the suite |
| `130` | Interrupted |

Each scenario is a billed call, like any other. Keep CI suites short, and run `--check` on every push and the calls on a schedule or before a release.

## Simulator: the whole device, headless

`python -m roark_device.simulate` runs the real device loop on a virtual microphone and speaker,
from a scenario file, and judges what happened. Only the two audio streams are virtual: a thread
calls the same callbacks PortAudio would, every 20 ms on a real-time clock. The wake word engine
(microWakeWord by default), the pre-wake buffer, the pre-roll, half-duplex, the resampling and the call itself
(Opus over WebRTC, the edge link in persistent mode) are the code that runs on a Pi.

```bash
pip install 'roark-device[wakeword,sim]'

# The wake loop alone: no network, no credentials.
python -m roark_device.simulate --scenario sim/scenarios/offline-wake.yaml --offline

# End to end, in persistent mode against an edge that takes dev tokens from a command.
python -m roark_device.simulate --scenario sim/scenarios/positive.yaml \
  --edge-url wss://edge.example/v1/device/connect --ice-server stun:stun.cloudflare.com:3478 \
  --edge-ticket-cmd 'python3 mint.py --device {device_id}'

# Or the usual way: ROARK_API_KEY and ROARK_AGENT_ID, mint and join (add --persistent for the edge).
python -m roark_device.simulate --scenario sim/scenarios/positive.yaml
```

Each run writes into `--out` (default `sim-runs/<scenario>-<time>/`):

| File | What it holds |
|---|---|
| `summary.json` | Pass or fail per expectation, the device's states, the wake score, the session (path, conversation id, end reason), timings, the transcript |
| `mic.wav` | What the microphone heard, at the virtual mic's rate |
| `speaker.wav` | What the speaker played (earcons and the agent), on the same clock |

Timings, in seconds on the microphone's clock: the wake detection, wake to session open, wake to
the edge's `wake_ack` and `conversation_started`, wake to the first agent audio, and the last word
of the last utterance to the first agent audio. Exit code 0 when every expectation held, 1 when
one did not, 78 on a configuration problem. `--edge-url`, `--edge-ticket-cmd` and `--ice-server`
can also come from `ROARK_SIM_EDGE_URL`, `ROARK_SIM_EDGE_TICKET_CMD` and `ROARK_SIM_ICE_SERVERS`.
The ticket command prints a token (or JSON with `token`, and optionally `edgeUrl` and
`iceServers`); `{device_id}` in it is replaced. The token is never logged.

### Scenario format (v0)

YAML (with the `sim` extra) or JSON. Paths are relative to the file; unknown keys are refused.

```yaml
name: hey-jarvis-positive
wake_word: hey_jarvis            # optional, else the configured one
noise: {file: cafe.wav, gain_db: -20}   # optional, looped under everything
timeline:
  - wait: edge                   # mic silent until the edge link is up (persistent mode)
  - silence: 1.5
  - wake: {say: "Hey Jarvis", voice: Samantha, rate: 140}   # macOS say, cached
  - silence: 0.6                 # into the pre-roll, as a person would
  - utterance: utterance.wav     # any 16-bit PCM WAV, resampled to 16 kHz mono
  - wait: agent_done             # until the agent has answered and gone quiet for 3 s
    timeout_secs: 45
expect:
  wake: true                     # false for a negative case: it must not fire
  session: true
  agent_audio: true              # the agent's voice came back, not silent
timeout_secs: 120
```

Steps: `silence: <secs>`; `wake`, `utterance` or `audio` with a WAV path, `{file: ...}`, or
`{say: <text>, voice, rate}`; `wait: edge | in_call | agent_done | idle`, with `timeout_secs`
(default 60). When the timeline is done the simulator ends a call in progress
(`end_call()`), or, with no call, listens 3 s more before it judges.
[`sim/scenarios/`](sim/scenarios) has a positive and a negative case, and an offline wake check.

### Device profiles and the echo path

`--profile` (or `run_simulation(..., profile=...)`) sets the hardware being simulated:

| Profile | Microphone | Duplex | Echo at the microphone |
|---|---|---|---|
| `mele-n150-respeaker-xvf3800` | 16 kHz | half | none modelled |
| `mele-n150-respeaker-xvf3800-aec` | 16 kHz | full | -25 dB after 60 ms: what the XVF3800's own echo canceller is taken to leave |
| `raspberry-pi-usb-mic` | 48 kHz | half | none modelled |

The echo is the speaker's own output, mixed into the microphone. Its level is relative to what
was played. The -25 dB and 60 ms are round figures, not measurements of the device. For another
value, or a device with no canceller, pass
`run_simulation(..., echo_path=EchoPath(level_db=-10, delay_ms=80))`
(`roark_device.audio.virtual`). On the `-aec` profile the SDK's own `echo_cancellation` stays
off, as on the real device: the array cancels before the SDK hears anything.

A scenario where the caller talks over the agent sets `barge_in: true`. It needs full duplex,
and a half-duplex device refuses it: its microphone is muted while the agent speaks.

### Rooms

By default the caller's audio reaches the microphone as it was recorded. A `room` in the scenario
(or `SimScenario.of(..., room="kitchen", caller_distance="across-room")`) puts the caller in one:

| `room` | Size | Reverberation (RT60) | `near` | `across-room` |
|---|---|---|---|---|
| `small-bedroom` | 3.4 × 3.0 m | 0.3 s | 0.7 m | 3.0 m |
| `living-room` | 5.6 × 4.4 m | 0.5 s | 0.8 m | 4.4 m |
| `kitchen` | 4.2 × 3.2 m | 0.7 s | 0.9 m | 3.7 m |

`caller_distance` is `near` by default. Every clip and stream is then set to 65 dB SPL at 1 m
(someone talking to a device) and goes through the room and the profile's microphone sensitivity.
The sensitivities are estimates, and the rooms are empty boxes with no beamformer after them, so
use them to compare runs, not to predict a real room. Expect some wakes to be missed: that is the
point.

For a source of its own, from code: `Clip(pcm, impulse_response=..., level_db_spl=55)`, or
`Stream(source, source_dbfs=-20, ...)` for a live voice, whose level cannot be measured ahead
(-23 dBFS is assumed). `roark_device.audio.rooms.room_impulse_response(room, source)` gives the
shipped responses. The noise bed stays at its own level at the microphone;
`Timeline(noise_impulse_response=...)` puts it in the room. The summary's times are the dry
voice's, so a word ends when the caller stops, not when the room does.

### Wake-word fixtures

`python -m roark_device.simulate.fixtures` says "Hey Jarvis" in 12 macOS voices at two rates,
plus four other phrases, and scores each on the real engine as the device hears it. `--score
<dir>` scores your own recordings instead (files named `neg*.wav` are the negatives). For a
model of your own, `--wake-word my_model.onnx --phrase "Hey Roark"` says your phrase instead.
`--threshold` overrides the engine's own.

[`sim/wake-fixtures/make_piper_fixtures.py`](sim/wake-fixtures/make_piper_fixtures.py) makes a
larger set for `--score`: 120 "Hey Jarvis" clips from 60 Piper speakers and 192 negatives. Its voices'
data is CC BY 4.0 (LibriTTS, VCTK). Unlike `say` output, those clips may be shipped as fixtures.

### Virtual audio on `run`

`roark-device run --audio virtual --mic-wav hey_jarvis.wav --capture-dir out/` (or
`audio_backend = "virtual"`, `virtual_mic`, `virtual_capture_dir` in roark-device.toml) runs the
normal command with the virtual backend: the microphone plays the WAV, then silence, and
`mic.wav` and `speaker.wav` land in `out/` at exit.

## Footprint and arm64

The install is about 250 MB on disk (measured on macOS with Python 3.12). Most of it is onnxruntime (which pipecat needs), PyAV and pipecat's own dependencies, which is fine on a Pi 4 or 5 with a 16 GB or larger card. Every runtime dependency publishes **arm64 (aarch64) Linux wheels** for the versions pip resolves on Python 3.11 to 3.13 (checked against PyPI), so `pipx install` on Raspberry Pi OS needs no compiler. The `[wakeword]` extra's pymicro-wakeword wheels need glibc 2.35, so Raspberry Pi OS Bookworm or later. The exception is the optional `[aec]` extra, which builds against SpeexDSP. CI runs on x86-64 Linux only. There is no arm64 job yet (an emulated one would take too long to be worth it), so arm64 is checked by hand on a Pi before each release.

## Development

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e '.[dev,wakeword]'   # the bundled wake model's tests need nothing more
ruff check . && ruff format --check . && mypy && pytest
```

The tests never call a real Roark API. The handshake runs against a fake API on 127.0.0.1, and one test runs a real WebRTC call over localhost against an aiortc peer that plays the hosted agent.

## License

MIT. See [LICENSE](LICENSE).
