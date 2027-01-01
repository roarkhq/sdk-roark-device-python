# Changelog

All notable changes to `roark-device` are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.8.0] - 2027-01-01

### Added

- Simulator: an echo path. `VirtualAudio(echo_path=EchoPath(level_db, delay_ms))` makes the
  virtual microphone hear the speaker, at that level against what was played and that much
  later. `run_simulation(echo_path=...)` takes one too. Without one, nothing changes.
- Simulator: device profiles (`roark_device.simulate.PROFILES`, `run_simulation(profile=...)`,
  `--profile`). `mele-n150-respeaker-xvf3800` and `raspberry-pi-usb-mic` are half duplex with
  no echo. The new `mele-n150-respeaker-xvf3800-aec` is full duplex: the array's own echo
  canceller is modelled as a -25 dB residual echo after 60 ms.
- Simulator: rooms. `room` (`small-bedroom`, `living-room`, `kitchen`) and `caller_distance`
  (`near`, `across-room`) on a scenario put the caller in a reverberant room, with speech at
  65 dB SPL through the profile's `mic_sensitivity_dbfs` (an estimate for now). The echo path
  gets the room's reverberation too.
- Simulator: the hooks under it. `Clip` and `Stream` take an `impulse_response` and a
  `level_db_spl`, `Timeline` a `noise_impulse_response` and a `mic_sensitivity_dbfs`, and
  `EchoPath` an `impulse_response`. `roark_device.audio.rooms` has the responses. They are
  synthesised with pyroomacoustics (MIT), by `sim/rooms/make_impulse_responses.py`, and there
  is no new dependency. Steps without these play the same samples as before.
- Simulator: `summary.json` has `events_received`, how many agent events of each type reached
  the device. An empty `turn_latency` next to other events means that the agent sent none.
- Simulator: `barge_in` on a scenario says the caller talks over the agent. It is refused on a
  half-duplex device, which would mute the caller. `summary.json` has a `device` block with the
  profile, the duplex and the echo path, and a `room` block.

### Fixed

- Simulator: `echo_cancellation = true` in the config was ignored. `run_simulation` now puts
  the SpeexDSP canceller in the path, which needs the `[aec]` extra.
- Simulator: with an `input_rate` other than 16 kHz, `run_simulation` played the 16 kHz
  timeline at the microphone's rate, so a 48 kHz microphone heard everything three times too
  fast and too high. The timeline is now resampled to the microphone's rate.

## [0.7.0] - 2027-01-01

### Changed

- **The default wake-word engine is microWakeWord** (`MicroWakeWordEngine`, through
  pymicro-wakeword), with its bundled Apache-2.0 `hey_jarvis` model. `wake_word =
  "hey_jarvis"` keeps working, on the new engine. `alexa`, `hey_mycroft` and the new
  `okay_nabu` are also bundled. A microWakeWord model of your own is the path to its `.json`
  manifest. Nothing is downloaded for any of them. On a Mac it used about 18 times less
  CPU than openWakeWord did (0.04 against 0.67 CPU-seconds per minute of audio). The
  licenses of the engine and its models are in `THIRD_PARTY_NOTICES.md`.
- **openWakeWord's non-commercial models are gone.** Their license is CC BY-NC-SA 4.0. They
  were `hey_jarvis_v0.1`, `alexa_v0.1`, `hey_mycroft_v0.1` and `hey_rhasspy_v0.1`, and
  roark-device no longer names, downloads or checksums them. `OpenWakeWordEngine` (now the
  `[openwakeword]` extra) runs an `.onnx` of your own, and its `wake_word` argument is now
  required. `wake_word = "hey_rhasspy"` is refused, with a message that says why.
- `wake_threshold` defaults to the engine's own: the model's cutoff for microWakeWord (0.97
  for `hey_jarvis`), and 0.5 for openWakeWord. **If your roark-device.toml sets
  `wake_threshold = 0.5`, as the old example did, delete the line.** At 0.5 microWakeWord
  wakes far too easily.
- The `[wakeword]` extra is now `pymicro-wakeword` (manylinux_2_35 wheels, which need
  Raspberry Pi OS Bookworm or later, and macOS 15 or later). onnxruntime moved to
  `[openwakeword]`, and pipecat still installs it.
- `roark-device download-models` fetches only openWakeWord's two feature models, which an
  `.onnx` of your own needs. The default needs no download.
- The fixture scorer (`python -m roark_device.simulate.fixtures`) scores on any engine
  (microWakeWord by default), and `--threshold` defaults to the engine's own.

### Added

- `sim/wake-fixtures/make_piper_fixtures.py`: a wake-word fixture set from Piper voices
  whose data is CC BY 4.0 (120 "Hey Jarvis" clips from 60 speakers, 192 negatives), for
  `--score`.
- `docs/wake-word-training.md`: the notes for training a wake word of our own, on hold.
- `python -m roark_device.simulate.fixtures --phrase "Hey Roark"`: the wake clips say that
  phrase instead of "Hey Jarvis", so a model of your own (`--wake-word my_model.onnx`) is
  scored on the same voices, rates and negatives.

## [0.6.0] - 2026-12-30

### Added

- Simulator, for driving it from code (a live persona, say):
  - `Stream(source, name="stream")`, a timeline step in `roark_device.audio.virtual`. It
    plays a live source (`read(samples, now)`, 16 kHz mono int16, and `done`) like a clip
    that lasts until `source.done`, with zeros while nothing is queued. The summary logs it
    as kind `stream`, and it counts as an utterance for the last-word timing.
  - `VirtualAudio(speaker_sink=...)`, a live speaker tap. It is called with every 20 ms
    output block (silence included), the output rate and the seconds since the mic
    started. It runs on the virtual-audio thread, and its exceptions are logged and
    swallowed.
  - `run_simulation(..., steps=[...], speaker_sink=...)`. `steps` replace the scenario's
    timeline. A named wait among them (`Wait("edge")`, or `Gate("edge", ready=None)`; one of
    `edge`, `in_call`, `agent_done`, `idle`) is bound to the same predicate as `wait:` in a
    scenario file. `SimScenario.of(name, expect=..., timeout_secs=..., wake_word=...)` builds a
    scenario with no file. `run_simulation`, `RunOutcome` and `Expect` are exported from
    `roark_device.simulate`.

- A device simulator: `python -m roark_device.simulate --scenario <file>` runs the real
  device loop headless (`RoarkDevice.run(once=True)`, the real openWakeWord engine, the
  pre-wake buffer and pre-roll, half-duplex, resampling, Opus over WebRTC, the edge link in
  persistent mode) on a virtual microphone and speaker, and writes `summary.json`,
  `mic.wav` and `speaker.wav` into an output directory. The summary has pass or fail per
  expectation (wake, session, agent audio) and timings: wake to session open, wake to the
  edge's `wake_ack` and `conversation_started`, and last word to first agent audio.
  Scenarios (format v0, YAML or JSON) are a timeline of silences, WAV clips, macOS `say`
  phrases and waits (`edge`, `in_call`, `agent_done`), with an optional noise bed.
  `--offline` stops at the wake, with no network or credentials. `--edge-ticket-cmd` takes
  edge tokens from a command (a staging edge's dev tokens).
- A virtual audio backend: `audio_backend = "virtual"` in roark-device.toml, or `--audio
  virtual --mic-wav <wav> --capture-dir <dir>` on `run` and `test-mic`
  (`roark_device.audio.virtual.VirtualAudio`). Only the PortAudio streams are replaced: a
  thread calls the same callbacks every 20 ms on a real-time clock, so everything above
  them is the `SoundDeviceAudio` code.
- `python -m roark_device.simulate.fixtures`: wake-word clips made with macOS `say` (12
  voices, 2 rates) and negatives, scored on the real engine.

## [0.5.0] - 2026-12-29

### Added

- A screen for the device: `roark-device run --ui` (`ui`, `ui_host`, `ui_port` in
  roark-device.toml) or `roark_device.ui.DeviceUI`. It serves a page at
  `http://localhost:8787` (an orb following the mic and speaker levels, live captions,
  action chips, confirmation cards, toasts, timers) and the local event stream it reads,
  `ws://localhost:8787/events` (protocol 1, `ui/PROTOCOL.md`). The same page is the
  `<roark-device-ui>` element for embedding in another page. Captions come one per turn
  with a turn id and only that turn's words. Taps start (`trigger()`) and end
  (`end_call()`) calls. Tools can show chips, cards, toasts and timers. Browser pages
  may join the stream only from the device's own origin or `ui_origins`; `ui_token`
  requires `?token=` on the page and the stream.
- Persistent mode (Level 1): `RoarkDevice(persistent=True)` (`persistent` in
  roark-device.toml, `roark-device run --persistent`). `run()` holds one lasting WebRTC
  connection to Roark's device edge (`roark_device.edge`, contract v1), and a wake goes
  out on its data channel with the mic on the same tick, the detector's last 200 ms
  included. There is no mint, session open or ICE at the wake: the edge buffers the
  audio while it attaches an agent. The connection token comes from `POST
  /v1/devices/connections` (`agentId`, `deviceId`), or from `edge_tickets=` (a dev
  token for a staging edge). `device_id` is stable per device: generated once and kept
  under a writable state directory (`$STATE_DIRECTORY`, which the systemd unit's
  `StateDirectory=roark-device` sets, else `$XDG_STATE_HOME/roark-device`, else the cache
  directory) unless given (`ROARK_DEVICE_ID` overrides). The link reconnects with
  jittered backoff (1 to 60 s) and a fresh token per attempt; the backoff starts over
  only after a link has held for 60 s, and a draining edge (4013) is retried at once only
  the first time. Two unanswered pings recycle the link, and a wake that finds the last
  ping unanswered for 5 s falls back at once (`edge_unresponsive`). It obeys the edge's
  `reconnect` (drain, turn_refresh, max_age; the old link stays up through `after_ms`
  and past a running conversation) and `close` frames. On `revoked`, `forbidden` or
  `replaced` it asks again only after about an hour. A 403 from the connection route
  means not enabled: it is asked again every 10 min (both jittered). The track sends no
  RTP between conversations. Fallback: if the link is down, goes down under the wake,
  or the edge does not ack the wake within `edge_wake_ack_secs` (3 s; in
  roark-device.toml too; `end` is sent, and the link is recycled) or rejects it, the
  call runs the usual way (mint and join, `warm_session` too), with what was heard
  meanwhile as its pre-roll. `RoarkDevice.fallback_reason` says why
  (`edge_not_connected`, `edge_reconnecting:<why>`, `edge_not_enabled`,
  `edge_unresponsive`, `wake_timeout`, `wake_rejected:<reason>`, `edge_error`), and is
  set before `on_state(CONNECTING)` is called for the fallback call. A `forbidden` or
  `slot_limit` rejection is not retried on the fallback: it plays the error tone. With
  `warm_session` too, the warm session is held only while the link is not up, so the
  two never take two device slots. `stop()` or `end_call()` before the wake has gone
  out sends nothing to the edge. `SpeechBuffer.start()` takes the audio already heard.
- Persistent mode keeps the session tools on the edge ahead of the wake, when the
  edge's `welcome` lists `features: ["device_config"]`. A `device_config{tools,
  toolsHash}` frame goes out when the data channel opens, and again before a wake whose
  tools have changed. `toolsHash` is the lowercase-hex SHA-256 of the exact bytes of
  the tools array in that frame. The wake then carries only `toolsHash`: with 35
  tools, a 20 KB wake needed several round trips on an idle association, and took
  about 0.4 s longer to reach the edge (bedroom-2 to us-east-1: wake_ack in
  0.70-1.11 s, against 0.33-0.49 s for a wake without tools). On
  `wake_rejected{reason: "tools_unknown"}` (the edge lost them), the device sends
  `device_config` again and wakes again with the tools inline and everything heard
  so far. An edge without the feature gets the tools inline in the wake, as before.
- What is said from the wake word until the call connects is no longer dropped: it
  goes out first, at up to 4x real time, then the call carries on live. So "hey
  Jarvis, what's the weather" in one breath is heard whole, although the question
  ends seconds before the call is up. Up to 10 s is kept (`preroll_secs` on
  `RoarkDevice`; 0 drops it, as before), from 200 ms before its first speech; with
  half duplex, the wake tone is kept as silence. `roark-device eval` keeps it off,
  because its turns start once the call is up. A negative or non-finite
  `preroll_secs` is a `ConfigError`. Until the pre-roll has gone out, only a bound
  sized from it drops audio (the oldest first); a consumer that cannot keep up with
  the catch-up gets the usual cap after twice the owed frames.
- `RoarkDevice(warm_session=True)` (`warm_session` in roark-device.toml, `roark-device
  run --warm-session`): while `run()` is idle, a session is minted and opened ahead of
  the wake word, with the agent not started, so the wake goes straight to starting it
  with fresh tools and context (a context that fails at the wake clears the mint's).
  That's about a second sooner from a home connection. It is opened with
  `prewarm: false` (`open_device_session(prewarm=False)`; an API without the field
  opens it as before), so Roark reserves no agent VM for it. It is used only while a
  call of `max_call_secs` would end inside its session token's hour (counted from
  the open request, through suspends on Linux), and replaced 15 s before that limit,
  then the old one is ended. An open in flight is never cancelled: a session nobody
  takes is ended once it opens. If it cannot start (refused, or no offer within
  10 s), a fresh one is minted. It holds one of the project's device slots (3 per
  project and per key by default) while it waits: see the README.
  `open_device_session` and `start_device_session` are the two halves of
  `join_device_session`.

### Changed

- Starting a call is a little faster. The mint and the session share one HTTP client,
  so each call opens two TLS connections rather than three; the second is needed
  because /connect is held open while the offer is polled (`join_device_session(http=...)`,
  which the session closes when it ends). The agent's offer is polled every 50 ms
  rather than every 250 ms (`OFFER_POLL_SECS`), because from a home connection each
  poll is already a 0.2 to 0.5 s round trip. The offer poll asks for a long-poll
  (`waitMs`, `OFFER_LONG_POLL_MS`): an API that has it holds the poll until the offer
  is stored, and one without it answers at once as before. A refused /connect ends
  the wait at once, even while a poll is held, and no poll asks to be held past the
  offer deadline.

### Fixed

- The start of what was said is no longer lost when the call's audio starts late. Before
  the track's first frame, it kept 1 s of live audio (on top of any pre-roll), so a slow
  start (a TURN allocation that timed out: media 2.9 s after the last word on bedroom-2)
  dropped the oldest frames, which are the first words ("The weather like today"). Until
  the first frame it now keeps at least 10 s (the pre-roll bound), or a longer pre-roll
  plus 1 s, with or without a pre-roll. After the first frame the catch-up's bound is as
  before. The "Microphone audio dropped" warning now names the bound that applied.

- A relay (TURN) server that does not answer no longer holds the call start 5 s. The
  device sends its answer only once it has gathered its ICE candidates, and aioice
  waited up to 5 s for the STUN and TURN servers; Roark's prod logs showed two call
  starts on a home connection held 5.7 s this way. The default answerer now waits at
  most 1 s for a UDP relay and 3 s for TCP or TLS (`ice_gather_timeout()`), read at
  each gather. `ice_gather_timeout_secs` in roark-device.toml,
  `ROARK_ICE_GATHER_TIMEOUT_SECS` (empty is unset; a bad value is a `ConfigError` at
  the gather, not at import) or `roark_device.set_ice_gather_timeout()` override it
  for the process, and `none` keeps aioice's 5 s. The cap is fail-safe: an aioice
  without the method or its `timeout` parameter is left alone, with one warning.
- The relay is chosen rather than taken in the TURN provider's order, since aiortc
  uses only the first relay URL: UDP first (`order_ice_servers`,
  `start_device_session(relay=...)`). After a call that could not connect and whose
  answer had no relay candidate, `RoarkDevice` puts the TLS relay first for later
  calls (`RoarkDevice.relay`), so a network that blocks UDP works from the next wake.
  An answer without a relay candidate is logged (`DeviceSession.relayed`).
- `warm_session` with a non-finite `max_call_secs` (NaN) is a `ConfigError`.

## [0.4.0] - 2026-12-26

### Added

- `roark-device run --session-tools` and `roark-device eval --session-tools`, or
  `session_tools = true` in roark-device.toml (`DeviceConfig.session_tools`), send the
  `--tools` as session tools, with up to 64 loaded; `RoarkDevice.from_config` follows
  the setting. `roark-device tools` then prints the entries as each call sends them.
- `context = "..."` in roark-device.toml (`DeviceConfig.context`): text for the
  agent's prompt with each call.
- Session tools follow Roark's limits, so one bad tool can't make Roark refuse
  the whole call. A description over 1024 characters (counted as JavaScript does)
  is cut, with a warning. A tool with a name Roark refuses, a reserved name
  (`RESERVED_TOOL_NAMES`, `handoff_to_...`) or no description is left out, with a
  warning. So is every tool past 64, or past 65,536 bytes of JSON
  (`MAX_SESSION_TOOLS_BYTES`).
  A `Tool` built directly with a timeout outside 1 to 30 s is sent clamped (NaN or
  infinite: the 10 s default), with a warning. A tool whose schema is not valid
  JSON (NaN, Infinity, a set, a lone surrogate) is left out, with a warning.
- `TurnStateEvent` (`turn_state` on the data channel): `user_speaking`,
  `bot_speaking`, `thinking` or `idle`, sent on each change, plus `interrupted` when
  the user cuts the agent off (cascade agents only), after which the device should
  flush queued agent audio. `TURN_STATES` lists them. A state not in the list passes
  through as it came.
- `RoarkDevice.end_call()` ends the call in progress, or the one still starting
  (minting, joining, retrying: it ends as soon as it is up), and keeps `run()`
  going. The device goes back to listening for the wake word, with no end tone.
  The call ends as the new `EndReason.ENDED_BY_DEVICE`, so `on_call_ended` can tell
  it from `stop()`. Until now the only way to end a call from outside was `stop()`,
  which also leaves `run()`. Call it from the event loop's thread.
- `RoarkDevice.trigger()` starts a call as if the wake word had been heard, for a
  button or a tap on a screen. It counts only while `run()` is listening and returns
  whether it was taken; a trigger during a call is dropped. It is safe from any
  thread. The log says `Triggered` rather than `Wake word (...)`.
- Session tools: `RoarkDevice(session_tools=True)` sends the device's tools with
  each call (`tools` on the mint), as full JSON Schemas, for an agent that takes
  its device tools from the device. Up to 64 tools (`MAX_SESSION_TOOLS`) instead
  of 16, and nothing to configure on the agent. `Tool.session_entry()`,
  `ToolRegistry.session_entries()`, `ToolRegistry(max_tools=...)` and
  `load_all(..., max_tools=...)` are the pieces.
- `RoarkDevice(context=...)`: text for the agent's prompt with each call, either
  a string or a function called at each call. An async function runs on the event
  loop and a plain one in a worker thread. Either gets 3 s (`CONTEXT_TIMEOUT_SECS`),
  and a result that is not a string is logged and left out. It is cut to 8 KB.
- `mint_device_conversation` and `join_device_session` take `tools=` and
  `context=`. On connect they replace the values from the mint, which is meant for
  a session opened ahead of the wake.
- `OtherEvent`: an event type this version does not know (one added after
  this release) reaches `on_event` instead of being dropped.

### Changed

- `AgentEvent` now includes `OtherEvent`. Code that matches the union exhaustively
  (a `match` or an `isinstance` chain with an `assert_never`) needs a case for it.
- When the API refuses optional fields it does not know (the local time, `tools`,
  `context`), only those fields are dropped before the request is sent again, one
  retry per field. Only a 400 saying the key is unrecognized counts; any other 400
  that mentions a field (an invalid value, say) is a real refusal. The log line now
  reads "sending mint without them".

### Fixed

- The call's microphone track no longer cuts speech when the microphone hands audio
  over in blocks. A PipeWire graph at a 2048-sample quantum delivers 128 ms at once;
  the track held 100 ms and sent silence the moment it ran dry, so about a fifth of
  the speech was lost or replaced by 20 to 40 ms gaps. It now holds up to 300 ms
  (`MIC_BUFFER_FRAMES`; past that the oldest audio is dropped, with a warning at most
  every 10 s) and, while the microphone is flowing, a frame waits up to 200 ms
  (`MIC_LATE_SECS`) for late audio. It keeps its 20 ms schedule, and after a late
  block it sends up to 4x faster than real time (`MIC_CATCH_UP`) until it is back on
  time, so a hiccup's delay does not stay for the rest of the call. A gap longer than
  the buffered audio plus 200 ms still goes out as silence, with the audio after it
  following. Audio still queued when the call ends is not sent.

## [0.3.0] - 2026-12-26

### Added

- Built-in device tools: `get_time` (the device's local time) and `get_weather`
  (current weather from Open-Meteo, no API key, 8 s timeout). The device answers
  them when the agent calls one and no `--tools` module defines it, so an agent
  made from Roark's Home assistant template works with no tools file. Your own
  tool with the same name always wins, and a tool that is neither yours nor
  built in is still an error. A built-in logs `Built-in device tool get_time
  answered after N ms`. `roark-device tools` lists the built-ins in effect on
  stderr, separate from your own entries on stdout; `roark-device tools --builtin`
  prints their entries. `roark-device eval` counts built-ins as loaded.
- The device sends its local time zone with each call, so Roark can tell the agent
  the local time when the session starts. The mint body carries `timezone`, the
  device's IANA zone, and `utcOffsetMinutes`, which always comes from the device's
  clock. The zone is the new `timezone` setting (roark-device.toml, or
  `ROARK_TIMEZONE`) when set; otherwise it is detected from `$TZ`, `/etc/timezone`,
  the `/etc/localtime` link, then `tzlocal` if installed. When no zone is found,
  only the offset is sent. An unknown `timezone` setting is a configuration
  error. `roark-device run` prints the zone it found. `mint_device_conversation`
  takes `timezone=` and `utc_offset_minutes=`, and `RoarkDevice` takes `timezone=`.
- Against a Roark API that does not accept these fields yet, a 400 that names them
  is retried once without them, with one INFO line, so the call still goes ahead.

### Changed

- `roark-device tools` with no tools of your own now prints `[]`, lists the
  built-ins on stderr and exits 0; before, it said "No device tools" and exited 1.
- `examples/evals/time.toml` checks that the agent says a time, and no longer
  requires a `get_time` call. It passes whether the agent was told the time at
  session start or called the tool.

## [0.2.0] - 2026-12-25

### Added

- `roark-device eval`: scripted conversations against the agent from the device.
  Each scenario (a TOML file) is a real device call with the device tools really
  running, so it lands in Roark as a normal call for collectors and reports, and
  passes or fails locally on its expectations: what the agent says (substrings,
  regexes, per turn), which device tools it calls with which arguments, the end
  reason and the duration. Turns are WAV files or text rendered by a local TTS
  (`say`, `espeak-ng`, or `--tts-command`); `wake_audio` wakes the device with the
  real wake word first. Reports as text, `--json` and `--junit`, with the
  conversation id, transcript link and tool round trips per scenario; exits 0 when
  every scenario passes, 1 when one does not, 78 on a configuration problem.
  `--check` validates a suite without a call. Example suite: `examples/evals`.

### Fixed

- `deploy/roark-device.service` no longer sets `SupplementaryGroups=audio gpio`. On
  Linux without a `gpio` group (Ubuntu, most x86-64 machines) systemd refused to start
  the service. GPIO push-to-talk on a Raspberry Pi needs `SupplementaryGroups=gpio`
  added back; the unit and the README say so.

## [0.1.1] - 2026-12-25

### Fixed

- Half-duplex (the default) muted the microphone for the whole call. The agent's
  WebRTC track sends a frame every 20 ms, silence included, and every frame counted
  as the agent speaking, so the agent greeted you and then heard nothing. Only
  audible frames (above -60 dBFS) count now, in `SoundDeviceAudio` and `MemoryAudio`.
  The agent's silence also no longer holds a quiet call open past `silence_timeout_secs`.
- The agent hanging up (`peerLeft`) ends the call as `agent_ended` (exit 0 with
  `--once`), not `connection_lost`. pipecat no longer logs an ERROR with a
  validation traceback for it.
- One line, not a traceback, for: no microphone or speaker (pointing at
  `roark-device devices` and `--input-device`), PortAudio missing, and an unknown
  wake word in `run`, `test-mic --wake` and `download-models`.
- `run` checks `--wake-word` before the credentials, so a typo is reported first.

### Changed

- Each device tool answer is logged at INFO with its duration, after the
  "Agent called device tool" line.
- Tool entries leave out `"default": null` for optional arguments.
- `WakeWordError` (still a `FileNotFoundError`) and `AudioDeviceError` are
  `ConfigError`s.
- README: Python 3.11 or newer is needed (macOS's built-in `python3` is 3.9).

## [0.1.0] - 2026-12-25

First release.

### Added

- `RoarkDevice` and the `roark-device` CLI (`run`, `run --once`, `test-mic`,
  `devices`, `download-models`, `tools`): say the wake word, talk to your Roark
  agent over a device-channel WebRTC session, and go back to listening.
- Wake words: openWakeWord on onnxruntime (default), push-to-talk (keyboard or
  GPIO) and Porcupine. Audio through PortAudio, half-duplex by default, with
  opt-in SpeexDSP echo cancellation.
- Device tools: `@device.tool` functions the agent calls during a call, run on the
  device, with schema-checked arguments, timeouts and error results. Load them
  with `run --tools` or `tools = [...]` in roark-device.toml.
- Transient failures are retried with backoff; refusals that need a person print
  as one line. Each call prints its conversation id and a transcript link.
- A systemd unit, and a Home Assistant example (`examples/home_assistant`).
