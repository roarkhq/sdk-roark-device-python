# Changelog

All notable changes to `roark-device` are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0]

### Added

- `RoarkDevice`, the run loop: wake word, earcon, mint and join a device-channel
  session, talk, end, and back to idle. Transient failures are retried with
  exponential backoff. Refusals that need a person to act (device sessions off,
  a bad key, out of credit) are never retried. A call that drops is ended, not resumed.
- Signalling on the device channel: `POST /v1/agent/{agentId}/conversations` with
  `channel: "device"`, then the five `/v1/web/voice/sessions` calls, with no `Origin`.
- Audio through PortAudio (`SoundDeviceAudio`), streaming resampling, half-duplex
  by default, and opt-in SpeexDSP echo cancellation.
- Wake words: openWakeWord's models on onnxruntime (default), push-to-talk
  (keyboard or GPIO), and Porcupine.
- Typed agent events, mirroring the web SDK.
- Device tools: the `@device.tool` registry with JSON schemas, and the
  data-channel listener. Not live yet: Roark agents do not call device tools yet.
- `roark-device` CLI: `run`, `test-mic`, `devices`, `download-models`, `tools`.
- `run --once`: one wake, one call, then an exit code (0 ok, 1 failed, 78 configuration).
- Every call prints its conversation id and a link to its transcript in the Roark app.
- Refusals to start a call print as one line with what to do about them.
- A systemd unit template and a Home Assistant example stub.
