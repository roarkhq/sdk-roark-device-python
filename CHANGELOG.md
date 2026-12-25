# Changelog

All notable changes to `roark-device` are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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
