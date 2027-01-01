# Third-party notices: wake-word engines, models and simulator rooms

roark-device itself is MIT (LICENSE). Its wake-word engines and models, and the tool behind its
simulated rooms, come from these projects, under these licenses. None of them is CC BY-NC-SA or
otherwise non-commercial.

## The default: microWakeWord (the `[wakeword]` extra)

| What | Where it comes from | License |
|---|---|---|
| Engine: pymicro-wakeword 2.5 (`pymicro-wakeword>=2.5,<3`) | PyPI, [OHF-Voice/pymicro-wakeword](https://github.com/OHF-Voice/pymicro-wakeword), Open Home Foundation | Apache-2.0 |
| Audio features: pymicro-features 2 (its dependency) | PyPI, [OHF-Voice/pymicro-features](https://github.com/OHF-Voice/pymicro-features), the TensorFlow Lite micro frontend | Apache-2.0 |
| TensorFlow Lite C library, bundled in the pymicro-wakeword wheel | TensorFlow, Google | Apache-2.0 |
| Wake models `hey_jarvis` (the default), `alexa`, `hey_mycroft`, `okay_nabu`: `.tflite` weights and `.json` manifests, bundled in the pymicro-wakeword wheel | [esphome/micro-wake-word-models](https://github.com/esphome/micro-wake-word-models) `models/v2`. `hey_jarvis.tflite` is byte-identical to that repo's `models/v2/hey_jarvis.tflite` at commit `40ff33f5`, SHA-256 `21a7976add39ee24ec96c63d96b7aaa18e24d1d9824b963e451da8feb4b78b77`. Trained by Kevin Ahrendt with [microWakeWord](https://github.com/kahrendt/microWakeWord) (Apache-2.0) | Apache-2.0, **including the trained weights** |

The model collection's NOTICE reads, in part: "ESPHome micro_wake_word Model Collection.
Copyright 2024-2026 Open Home Foundation. Licensed under the Apache License, Version 2.0.
The license covers the entire contents of this repository, including the trained model
weights (.tflite) and their manifests (.json). [...] Wake word names may refer to products,
services, or characters owned by third parties. Those names are used only to identify what
each model detects. No affiliation with or endorsement by their owners is claimed, and the
Apache License grants no rights to any third-party trademark."

roark-device does not copy the models. They ship inside the pymicro-wakeword wheel, with its
LICENSE. A product that redistributes them, such as a device image, should carry the
Apache-2.0 text and the notice above.

## openWakeWord (the `[openwakeword]` extra): your own models only

| What | Where it comes from | License |
|---|---|---|
| Engine: `roark_device.wakeword.openwakeword` | this package; a re-implementation of openWakeWord's streaming pipeline, which does not use the `openwakeword` package | MIT (this package) |
| `embedding_model.onnx`, downloaded by `roark-device download-models` or on first use | openWakeWord release v0.5.1; Google's [speech_embedding](https://tfhub.dev/google/speech_embedding/1) | Apache-2.0 (Google) |
| `melspectrogram.onnx`, the same way | openWakeWord release v0.5.1; torch's melspectrogram exported to ONNX | openWakeWord's code is Apache-2.0. Its README gives this file no license of its own |
| onnxruntime | PyPI, Microsoft | MIT |

openWakeWord's **pre-trained wake models** (`hey_jarvis_v0.1.onnx`, `alexa_v0.1.onnx`,
`hey_mycroft_v0.1.onnx`, `hey_rhasspy_v0.1.onnx`) are **CC BY-NC-SA 4.0 (non-commercial)**.
roark-device 0.6.0 and earlier downloaded them. Later releases do not name, download or ship them.

## Porcupine (the `[porcupine]` extra)

pvporcupine is Picovoice's commercial engine. It needs your own Picovoice access key and
license terms.

## Test audio (`sim/wake-fixtures/make_piper_fixtures.py`)

That script makes its clips with [Piper](https://github.com/OHF-Voice/piper1-gpl) (GPL-3.0, a
tool run separately, not a dependency). It uses two voices whose training data is CC BY 4.0:
`en_US-libritts-high` (LibriTTS, Zen et al. 2019, trained from scratch) and
`en_GB-vctk-medium` (VCTK, Yamagishi et al., CSTR, University of Edinburgh, fine-tuned from
Hi-Fi TTS 92, CC BY 4.0). The clips are not part of the package.

## Simulator rooms (`src/roark_device/audio/rooms.npz`)

| What | Where it comes from | License |
|---|---|---|
| The nine room impulse responses in the package | synthesised by `sim/rooms/make_impulse_responses.py` from the room sizes written in it. No recorded responses, and no one else's data | MIT (this package) |
| pyroomacoustics 0.11.1, the tool that computes them. Run separately, not a dependency and not in the package | PyPI, [LCAV/pyroomacoustics](https://github.com/LCAV/pyroomacoustics) | MIT |
