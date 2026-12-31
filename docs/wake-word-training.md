# Training a wake word of our own ("hey roark"): notes for later

**Status: on hold.** The GPU rental was declined (2026-12-31). The shipping default is
microWakeWord's Apache-2.0 `hey_jarvis`, and nothing here runs in CI or ships.

## What a model of our own has to avoid

- openWakeWord's pre-trained models are CC BY-NC-SA 4.0. **So is its precomputed negative
  feature set**, `openwakeword_features_ACAV100M_2000_hrs_16bit.npy` (17.3 GB, Hugging Face
  `davidscripka/openwakeword_features`), and its validation features. Training on them
  would carry the NC-SA terms into our weights.
- macOS `say` output is licensed for personal, non-commercial use. Do not train on it.
  (The fixture scorer's `say` clips are local test input, never shipped.)
- FMA and AudioSet clips have mixed licenses or are sourced from YouTube. Leave them out, or check each clip.

## Recipe (either engine: openWakeWord `.onnx` or microWakeWord `.tflite`)

1. **Positives:** [piper-sample-generator](https://github.com/rhasspy/piper-sample-generator)
   (MIT) or Piper voices with CC BY 4.0 data (`en_US-libritts-high`, `en_GB-vctk-medium`).
   Make 50–100k clips of the phrase in its spellings ("hey roark", "hey, roark"), with
   speaker, length and noise scales sampled. Settle the pronunciation first ("rork" or
   "roe-ark"). Also make ~20k adversarial negatives: "hey rory", "hey rock", "hey mark",
   "hey clark", "hey lark", "hey charles", and bare "roark" or "rourke".
2. **Negatives and background:** LibriSpeech (CC BY 4.0) or Common Voice (CC0) speech, MUSAN
   noise and music (check each part), and our own room tone. Use 200–500 h, through
   `compute_features_from_generator` (openWakeWord), or microWakeWord's feature pipeline.
3. **Room impulse responses:** BIRD (CC BY), or MIT environmental IRs (check the license).
4. **Train:** openWakeWord `train.py --training_config custom_model.yml` with `n_samples`
   50000 or more, `steps` 50000, `target_false_positives_per_hour` 0.2, and our own feature
   file in place of ACAV100M. Or microWakeWord's training notebook, for a `.tflite` that the
   default engine runs as is (a `.json` manifest next to it).
5. **Validate:** `python -m roark_device.simulate.fixtures --wake-word <model> --phrase "Hey
   Roark"`. Add a Piper set (`sim/wake-fixtures/make_piper_fixtures.py`, with the phrase
   changed), consented real recordings, and hours of real room audio for false wakes per hour.

**Cost estimate:** 5–15 GPU-hours on one T4, A10 or L4 (about $5–30 rented), plus 3–5
engineer-days, mostly data and validation. A 24 GB Mac without a GPU can train (step 4),
but steps 1–2 at full scale would peg its CPU for most of a day.

## What the prototype showed (2026-12-30, not shipped)

A two-layer head on openWakeWord's Apache-2.0 feature models took about 5 CPU-minutes to
train, on `say` voices kept apart from the scorer's. It fired on 24/24 of the fixture
scorer's "Hey Roark" clips and 0/4 of its negatives. It falsely fired on 1.1% of 360
held-out sentences ("Hey Lark", "Hey Charles") and 0.8% of 240 real speakers. So "hey roark" is
easy to tell apart. The prototype itself is not usable, because it was trained on `say`.
