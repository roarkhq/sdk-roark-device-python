"""A wake-word fixture set from Piper voices whose data allows any use (CC BY 4.0).

    python -m venv .piper && .piper/bin/pip install piper-tts==1.9.3
    # the two voices (rhasspy/piper-voices on Hugging Face), into VOICES_DIR:
    #   en/en_US/libritts/high/en_US-libritts-high.onnx(.json)   LibriTTS, CC BY 4.0, 904 speakers
    #   en/en_GB/vctk/medium/en_GB-vctk-medium.onnx(.json)        VCTK, CC BY 4.0, 109 speakers
    .piper/bin/python sim/wake-fixtures/make_piper_fixtures.py VOICES_DIR OUT_DIR
    python -m roark_device.simulate.fixtures --score OUT_DIR       # neg-*.wav are the negatives

Piper (GPL-3.0) is only the tool that speaks: it is not a dependency of this package,
and the audio it makes carries the voices' data licenses (CC BY 4.0: credit LibriTTS,
Zen et al. 2019, and VCTK, Yamagishi et al. 2019, CSTR Edinburgh). Neither voice is
macOS `say`, whose output is for personal use.

Which speakers say what is fixed by a seed, before any model scores a clip, so the set
favours no engine. The WAVs are 22.05 kHz as Piper makes them; the scorer resamples.
"""

from __future__ import annotations

import json
import random
import sys
import wave
from pathlib import Path

from piper_tts import PiperVoice, SynthesisConfig

POSITIVES = ("Hey Jarvis", "Hey, Jarvis.")
# The scorer's own negatives, everyday speech, and names that sound like the wake word.
NEGATIVES = (
    "What is the weather like today",
    "Hey Marvin, harvest the carrots",
    "Hey Siri, play some jazz",
    "Jars of jam are on the shelf",
    "Can I get a coffee with oat milk",
    "The train to Boston leaves at noon",
    "Hey, can you help me with this box",
    "Remind me to water the plants tomorrow",
    "Hey Mom, where's the remote",
    "I'd like to book a table for four",
    "Play the next song please",
    "My password isn't working again",
    "Hey buddy, nice to see you",
    "What's on my calendar today",
    "Hey Rachel, how was the trip",
    "How far is the nearest gas station",
    "The report is due on Friday",
    "Hey Ryan, pass the salt",
    "Is it cold outside",
    "Call the plumber about the leak",
    "I parked near the market",
    "Hey Charles, are you awake",
    "Hey Travis, over here",
    "Hey Harvey, it's me",
    "Hey Mavis, good morning",
    "Hey Davis, the car is ready",
    "Hey Garvey, look at this",
    "Hey Marcus, come here",
    "Hey Charlie, wait up",
    "Harvest season is in the fall",
    "Turn off the lights in the kitchen",
    "Set a timer for twenty minutes",
)
VOICES = (("en_US-libritts-high", 40), ("en_GB-vctk-medium", 20))  # speakers drawn per voice
NEGATIVE_SPEAKERS = 6  # each negative, said by this many of the drawn speakers
LENGTH_SCALES = (0.9, 1.0, 1.15)  # faster, Piper's default, slower


def main(voices_dir: Path, out: Path) -> None:
    rng = random.Random(0)
    out.mkdir(parents=True, exist_ok=True)
    speakers: list[tuple[str, int]] = []
    loaded: dict[str, PiperVoice] = {}
    for name, count in VOICES:
        voice = PiperVoice.load(voices_dir / f"{name}.onnx")
        loaded[name] = voice
        speakers += [(name, s) for s in sorted(rng.sample(range(voice.config.num_speakers), count))]
    manifest = []

    def say(kind: str, n: int, text: str, voice: str, speaker: int, scale: float) -> None:
        path = out / f"{kind}-{n:03d}.wav"
        cfg = SynthesisConfig(speaker_id=speaker, length_scale=scale)
        with wave.open(str(path), "wb") as w:
            loaded[voice].synthesize_wav(text, w, syn_config=cfg)
        clip = {"file": path.name, "text": text, "voice": voice, "speaker": speaker}
        manifest.append({**clip, "lengthScale": scale})

    n = 0
    for i, (voice, speaker) in enumerate(speakers):
        for j, text in enumerate(POSITIVES):
            say("pos", n, text, voice, speaker, LENGTH_SCALES[(i + j) % len(LENGTH_SCALES)])
            n += 1
    n = 0
    for i, text in enumerate(NEGATIVES):
        for k in range(NEGATIVE_SPEAKERS):
            voice, speaker = speakers[(i * NEGATIVE_SPEAKERS + k) % len(speakers)]
            say("neg", n, text, voice, speaker, LENGTH_SCALES[n % len(LENGTH_SCALES)])
            n += 1
    (out / "manifest.json").write_text(json.dumps({"clips": manifest}, indent=1) + "\n")
    print(f"{len(manifest)} clips in {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
