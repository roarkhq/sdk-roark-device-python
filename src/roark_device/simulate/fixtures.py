"""Wake-word fixtures, offline: make clips with macOS ``say`` and score them on the real engine.

    python -m roark_device.simulate.fixtures --out sim-runs/fixtures
    python -m roark_device.simulate.fixtures --score my-recordings/
    python -m roark_device.simulate.fixtures --wake-word my_model.onnx --phrase "Hey Roark"

Each clip is scored as the device hears it (1 s of silence either side, fed in 20 ms frames)
by the real wake-word engine (microWakeWord for the built-in names and .json models,
openWakeWord for an .onnx). Exit code 0 when at least one wake clip fires and no
negative clip does.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from roark_device.audio.base import FRAME_SAMPLES, SAMPLE_RATE, Pcm
from roark_device.audio.virtual import read_wav
from roark_device.simulate.scenario import SayAudio

VOICES = (
    "Samantha",
    "Daniel",
    "Karen",
    "Moira",
    "Fred",
    "Albert",
    "Rishi",
    "Tara",
    "Eddy (English (US))",
    "Reed (English (US))",
    "Flo (English (US))",
    "Shelley (English (UK))",
)
RATES = (140, 180)
WAKE_PHRASE = "Hey Jarvis"
NEGATIVE_PHRASES = (
    "What is the weather like today",
    "Hey Marvin, harvest the carrots",
    "Hey Siri, play some jazz",
    "Jars of jam are on the shelf",
)


@dataclass
class Score:
    path: Path
    positive: bool
    max_score: float
    fired: bool


def score_clip(engine: Any, pcm: Pcm) -> tuple[float, bool]:
    """The clip's highest score and whether it fired, on an engine with ``last_score``."""
    pad = np.zeros(SAMPLE_RATE, dtype=np.int16)
    audio = np.concatenate((pad, pcm, pad))
    engine.reset()
    best, fired = 0.0, False
    for i in range(0, audio.size - FRAME_SAMPLES + 1, FRAME_SAMPLES):
        fired |= engine.feed(audio[i : i + FRAME_SAMPLES])
        best = max(best, engine.last_score)
    return best, fired


def make_fixtures(out: Path, phrase: str = WAKE_PHRASE) -> list[tuple[Path, bool, str]]:
    says = [(SayAudio(phrase, v, r), True) for v in VOICES for r in RATES]
    says += [
        (SayAudio(t, VOICES[i % len(VOICES)], 160), False) for i, t in enumerate(NEGATIVE_PHRASES)
    ]
    return [(s.render(out), positive, f"{s.text!r} {s.voice} {s.rate}") for s, positive in says]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m roark_device.simulate.fixtures", description=__doc__
    )
    p.add_argument("--out", default="sim-runs/fixtures", help="where the `say` clips go")
    p.add_argument(
        "--score", metavar="DIR", help="score the WAVs in DIR instead (neg*.wav are negatives)"
    )
    p.add_argument("--wake-word", default="hey_jarvis")
    p.add_argument(
        "--phrase", default=WAKE_PHRASE, help="what the wake clips say, for your own model"
    )
    p.add_argument("--threshold", type=float, help="default: the engine's own (the model's cutoff)")
    args = p.parse_args(argv)

    from roark_device.cli import wake_word_engine
    from roark_device.wakeword.models import check_wake_word

    check_wake_word(args.wake_word)
    if args.score:
        found = sorted(Path(args.score).glob("*.wav"))
        clips = [(f, not f.name.startswith("neg"), f.name) for f in found]
    else:
        clips = make_fixtures(Path(args.out), args.phrase)
    engine = wake_word_engine(args.wake_word, args.threshold)
    scores = []
    for path, positive, label in clips:
        best, fired = score_clip(engine, read_wav(path))
        scores.append(Score(path, positive, best, fired))
        kind = "wake" if positive else "neg "
        print(f"{kind} {'FIRED' if fired else '  -  '} max {best:.3f}  {label}  ({path})")
    wakes = [s for s in scores if s.positive]
    negs = [s for s in scores if not s.positive]
    hits = sum(s.fired for s in wakes)
    false_hits = sum(s.fired for s in negs)
    print(f"\n{hits}/{len(wakes)} wake clips fired; {false_hits}/{len(negs)} negatives fired")
    return 0 if hits and not false_hits else 1


if __name__ == "__main__":
    sys.exit(main())
