"""Make the simulator's room impulse responses (src/roark_device/audio/rooms.npz).

    pip install pyroomacoustics==0.11.1
    python sim/rooms/make_impulse_responses.py            # write them
    python sim/rooms/make_impulse_responses.py --check    # compare with the shipped file

Synthesised with pyroomacoustics (MIT) by the image source method: no recorded responses, and
nothing random, so a run gives the same file. pyroomacoustics is a tool for this script only,
not a dependency of roark-device.

Each response is scaled so that the direct sound of a source 1 m from the microphone has
amplitude 1. A source further off is quieter and, against its direct sound, more reverberant.
The times start at the source, so the travel time is part of the response.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pyroomacoustics as pra

RATE = 16_000
OUT = Path(__file__).parents[2] / "src" / "roark_device" / "audio" / "rooms.npz"
DEVICE_HEIGHT = 0.8  # a bedside table, a shelf, a worktop
MOUTH_HEIGHT = 1.5
# The device's own speaker, beside its microphone.
SPEAKER_OFFSET = (0.12, 0.05, -0.03)

# size (m), RT60 (s), the device, a caller near it and one across the room. The sizes and
# reverberation times are typical of furnished rooms of each kind, not of a measured one.
ROOMS = {
    "small-bedroom": {
        "size": (3.4, 3.0, 2.4),
        "rt60": 0.30,
        "device": (0.5, 0.6, DEVICE_HEIGHT),
        "near": (0.95, 1.05, 1.1),
        "across-room": (2.8, 2.4, MOUTH_HEIGHT),
    },
    "living-room": {
        "size": (5.6, 4.4, 2.5),
        "rt60": 0.45,
        "device": (0.6, 1.5, DEVICE_HEIGHT),
        "near": (1.2, 1.9, 1.1),
        "across-room": (4.6, 3.2, MOUTH_HEIGHT),
    },
    "kitchen": {
        "size": (4.2, 3.2, 2.5),
        "rt60": 0.60,
        "device": (0.4, 0.7, 0.95),
        "near": (0.95, 1.1, MOUTH_HEIGHT),
        "across-room": (3.5, 2.6, MOUTH_HEIGHT),
    },
}


def impulse_response(
    size: tuple[float, ...], rt60: float, source: tuple[float, ...], mic: tuple[float, ...]
) -> np.ndarray:
    absorption, max_order = pra.inverse_sabine(rt60, size)
    room = pra.ShoeBox(size, fs=RATE, materials=pra.Material(absorption), max_order=max_order)
    room.add_source(list(source))
    room.add_microphone(list(mic))
    room.compute_rir()
    h = np.asarray(room.rir[0][0], dtype=np.float64)
    h = h[pra.constants.get("frac_delay_length") // 2 :]  # the delay filter's own lead
    # An image source's amplitude is 1/distance (1/(4 pi d) in some versions): scale by the
    # direct sound, so a source at 1 m has amplitude 1 whichever it is.
    distance = float(np.linalg.norm(np.subtract(source, mic)))
    at = round(distance / pra.constants.get("c") * RATE)
    direct = np.sqrt(np.sum(h[max(0, at - 8) : at + 9] ** 2))
    free = pra.ShoeBox(size, fs=RATE, materials=pra.Material(1.0), max_order=0)
    free.add_source(list(source))
    free.add_microphone(list(mic))
    free.compute_rir()
    anechoic = np.sqrt(np.sum(np.asarray(free.rir[0][0]) ** 2))
    assert 0.5 < direct / anechoic < 2
    h /= anechoic * distance
    # Cut the tail once what is left is 60 dB under the whole.
    left = np.cumsum(h[::-1] ** 2)[::-1]
    return h[: int(np.flatnonzero(left > left[0] * 1e-6)[-1]) + 1].astype(np.float32)


def make() -> dict[str, np.ndarray]:
    out = {}
    for name, room in ROOMS.items():
        mic = room["device"]
        for place in ("near", "across-room"):
            out[f"{name}/{place}"] = impulse_response(room["size"], room["rt60"], room[place], mic)
        speaker = tuple(np.add(mic, SPEAKER_OFFSET))
        out[f"{name}/speaker"] = impulse_response(room["size"], room["rt60"], speaker, mic)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="compare with the shipped file")
    args = parser.parse_args()
    made = make()
    for name, h in made.items():
        peak = int(np.argmax(np.abs(h)))
        early = np.sum(h[: peak + RATE // 20] ** 2)
        late = np.sum(h[peak + RATE // 20 :] ** 2)
        c50 = 10 * np.log10(early / late)
        print(
            f"{name:28} {h.size / RATE:.2f} s, peak at {1000 * peak / RATE:4.1f} ms, "
            f"level {10 * np.log10(np.sum(h**2)):+5.1f} dB, C50 {c50:4.1f} dB, "
            f"RT60 {pra.experimental.measure_rt60(h, fs=RATE, decay_db=30):.2f} s"
        )
    if args.check:
        with np.load(OUT) as shipped:
            same = set(shipped.files) == set(made) and all(
                shipped[k].shape == v.shape and np.allclose(shipped[k], v, atol=1e-5)
                for k, v in made.items()
            )
        print("the shipped file is the same" if same else "the shipped file DIFFERS")
        return 0 if same else 1
    np.savez_compressed(OUT, **made)
    print(f"{OUT}: {OUT.stat().st_size / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
