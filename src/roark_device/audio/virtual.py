"""A virtual microphone and speaker: ``SoundDeviceAudio`` with the PortAudio streams replaced.

For a headless simulator (``python -m roark_device.simulate``) and for ``run --audio virtual``.
Only the two hardware streams are virtual. A thread calls the same ``_on_input`` and
``_on_output`` callbacks PortAudio would, every 20 ms on a real-time clock, so the queueing,
the resampling, half-duplex's ``is_playing`` and the echo reference all run the real code.

- The microphone plays a ``MicSource`` (16 kHz mono int16 by default, or any ``input_rate``).
  ``Timeline`` is the usual one: WAV clips and silences, gates that hold the microphone
  silent until something happened (the edge connected, the call started), and an optional
  noise bed under all of it.
- The speaker keeps everything it would have played, silence included, so ``speaker.wav``
  lines up with the microphone's clock. ``plays`` records each ``play()`` call (when, how
  long, whether it was audible), for timings.
- ``EchoPath`` makes the microphone hear the speaker, quieter and a little later, as in a room.
  Without one (the default) nothing of the speaker reaches the microphone.
"""

from __future__ import annotations

import logging
import threading
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from roark_device.audio.aec import EchoCanceller
from roark_device.audio.base import FRAME_MS, SAMPLE_RATE, Pcm, is_audible
from roark_device.audio.resample import Resampler
from roark_device.audio.sounddevice_io import DEFAULT_ECHO_TAIL_SECS, SoundDeviceAudio

logger = logging.getLogger(__name__)

# A USB speakerphone's usual rate: the agent's 48 kHz audio goes through the real resampler.
DEFAULT_VIRTUAL_OUTPUT_RATE = 48_000


def read_wav(path: str | Path, rate: int = SAMPLE_RATE) -> Pcm:
    """A 16-bit PCM WAV as mono int16 at ``rate`` (channels averaged, resampled if needed)."""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: only 16-bit PCM WAV is supported")
        channels, source_rate = w.getnchannels(), w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1).astype(np.int16)
    if source_rate != rate:
        pcm = Resampler(source_rate, rate)(pcm)
    return pcm.astype(np.int16)


def write_wav(path: str | Path, pcm: Pcm, rate: int) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.astype(np.int16).tobytes())


class MicSource(Protocol):
    """What the virtual microphone hears. A source with a ``rate`` attribute (``Timeline``) is
    read at that rate and resampled to the microphone's; without one, ``read`` is asked for
    samples at the microphone's own ``input_rate``."""

    def read(self, samples: int, now: float) -> Pcm:
        """The next ``samples`` of microphone audio; ``now`` is seconds since the mic started."""
        ...


@dataclass
class Clip:
    """Audio the microphone plays once. ``kind`` and ``name`` are for the run summary."""

    pcm: Pcm
    kind: str = "audio"
    name: str = ""


@dataclass
class Silence:
    secs: float


@dataclass
class Gate:
    """The microphone stays silent (the noise bed goes on) until ``ready()``, or ``timeout``.

    ``ready=None`` is a named wait (``edge``, ``in_call``, ``agent_done``, ``idle``) for
    ``run_simulation`` to bind to the device it builds, as ``wait:`` in a scenario file. Left
    unbound, it holds until its timeout.
    """

    name: str
    ready: Callable[[], bool] | None = None
    timeout_secs: float = 60.0


class Wait(Gate):
    """A named wait: ``Wait("edge")`` is ``Gate("edge", ready=None)``, bound by run_simulation."""

    def __init__(self, until: str, timeout_secs: float = 60.0) -> None:
        super().__init__(until, None, timeout_secs)


class StreamSource(Protocol):
    """Live microphone audio for a ``Stream`` step. ``read`` runs on the virtual-audio thread,
    so thread safety is the source's job."""

    def read(self, samples: int, now: float) -> Pcm:
        """Up to ``samples`` of 16 kHz mono int16 (zeros when nothing is queued)."""
        ...

    @property
    def done(self) -> bool:
        """True once the stream has ended: the timeline moves to the next step."""
        ...


@dataclass
class Stream:
    """Audio from a live source, played like a clip that lasts until ``source.done``.

    While the source has nothing queued it gives zeros and the step goes on. A short
    read is padded with zeros, a long one cut to the block.
    """

    source: StreamSource
    name: str = "stream"


Step = Clip | Silence | Gate | Stream


@dataclass
class StepLog:
    index: int
    kind: str
    name: str
    started_at: float
    ended_at: float | None = None
    # A clip: when its last audible 20 ms ended (the last word), on the microphone's clock.
    last_audible_at: float | None = None
    timed_out: bool = False


def last_audible_secs(pcm: Pcm, rate: int) -> float:
    """Where the last audible 20 ms frame of ``pcm`` ends, in seconds from its start."""
    n = rate * FRAME_MS // 1000
    for end in range(pcm.size - pcm.size % n, 0, -n):
        if is_audible(pcm[end - n : end]):
            return min(pcm.size, end) / rate
    return 0.0


class Timeline:
    """Clips, silences and gates in order, then silence; an optional looped noise bed under all."""

    def __init__(
        self,
        steps: list[Step],
        *,
        rate: int = SAMPLE_RATE,
        noise: Pcm | None = None,
        noise_gain_db: float = 0.0,
    ) -> None:
        self.steps = steps
        self.rate = rate
        self._noise = None if noise is None or noise.size == 0 else noise.astype(np.float32)
        self._noise_gain = 10 ** (noise_gain_db / 20)
        self._noise_pos = 0
        self._index = 0
        self._offset = 0  # samples into the current clip or silence
        self._gate_started: float | None = None
        self.log: list[StepLog] = []
        self._lock = threading.Lock()

    @property
    def done(self) -> bool:
        return self._index >= len(self.steps)

    def _begin(self, now: float) -> StepLog:
        step = self.steps[self._index]
        if self.log and self.log[-1].index == self._index:
            return self.log[-1]
        if isinstance(step, Clip):
            entry = StepLog(self._index, step.kind, step.name, now)
        elif isinstance(step, Silence):
            entry = StepLog(self._index, "silence", f"{step.secs:g}s", now)
        elif isinstance(step, Stream):
            entry = StepLog(self._index, "stream", step.name, now)
        else:
            entry = StepLog(self._index, "gate", step.name, now)
        self.log.append(entry)
        return entry

    def _advance(self, now: float) -> None:
        self.log[-1].ended_at = now
        self._index += 1
        self._offset = 0
        self._gate_started = None

    def read(self, samples: int, now: float) -> Pcm:
        with self._lock:
            out = np.zeros(samples, dtype=np.int16)
            filled = 0
            while filled < samples and not self.done:
                step = self.steps[self._index]
                at = now + filled / self.rate
                entry = self._begin(at)
                if isinstance(step, Gate):
                    if self._gate_started is None:
                        self._gate_started = at
                    if step.ready is not None and step.ready():
                        self._advance(at)
                        continue
                    if at - self._gate_started >= step.timeout_secs:
                        entry.timed_out = True
                        logger.warning("Gate %r timed out after %gs", step.name, step.timeout_secs)
                        self._advance(at)
                        continue
                    break  # silent until the next block
                if isinstance(step, Stream):
                    if step.source.done:
                        self._advance(at)
                        continue
                    want = samples - filled
                    got = np.asarray(step.source.read(want, at), dtype=np.int16).reshape(-1)
                    got = got[:want]
                    out[filled : filled + got.size] = got
                    n = self.rate * FRAME_MS // 1000
                    for end in range(got.size, 0, -n):
                        if is_audible(got[max(0, end - n) : end]):
                            entry.last_audible_at = at + end / self.rate
                            break
                    filled = samples
                    break
                if isinstance(step, Silence):
                    total = round(step.secs * self.rate)
                    take = min(samples - filled, total - self._offset)
                else:
                    total = step.pcm.size
                    take = min(samples - filled, total - self._offset)
                    out[filled : filled + take] = step.pcm[self._offset : self._offset + take]
                    if self._offset == 0:
                        entry.last_audible_at = at + last_audible_secs(step.pcm, self.rate)
                self._offset += take
                filled += take
                if self._offset >= total:
                    self._advance(now + filled / self.rate)
            if self._noise is not None:
                idx = (self._noise_pos + np.arange(samples)) % self._noise.size
                self._noise_pos = int((self._noise_pos + samples) % self._noise.size)
                mixed = out.astype(np.float32) + self._noise[idx] * self._noise_gain
                out = np.clip(mixed, -32768, 32767).astype(np.int16)
            return out


@dataclass
class PlayRecord:
    at: float  # seconds since the mic started
    secs: float
    sample_rate: int
    audible: bool


class _BlockResampler:
    """Resamples 20 ms blocks to blocks of exactly ``block`` samples, as a sound card delivers
    them. The resampler's first output is short while its filter fills; that gap goes in front
    as silence, so every later block is whole."""

    def __init__(self, from_rate: int, to_rate: int, block: int) -> None:
        self._resample = Resampler(from_rate, to_rate)
        self._block = block
        self._pending = np.zeros(0, dtype=np.int16)

    def __call__(self, pcm: Pcm) -> Pcm:
        self._pending = np.concatenate((self._pending, self._resample(pcm)))
        short = self._block - self._pending.size
        if short > 0:
            self._pending = np.concatenate((np.zeros(short, dtype=np.int16), self._pending))
        out, self._pending = self._pending[: self._block], self._pending[self._block :]
        return out


@dataclass(frozen=True)
class EchoPath:
    """The speaker as the microphone hears it: ``level_db`` against the level it was played at
    (digital to digital), ``delay_ms`` later.

    With an echo canceller in the hardware, ``level_db`` is what that canceller leaves. The
    microphone's block is made before the speaker's, as a sound card does, so the shortest
    delay is one 20 ms block.
    """

    level_db: float
    delay_ms: float = 40.0

    def __post_init__(self) -> None:
        if self.delay_ms < FRAME_MS:
            raise ValueError(f"an echo path's delay is at least {FRAME_MS} ms")


class _EchoLine:
    """An ``EchoPath`` running: speaker blocks go in, what the microphone hears comes out."""

    def __init__(self, path: EchoPath, speaker_rate: int, mic_rate: int) -> None:
        self._gain = 10 ** (path.level_db / 20)
        self._to_mic = _BlockResampler(speaker_rate, mic_rate, mic_rate * FRAME_MS // 1000)
        # The echo of a speaker block is mixed in from the next microphone block at the
        # earliest: that block is the first 20 ms of the delay.
        delay = round((path.delay_ms - FRAME_MS) * mic_rate / 1000)
        self._pending = np.zeros(delay + mic_rate * FRAME_MS // 1000, dtype=np.float32)

    def played(self, block: Pcm) -> None:
        heard = self._to_mic(block).astype(np.float32) * self._gain
        self._pending = np.concatenate((self._pending, heard))

    def mix_into(self, mic: Pcm) -> Pcm:
        echo, self._pending = self._pending[: mic.size], self._pending[mic.size :]
        if not echo.any():
            return mic
        mixed = mic.astype(np.float32) + echo
        return np.clip(np.rint(mixed), -32768, 32767).astype(np.int16)


@dataclass
class _Capture:
    chunks: list[bytes] = field(default_factory=list)


class VirtualAudio(SoundDeviceAudio):
    """``SoundDeviceAudio`` on virtual streams: a ``MicSource`` in, a recording speaker out."""

    def __init__(
        self,
        mic: MicSource | None = None,
        *,
        input_rate: int = SAMPLE_RATE,
        output_rate: int = DEFAULT_VIRTUAL_OUTPUT_RATE,
        echo_canceller: EchoCanceller | None = None,
        echo_tail_secs: float = DEFAULT_ECHO_TAIL_SECS,
        clock: Callable[[], float] = time.monotonic,
        speaker_sink: Callable[[Pcm, int, float], None] | None = None,
        echo_path: EchoPath | None = None,
    ) -> None:
        super().__init__(
            input_device="virtual",
            output_device="virtual",
            input_rate=input_rate,
            output_rate=output_rate,
            echo_canceller=echo_canceller,
            echo_tail_secs=echo_tail_secs,
        )
        self.mic = mic or Timeline([], rate=input_rate)
        self._clock = clock
        # Called with every 20 ms output block (silence included), the output rate and the
        # time since the mic started, on the virtual-audio thread. Its exceptions are logged.
        self.speaker_sink = speaker_sink
        self.echo_path = echo_path
        self._thread: threading.Thread | None = None
        self._halt = threading.Event()
        self._t0: float | None = None
        self._captured_mic = _Capture()
        self._captured_out = _Capture()
        self.plays: list[PlayRecord] = []

    @property
    def t0(self) -> float | None:
        """The clock's value when the microphone started (time 0 of the run)."""
        return self._t0

    def now(self) -> float:
        """Seconds since the microphone started (0 before it has)."""
        return 0.0 if self._t0 is None else self._clock() - self._t0

    async def start(self) -> None:
        import asyncio

        if self._thread is not None:
            return
        self._loop = asyncio.get_running_loop()
        self._captured = asyncio.Queue(maxsize=100)
        self._to_16k = Resampler(self.input_rate, SAMPLE_RATE)
        self._ref_to_16k = Resampler(self.output_rate, SAMPLE_RATE)
        self._halt.clear()
        self._in_stream = self._out_stream = "virtual"
        self._t0 = self._clock()
        self._thread = threading.Thread(target=self._pace, name="virtual-audio", daemon=True)
        self._thread.start()
        logger.info(
            "Virtual audio started: input at %d Hz, output at %d Hz",
            self.input_rate,
            self.output_rate,
        )

    async def stop(self) -> None:
        self._halt.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._thread = None
        self._in_stream = self._out_stream = None

    def _pace(self) -> None:
        """What PortAudio's callbacks would do: one 20 ms block each way, on a real-time clock."""
        in_block = self.input_rate * FRAME_MS // 1000
        source_rate = int(getattr(self.mic, "rate", self.input_rate))
        source_block = source_rate * FRAME_MS // 1000
        to_input = _BlockResampler(source_rate, self.input_rate, in_block)
        out_block = self.output_rate * FRAME_MS // 1000
        echo = None
        if self.echo_path is not None:
            echo = _EchoLine(self.echo_path, self.output_rate, source_rate)
        assert self._t0 is not None
        n = 0
        while not self._halt.is_set():
            due = self._t0 + n * FRAME_MS / 1000
            wait = due - self._clock()
            if wait > 0:
                time.sleep(wait)
            now = n * FRAME_MS / 1000
            try:
                heard = self.mic.read(source_block, now)
                pcm = to_input(heard if echo is None else echo.mix_into(heard))
                data = pcm.astype(np.int16).tobytes()
                self._captured_mic.chunks.append(data)
                self._on_input(data, in_block, None, None)
                out = bytearray(out_block * 2)
                self._on_output(memoryview(out), out_block, None, None)
                block = bytes(out)
                self._captured_out.chunks.append(block)
                if echo is not None:
                    echo.played(np.frombuffer(block, dtype=np.int16))
                if self.speaker_sink is not None:
                    try:
                        pcm_out = np.frombuffer(block, dtype=np.int16)
                        self.speaker_sink(pcm_out, self.output_rate, now)
                    except Exception:
                        logger.exception("speaker_sink failed")
            except Exception:
                logger.exception("Virtual audio block failed")
            n += 1

    def play(self, pcm: Pcm, sample_rate: int) -> None:
        self.plays.append(
            PlayRecord(self.now(), pcm.size / sample_rate, sample_rate, is_audible(pcm))
        )
        super().play(pcm, sample_rate)

    # --- what was heard and played -----------------------------------------------------------

    def mic_pcm(self) -> Pcm:
        return np.frombuffer(b"".join(self._captured_mic.chunks), dtype=np.int16)

    def speaker_pcm(self) -> Pcm:
        return np.frombuffer(b"".join(self._captured_out.chunks), dtype=np.int16)

    def save(self, directory: str | Path) -> dict[str, Any]:
        """Write ``mic.wav`` and ``speaker.wav`` into ``directory``; their paths."""
        directory = Path(directory)
        mic, speaker = directory / "mic.wav", directory / "speaker.wav"
        write_wav(mic, self.mic_pcm(), self.input_rate)
        write_wav(speaker, self.speaker_pcm(), self.output_rate)
        return {"mic": str(mic), "speaker": str(speaker)}
