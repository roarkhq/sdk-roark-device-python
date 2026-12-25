"""Microphone and speaker through PortAudio (ALSA on a Raspberry Pi), via ``sounddevice``."""

from __future__ import annotations

import asyncio
import collections
import logging
import threading
import time
from typing import Any

import numpy as np

from roark_device.audio.aec import EchoCanceller
from roark_device.audio.base import FRAME_MS, FRAME_SAMPLES, SAMPLE_RATE, Pcm, is_audible
from roark_device.audio.resample import Resampler
from roark_device.errors import AudioDeviceError

logger = logging.getLogger(__name__)

# How long after the speaker stops its sound may still reach the microphone (room echo,
# the device's own output buffer). Half-duplex keeps the microphone closed this long.
DEFAULT_ECHO_TAIL_SECS = 0.35
# Microphone audio kept while nobody reads it, before the oldest is dropped.
_MAX_QUEUED_INPUT_SECS = 2.0


def _sounddevice() -> Any:
    try:
        import sounddevice
    except OSError as e:  # the module imports, but libportaudio2 is missing
        raise AudioDeviceError(
            "PortAudio is not installed. On Raspberry Pi OS or Debian: "
            "sudo apt install libportaudio2"
        ) from e
    return sounddevice


def list_devices() -> str:
    """The audio devices PortAudio sees, as sounddevice prints them."""
    return str(_sounddevice().query_devices())


_SETTING = {"input": "--input-device (input_device", "output": "--output-device (output_device"}


def _no_device(device: int | str | None, kind: str, error: Exception) -> AudioDeviceError:
    what = "microphone" if kind == "input" else "speaker"
    if device is None:
        found = f"No {what}: this machine has no default {kind} device"
    else:
        found = f"No {what} matching {device!r}"
    return AudioDeviceError(
        f"{found} ({error}). List them with `roark-device devices` and pick one with "
        f"{_SETTING[kind]} in roark-device.toml)."
    )


def _device_rate(sd: Any, device: int | str | None, kind: str) -> int:
    try:
        info = sd.query_devices(device, kind)
    except (ValueError, sd.PortAudioError) as e:
        raise _no_device(device, kind, e) from None
    return int(info["default_samplerate"])


class SoundDeviceAudio:
    """The default AudioIO: one input stream and one output stream.

    ``input_device`` and ``output_device`` take a PortAudio index or part of a device
    name (``"USB"``, ``"seeed"``); None is the system default. The hardware runs at its
    own rate, converted to and from the SDK's 16 kHz here.
    """

    def __init__(
        self,
        *,
        input_device: int | str | None = None,
        output_device: int | str | None = None,
        input_rate: int | None = None,
        output_rate: int | None = None,
        echo_canceller: EchoCanceller | None = None,
        echo_tail_secs: float = DEFAULT_ECHO_TAIL_SECS,
    ) -> None:
        self.input_device = input_device
        self.output_device = output_device
        self._input_rate = input_rate
        self._output_rate = output_rate
        self.echo_canceller = echo_canceller
        self.echo_tail_secs = echo_tail_secs

        self._loop: asyncio.AbstractEventLoop | None = None
        self._in_stream: Any = None
        self._out_stream: Any = None
        self._captured: asyncio.Queue[bytes] | None = None
        self._pending = np.zeros(0, dtype=np.int16)
        self._to_16k: Resampler | None = None

        self._out_lock = threading.Lock()
        self._out_buffer = bytearray()
        self._out_resamplers: dict[int, Resampler] = {}
        self._last_audible = 0.0
        # Bytes at the front of _out_buffer up to the end of its last audible chunk.
        self._audible_bytes = 0
        # What the speaker played, for the echo canceller's reference.
        self._played: collections.deque[bytes] = collections.deque(maxlen=200)
        self._ref_to_16k: Resampler | None = None
        self._ref_pending = np.zeros(0, dtype=np.int16)

    @property
    def input_rate(self) -> int:
        return self._input_rate or SAMPLE_RATE

    @property
    def output_rate(self) -> int:
        return self._output_rate or SAMPLE_RATE

    async def start(self) -> None:
        if self._in_stream is not None:
            return
        sd = _sounddevice()
        self._loop = asyncio.get_running_loop()
        self._captured = asyncio.Queue(maxsize=int(_MAX_QUEUED_INPUT_SECS * 1000 / FRAME_MS))
        self._input_rate = self._input_rate or _device_rate(sd, self.input_device, "input")
        self._output_rate = self._output_rate or _device_rate(sd, self.output_device, "output")
        self._to_16k = Resampler(self._input_rate, SAMPLE_RATE)
        self._ref_to_16k = Resampler(self._output_rate, SAMPLE_RATE)
        try:
            self._in_stream = sd.RawInputStream(
                device=self.input_device,
                samplerate=self._input_rate,
                channels=1,
                dtype="int16",
                blocksize=self._input_rate * FRAME_MS // 1000,
                callback=self._on_input,
            )
            self._out_stream = sd.RawOutputStream(
                device=self.output_device,
                samplerate=self._output_rate,
                channels=1,
                dtype="int16",
                blocksize=self._output_rate * FRAME_MS // 1000,
                callback=self._on_output,
            )
            self._in_stream.start()
            self._out_stream.start()
        except sd.PortAudioError as e:
            await self.stop()
            raise AudioDeviceError(
                f"Cannot open the audio devices ({e}). List them with `roark-device devices` "
                "and pick them with --input-device and --output-device."
            ) from None
        logger.info(
            "Audio started: input %s at %d Hz, output %s at %d Hz",
            self.input_device if self.input_device is not None else "default",
            self._input_rate,
            self.output_device if self.output_device is not None else "default",
            self._output_rate,
        )

    async def stop(self) -> None:
        for stream in (self._in_stream, self._out_stream):
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception as e:
                    logger.debug("Closing an audio stream failed: %s", e)
        self._in_stream = None
        self._out_stream = None

    # --- input -------------------------------------------------------------------------------

    def _on_input(self, indata: Any, frames: int, time_info: Any, status: Any) -> None:
        if status:
            logger.debug("Audio input: %s", status)
        data = bytes(indata)
        loop, queue = self._loop, self._captured
        if loop is None or queue is None:
            return
        loop.call_soon_threadsafe(self._enqueue, queue, data)

    @staticmethod
    def _enqueue(queue: asyncio.Queue[bytes], data: bytes) -> None:
        if queue.full():
            queue.get_nowait()  # a slow reader loses the oldest audio, never the newest
        queue.put_nowait(data)

    async def read(self) -> Pcm:
        if self._captured is None or self._to_16k is None:
            raise RuntimeError("audio not started")
        while self._pending.size < FRAME_SAMPLES:
            raw = await self._captured.get()
            converted = self._to_16k(np.frombuffer(raw, dtype=np.int16))
            self._pending = np.concatenate((self._pending, converted))
        frame, self._pending = self._pending[:FRAME_SAMPLES], self._pending[FRAME_SAMPLES:]
        if self.echo_canceller is not None:
            frame = self.echo_canceller.process(frame, self._reference(frame.size))
        return frame

    def drain_input(self) -> None:
        if self._captured is not None:
            while not self._captured.empty():
                self._captured.get_nowait()
        self._pending = np.zeros(0, dtype=np.int16)

    def _reference(self, samples: int) -> Pcm:
        """What the speaker played over the last frame, at 16 kHz, for the echo canceller."""
        assert self._ref_to_16k is not None
        while self._played:
            chunk = self._ref_to_16k(np.frombuffer(self._played.popleft(), dtype=np.int16))
            self._ref_pending = np.concatenate((self._ref_pending, chunk))
        if self._ref_pending.size < samples:
            ref = np.zeros(samples, dtype=np.int16)
            ref[: self._ref_pending.size] = self._ref_pending
            self._ref_pending = np.zeros(0, dtype=np.int16)
            return ref
        ref, self._ref_pending = self._ref_pending[:samples], self._ref_pending[samples:]
        return ref

    # --- output ------------------------------------------------------------------------------

    def play(self, pcm: Pcm, sample_rate: int) -> None:
        resampler = self._out_resamplers.get(sample_rate)
        if resampler is None:
            resampler = Resampler(sample_rate, self.output_rate)
            self._out_resamplers[sample_rate] = resampler
        data = resampler(pcm).tobytes()
        audible = is_audible(pcm)
        with self._out_lock:
            self._out_buffer.extend(data)
            if audible:
                self._audible_bytes = len(self._out_buffer)
                self._last_audible = time.monotonic()

    def clear_playback(self) -> None:
        with self._out_lock:
            self._out_buffer.clear()
            self._audible_bytes = 0

    @property
    def is_playing(self) -> bool:
        with self._out_lock:
            if self._audible_bytes > 0:
                return True
            return time.monotonic() - self._last_audible < self.echo_tail_secs

    def _on_output(self, outdata: Any, frames: int, time_info: Any, status: Any) -> None:
        if status:
            logger.debug("Audio output: %s", status)
        wanted = frames * 2
        with self._out_lock:
            chunk = bytes(self._out_buffer[:wanted])
            del self._out_buffer[:wanted]
            if self._audible_bytes > 0:
                self._audible_bytes = max(0, self._audible_bytes - len(chunk))
                self._last_audible = time.monotonic()
        if len(chunk) < wanted:
            chunk += b"\x00" * (wanted - len(chunk))
        outdata[:] = chunk
        if self.echo_canceller is not None:
            self._played.append(chunk)
