"""One call, from the joined WebRTC connection to its end: audio both ways, events, the end.

A call ends at the first of:

- the agent's ``ended`` event, the agent leaving (``peerLeft``), or the session
  reading ENDED or FAILED;
- the person saying a stop phrase (matched on the agent's transcript of them);
- nobody speaking for ``silence_timeout_secs``, or the call reaching ``max_call_secs``;
- the connection failing (ICE or DTLS). A dropped call is never resumed: the
  device ends the session and goes back to listening for the wake word;
- ``Call.stop()``.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import fractions
import inspect
import logging
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from roark_device.audio.base import (
    FRAME_SAMPLES,
    SAMPLE_RATE,
    AudioIO,
    Pcm,
    dbfs,
    is_audible,
    silence,
)
from roark_device.audio.earcon import WAKE_TONE_CUT_DB, WakeToneFilter
from roark_device.audio.resample import Resampler, frame_to_mono
from roark_device.events import (
    AgentEvent,
    EndedEvent,
    ErrorEvent,
    TranscriptEvent,
    parse_agent_event,
)
from roark_device.signaling import DeviceSession
from roark_device.tools import ToolCallListener, ToolRegistry

logger = logging.getLogger(__name__)

WEBRTC_RATE = 48_000
_WEBRTC_FRAME = WEBRTC_RATE * 20 // 1000
# Microphones often hand audio over in blocks, not 20 ms at a time: a PipeWire graph at a
# 2048-sample quantum delivers 128 ms of 16 kHz audio at once. The outgoing track holds up
# to this much beyond what it owes its schedule (counting at most this much owed), and
# drops the oldest past it...
MIC_BUFFER_FRAMES = 15  # 300 ms
# ...and, once the microphone is flowing, a frame that is due waits this long for late audio
# instead of going out as silence. A gap longer than the buffered audio plus this still
# goes out as silence; the audio after it follows rather than being lost.
MIC_LATE_SECS = 0.2
# The track keeps its 20 ms schedule from the first frame. Behind it (after a late block, or
# a stall, or with audio from before the call connected), it sends this much faster than real time
# until it is back on time, so a delay is caught up rather than kept for the rest of the call.
MIC_CATCH_UP = 4.0
# What the microphone hears from the wake word until the call connects goes out first
# (so "hey Jarvis, what's the weather" in one breath is heard whole), up to this much...
PREROLL_MAX_SECS = 10.0
# ...starting this long before the first speech in it (leading silence is not sent).
PREROLL_LEAD_SECS = 0.2
_FRAME_SECS = 0.02
_PREROLL_FRAMES = int(PREROLL_MAX_SECS / _FRAME_SECS)
# Room after what is preloaded, and the catch-up's starting bound for audio queued before the
# first frame (until that frame, at least _PREROLL_FRAMES are kept).
_MIC_PRESTART_FRAMES = 50  # 1 s
# A catch-up may take this many times the frames it owes before it ends regardless (at
# 4x it needs 4/3 of them): a consumer that cannot keep up gets the usual cap after that.
_CATCH_UP_BUDGET = 2
_MIC_POLL_SECS = 0.005
_DROP_WARNING_SECS = 10.0

# The offerer treats a peer without a ping for 3 s as gone; the browser pings every second.
PING_INTERVAL_SECS = 1.0
CONNECT_TIMEOUT_SECS = 15.0
STATUS_POLL_SECS = 2.0
# Microphone level above which someone is taken to be speaking.
SPEECH_DBFS = -45.0
# How long to let the agent's last words play out after it ends the call.
DRAIN_SECS = 4.0

EventCallback = Callable[[AgentEvent], Awaitable[None] | None]


class EndReason:
    AGENT_ENDED = "agent_ended"
    SESSION_ENDED = "session_ended"
    STOP_PHRASE = "stop_phrase"
    SILENCE_TIMEOUT = "silence_timeout"
    MAX_DURATION = "max_duration"
    CONNECTION_LOST = "connection_lost"
    CONNECT_TIMEOUT = "connect_timeout"
    STOPPED = "stopped"
    # RoarkDevice.end_call(): the device ended the call and keeps listening (no end tone).
    ENDED_BY_DEVICE = "ended_by_device"
    ERROR = "error"


@dataclass(frozen=True)
class CallResult:
    reason: str
    session_id: str
    duration_secs: float
    connected: bool
    detail: str | None = None
    # The conversation's id, and its transcript in the Roark app when that is known.
    conversation_id: str | None = None
    url: str | None = None

    @property
    def ok(self) -> bool:
        """The call came up and ended normally (not dropped, timed out or failed)."""
        return self.connected and self.reason not in (
            EndReason.CONNECTION_LOST,
            EndReason.CONNECT_TIMEOUT,
            EndReason.ERROR,
        )


def _mic_track_class() -> type:
    from aiortc.mediastreams import MediaStreamError, MediaStreamTrack

    class MicTrack(MediaStreamTrack):
        """The microphone as the call's outgoing audio, paced at 20 ms frames of 48 kHz.

        Takes the microphone in 20 ms frames or in blocks of them (see ``MIC_BUFFER_FRAMES``).
        ``clock`` and ``sleep`` are there for tests.
        """

        kind = "audio"

        def __init__(
            self,
            *,
            clock: Callable[[], float] = time.monotonic,
            sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
        ) -> None:
            super().__init__()
            self._clock = clock
            self._sleep = sleep
            self._queue: collections.deque[Pcm] = collections.deque()
            self._up = Resampler(SAMPLE_RATE, WEBRTC_RATE)
            self._pending = np.zeros(0, dtype=np.int16)
            self._start: float | None = None
            self._timestamp = 0
            # Catching up on audio from before the call connected: only the hard bound drops,
            # for at most _catch_up_left more frames.
            self._catching_up = False
            self._catch_up_left = 0
            self._hard_cap = _MIC_PRESTART_FRAMES
            # No audio yet, or the microphone stopped: frames go out as silence on time.
            self._starved = True
            self._warned_at: float | None = None
            self.underruns = 0  # times the microphone stopped mid-stream (silence went out)
            self.dropped = 0  # microphone frames dropped because the buffer was full

        def _behind(self) -> int:
            """Frames the track owes its schedule (none before it sends)."""
            if self._start is None:
                return 0
            due = self._start + self._timestamp / WEBRTC_RATE
            return max(0, int((self._clock() - due) / _FRAME_SECS))

        def push(self, frame: Pcm) -> None:
            self._queue.append(frame)
            if self._start is None:
                # Not sending yet: media can start seconds after the answer (a TURN timeout:
                # 2.9 s on bedroom-2), and dropping the oldest here loses the first words.
                # So at least the pre-roll bound is kept, pre-roll or not.
                cap = max(self._hard_cap, _PREROLL_FRAMES)
            elif self._catching_up:
                # Catching up on what was said while connecting (and what came meanwhile):
                # nothing is late yet, so only the hard bound drops.
                cap = self._hard_cap
            else:
                # Room for what the track owes its schedule, but only so much: a consumer
                # that cannot keep up even at MIC_CATCH_UP must not let the delay grow.
                cap = MIC_BUFFER_FRAMES + min(self._behind(), MIC_BUFFER_FRAMES)
            self._drop_to(cap)

        def _drop_to(self, cap: int) -> None:
            while len(self._queue) > cap:
                self._queue.popleft()
                self.dropped += 1
                now = self._clock()
                if self._warned_at is None or now - self._warned_at >= _DROP_WARNING_SECS:
                    self._warned_at = now
                    logger.warning(
                        "Microphone audio dropped: more than %d ms queued for the call "
                        "(%d frames dropped so far)",
                        cap * 20,
                        self.dropped,
                    )

        def preload(self, frames: Sequence[Pcm]) -> None:
            """Audio from before the call connected: it goes out first, faster than real time."""
            if not frames:
                return
            self._queue.extendleft(reversed(list(frames)))
            # Room for the live audio that comes before WebRTC asks for the first frame too.
            self._hard_cap = max(
                self._hard_cap,
                len(self._queue) + max(_MIC_PRESTART_FRAMES, 2 * MIC_BUFFER_FRAMES),
            )
            if self._start is not None:  # before then, the first frame counts it as owed
                self._start -= len(frames) * _FRAME_SECS
                self._begin_catch_up(len(frames))

        def _begin_catch_up(self, owed: int) -> None:
            self._catching_up = True
            self._catch_up_left += _CATCH_UP_BUDGET * owed
            self._hard_cap = max(self._hard_cap, len(self._queue) + 2 * MIC_BUFFER_FRAMES)

        async def _late_frame(self) -> bool:
            """Wait for audio that is due but not here yet; False if the microphone stopped."""
            waited = 0.0
            while not self._queue:
                if waited >= MIC_LATE_SECS:
                    return False
                await self._sleep(_MIC_POLL_SECS)
                waited += _MIC_POLL_SECS
            return True

        async def recv(self) -> Any:
            import av

            if self.readyState != "live":
                raise MediaStreamError
            if self._start is None:
                # Whatever was queued before WebRTC asked for the first frame (what was said
                # while connecting, and what came while the connection started its audio)
                # is owed: it is caught up, not kept as delay for the rest of the call.
                owed = max(0, len(self._queue) - 1)  # all but the frame going out now
                self._start = self._clock() - owed * _FRAME_SECS
                if owed > 1:
                    self._begin_catch_up(owed)
            else:
                self._timestamp += _WEBRTC_FRAME
                wait = self._start + self._timestamp / WEBRTC_RATE - self._clock()
                if wait > 0:
                    await self._sleep(wait)
                elif wait < -_FRAME_SECS:
                    await self._sleep(_FRAME_SECS / MIC_CATCH_UP)
            while self._pending.size < _WEBRTC_FRAME:
                if not self._queue:
                    if self._starved or not await self._late_frame():
                        break
                    continue
                self._pending = np.concatenate((self._pending, self._up(self._queue.popleft())))
            if self._catching_up:
                self._catch_up_left -= 1
                if self._behind() <= 1 or self._catch_up_left <= 0:
                    # On time again, or out of budget (a consumer slower than the catch-up):
                    # the usual cap from here.
                    self._catching_up = False
                    self._catch_up_left = 0
                    self._drop_to(MIC_BUFFER_FRAMES + min(self._behind(), MIC_BUFFER_FRAMES))
            if self._pending.size >= _WEBRTC_FRAME:
                self._starved = False
                data = self._pending[:_WEBRTC_FRAME]
                self._pending = self._pending[_WEBRTC_FRAME:]
            else:
                if not self._starved:
                    self.underruns += 1
                    logger.debug("Microphone stopped; sending silence")
                self._starved = True
                data = np.zeros(_WEBRTC_FRAME, dtype=np.int16)
            frame = av.AudioFrame.from_ndarray(data.reshape(1, -1), format="s16", layout="mono")
            frame.sample_rate = WEBRTC_RATE
            frame.pts = self._timestamp
            frame.time_base = fractions.Fraction(1, WEBRTC_RATE)
            return frame

    return MicTrack


_WORDS = re.compile(r"[^\w' ]+")


def _normalise(text: str) -> str:
    return " ".join(_WORDS.sub(" ", text.lower()).split())


def matches_stop_phrase(text: str, phrases: Sequence[str]) -> bool:
    """Whether a final user transcript asks to hang up: it is, or ends with, a stop phrase."""
    said = _normalise(text)
    if not said:
        return False
    for phrase in phrases:
        wanted = _normalise(phrase)
        if wanted and (said == wanted or said.endswith(" " + wanted)):
            return True
    return False


class MicGate:
    """What half-duplex sends of the microphone: silence while the speaker plays.

    The wake tone is the exception. People talk on through it ("hey Jarvis, turn on the
    light"), so for the first ``tone_secs`` of microphone audio the tone is taken out
    (``WakeToneFilter``) and the rest is kept. That ends early if the agent speaks: its
    voice is never let through. One gate serves a wake from its tone to the end of its call.
    """

    def __init__(self, audio: AudioIO, half_duplex: bool, *, tone_secs: float = 0.0) -> None:
        self.audio = audio
        self.half_duplex = half_duplex
        # Counted in frames, not on a clock: audio read late still has the tone in it.
        self.tone_frames = round(tone_secs / _FRAME_SECS)
        self.tone_dbfs = -96.0  # the loudest the microphone heard the tone
        self._tone_left = self.tone_frames
        self._tone_filter = WakeToneFilter()

    def agent_audio(self, pcm: Pcm) -> None:
        """The agent's audio, before it is played."""
        if self._tone_left and is_audible(pcm):
            self._tone_left = 0

    def __call__(self, frame: Pcm) -> Pcm:
        if not self.half_duplex:
            return frame
        if self._tone_left > 0:
            self._tone_left -= 1
            kept = self._tone_filter(frame)
            removed = np.clip(frame.astype(np.int32) - kept, -32768, 32767)
            self.tone_dbfs = max(self.tone_dbfs, dbfs(removed.astype(np.int16)))
            return kept
        return silence(FRAME_SAMPLES) if self.audio.is_playing else frame


def trim_preroll(
    frames: Sequence[Pcm],
    speech_dbfs: float = SPEECH_DBFS,
    lead_secs: float = PREROLL_LEAD_SECS,
    *,
    pre_wake: int = 0,
    tone_end: int = 0,
    tone_dbfs: float = -96.0,
) -> list[Pcm]:
    """The pre-roll from just before its first speech; nothing if no one spoke.

    The first ``pre_wake`` frames are from before the wake word was detected. They hold its
    end, so they do not count as speech, but the lead reaches back into them: the detector
    is often late enough for the next word to have started there. Before frame ``tone_end``,
    what may be left of a wake tone heard at ``tone_dbfs`` does not count either.
    """
    residue = tone_dbfs - WAKE_TONE_CUT_DB

    def is_speech(i: int) -> bool:
        level = dbfs(frames[i])
        return level > speech_dbfs and (level > residue or i >= tone_end)

    first = next((i for i in range(pre_wake, len(frames)) if is_speech(i)), None)
    if first is None:
        return []
    return list(frames[max(0, first - round(lead_secs / _FRAME_SECS)) :])


class SpeechBuffer:
    """Keeps what the microphone hears while a call connects, for the call to send first.

    ``start()`` when the call starts connecting; the call takes the frames once its
    audio is up (``take()``). ``gate`` is the call's ``MicGate``, so half-duplex keeps the
    same of it as the call does.
    """

    def __init__(
        self,
        audio: AudioIO,
        max_secs: float = PREROLL_MAX_SECS,
        *,
        half_duplex: bool = False,
        gate: MicGate | None = None,
    ) -> None:
        self.audio = audio
        self.gate = gate or MicGate(audio, half_duplex)
        self.pre_wake = 0  # how many of the frames heard first are from before the wake
        self.dropped = 0  # how many of the frames heard first no longer fit
        self.frames: collections.deque[Pcm] = collections.deque(
            maxlen=max(1, round(max_secs / _FRAME_SECS))
        )
        self._task: asyncio.Task[None] | None = None

    def start(self, heard: Sequence[Pcm] = (), *, pre_wake: int = 0) -> None:
        """Start listening; ``heard`` is audio already taken from the microphone for this call
        (from before the wake, and in persistent mode's fallback what went to the edge before
        it declined the wake). Its first ``pre_wake`` frames are from before the wake."""
        if not pre_wake:  # else what is queued follows on from ``heard``
            self.audio.drain_input()
        self.pre_wake = pre_wake
        for frame in heard:
            self._keep(frame)
        self._task = asyncio.create_task(self._read(), name="roark-preroll")

    def _keep(self, frame: Pcm) -> None:
        self.dropped += len(self.frames) == self.frames.maxlen
        self.frames.append(frame)

    async def _read(self) -> None:
        while True:
            self._keep(self.gate(await self.audio.read()))

    async def take(self) -> list[Pcm]:
        """Stop listening and hand over what was heard."""
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            except Exception:
                # The microphone failed while the call connected: the call goes on with what
                # was heard, and the error is not raised over the call's own outcome.
                logger.exception("Reading the microphone while the call connected failed")
            self._task = None
        frames = list(self.frames)
        self.frames.clear()
        return frames


class Call:
    def __init__(
        self,
        session: DeviceSession,
        audio: AudioIO,
        *,
        tools: ToolRegistry | None = None,
        on_event: EventCallback | None = None,
        half_duplex: bool = True,
        silence_timeout_secs: float = 30.0,
        max_call_secs: float = 600.0,
        stop_phrases: Sequence[str] = (),
        connect_timeout_secs: float = CONNECT_TIMEOUT_SECS,
        status_poll_secs: float = STATUS_POLL_SECS,
        speech_dbfs: float = SPEECH_DBFS,
        mic_track_factory: Callable[[], Any] | None = None,
        preroll: SpeechBuffer | None = None,
        gate: MicGate | None = None,
    ) -> None:
        self.session = session
        self.preroll = preroll
        self.audio = audio
        self.tools = tools if tools is not None else ToolRegistry()
        self.on_event = on_event
        self.gate = gate or MicGate(audio, half_duplex)
        self.silence_timeout_secs = silence_timeout_secs
        self.max_call_secs = max_call_secs
        self.stop_phrases = list(stop_phrases)
        self.connect_timeout_secs = connect_timeout_secs
        self.status_poll_secs = status_poll_secs
        self.speech_dbfs = speech_dbfs
        self._mic_track_factory = mic_track_factory or _mic_track_class()

        self._done = asyncio.Event()
        self._connected = asyncio.Event()
        self._reason: str | None = None
        self._detail: str | None = None
        self._last_activity = 0.0
        self._tasks: list[asyncio.Task[Any]] = []
        self._listener: ToolCallListener | None = None

    @property
    def connected(self) -> bool:
        return self._connected.is_set()

    def stop(self, reason: str = EndReason.STOPPED) -> None:
        self._finish(reason)

    def _finish(self, reason: str, detail: str | None = None) -> None:
        if self._reason is None:
            self._reason = reason
            self._detail = detail
            logger.info(
                "Call %s ending: %s%s",
                self.session.session_id,
                reason,
                f" ({detail})" if detail else "",
            )
        self._done.set()

    def _watch_peer_left(self, conn: Any) -> None:
        """Treat the agent leaving (``peerLeft``) as the agent ending the call.

        The agent's side sends ``{"type": "signalling", "message": {"type": "peerLeft"}}``
        when it hangs up. pipecat 1.x's connection only parses ``trackStatus`` there and
        logs an ERROR for anything else, and the track ending right after would read as
        a dropped call. So the device takes ``peerLeft`` first.
        """
        original = getattr(conn, "_handle_signalling_message", None)
        if original is None:
            return

        async def handle(message: Any) -> None:
            if isinstance(message, dict) and message.get("type") == "peerLeft":
                self._finish(EndReason.AGENT_ENDED, "the agent left the call")
                return
            await original(message)

        conn._handle_signalling_message = handle

    def _touch(self) -> None:
        self._last_activity = time.monotonic()

    async def run(self) -> CallResult:
        conn = self.session.connection
        started = time.monotonic()
        self._touch()
        self._listener = ToolCallListener(self.tools, conn.send_app_message)
        mic = self._mic_track_factory()

        async def on_message(_: Any, message: Any) -> None:
            await self._on_message(message)

        async def on_connected(_: Any) -> None:
            if not self._connected.is_set():
                logger.info("Call %s connected", self.session.session_id)
            self._connected.set()
            self._touch()

        async def on_lost(_: Any) -> None:
            self._finish(EndReason.CONNECTION_LOST, "the WebRTC connection dropped")

        self._watch_peer_left(conn)
        conn.add_event_handler("app-message", on_message)
        conn.add_event_handler("connected", on_connected)
        for state in ("disconnected", "closed", "failed"):
            conn.add_event_handler(state, on_lost)

        try:
            await conn.connect()
            conn.replace_audio_track(mic)
            self._tasks = [
                asyncio.create_task(self._send_microphone(mic), name="roark-mic"),
                asyncio.create_task(self._play_agent(conn), name="roark-speaker"),
                asyncio.create_task(self._ping(conn), name="roark-ping"),
                asyncio.create_task(self._watch(started), name="roark-watch"),
                asyncio.create_task(self._poll_status(), name="roark-status"),
            ]
            await self._done.wait()
            if self._reason == EndReason.AGENT_ENDED:
                await self._drain_playback()
        except Exception as e:
            logger.exception("Call %s failed", self.session.session_id)
            self._finish(EndReason.ERROR, f"{type(e).__name__}: {e}")
        finally:
            await self._close(conn, mic)
        return CallResult(
            reason=self._reason or EndReason.ERROR,
            session_id=self.session.session_id,
            duration_secs=time.monotonic() - started,
            connected=self._connected.is_set(),
            detail=self._detail,
            conversation_id=self.session.conversation_id,
        )

    async def _close(self, conn: Any, mic: Any) -> None:
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            with contextlib.suppress(BaseException):
                await task
        if self._listener is not None:
            await self._listener.close()
        with contextlib.suppress(Exception):
            mic.stop()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(conn.disconnect(), 5.0)

    async def _drain_playback(self) -> None:
        deadline = time.monotonic() + DRAIN_SECS
        while self.audio.is_playing and time.monotonic() < deadline:
            await asyncio.sleep(0.05)

    # --- data channel ---------------------------------------------------------------------------

    async def _on_message(self, message: Any) -> None:
        if self._listener is not None and self._listener.on_message(message):
            return
        event = parse_agent_event(message)
        if event is None:
            return
        if isinstance(event, TranscriptEvent):
            if event.is_user:
                self._touch()
                if event.final and matches_stop_phrase(event.text, self.stop_phrases):
                    self._finish(EndReason.STOP_PHRASE, event.text)
        elif isinstance(event, EndedEvent):
            self._finish(EndReason.AGENT_ENDED, event.reason)
        elif isinstance(event, ErrorEvent):
            logger.warning(
                "Agent error on call %s: %s %s", self.session.session_id, event.code, event.message
            )
        if self.on_event is not None:
            try:
                result = self.on_event(event)
                if inspect.isawaitable(result):
                    await result
            except Exception:
                logger.exception("on_event callback failed")

    async def _ping(self, conn: Any) -> None:
        # The offerer watches for this exact text, so it goes out raw, not as JSON.
        while True:
            channel = getattr(conn, "_data_channel", None)
            if channel is not None and getattr(channel, "readyState", None) == "open":
                with contextlib.suppress(Exception):
                    channel.send("ping")
            await asyncio.sleep(PING_INTERVAL_SECS)

    # --- audio ----------------------------------------------------------------------------------

    async def _send_microphone(self, mic: Any) -> None:
        if self.preroll is None:
            self.audio.drain_input()
        else:
            heard = await self.preroll.take()
            pre_wake = self.preroll.pre_wake - self.preroll.dropped
            frames = trim_preroll(
                heard,
                self.speech_dbfs,
                pre_wake=max(0, pre_wake),
                tone_end=pre_wake + self.gate.tone_frames,
                tone_dbfs=self.gate.tone_dbfs,
            )
            if frames:
                logger.info(
                    "Sending %.1f s heard while the call connected", len(frames) * _FRAME_SECS
                )
                self._touch()
                mic.preload(frames)
        while True:
            frame = self.gate(await self.audio.read())
            if dbfs(frame) > self.speech_dbfs:
                self._touch()
            mic.push(frame)

    async def _play_agent(self, conn: Any) -> None:
        track = None
        while track is None:
            track = conn.audio_input_track()
            if track is None:
                await asyncio.sleep(0.1)
        while True:
            try:
                frame = await track.recv()
            except Exception as e:
                if not self._done.is_set():
                    logger.debug("Agent audio stopped: %s", e)
                    self._finish(EndReason.CONNECTION_LOST, "the agent's audio track ended")
                return
            if frame is None:
                continue
            pcm, rate = frame_to_mono(frame)
            if pcm.size and is_audible(pcm):
                self._touch()
            self.gate.agent_audio(pcm)
            self.audio.play(pcm, rate)

    # --- watchdogs ------------------------------------------------------------------------------

    async def _watch(self, started: float) -> None:
        while not self._done.is_set():
            await asyncio.sleep(0.25)
            now = time.monotonic()
            if not self._connected.is_set():
                if now - started > self.connect_timeout_secs:
                    self._finish(EndReason.CONNECT_TIMEOUT, "the WebRTC connection did not come up")
                continue
            if now - started > self.max_call_secs:
                self._finish(EndReason.MAX_DURATION)
            elif self.audio.is_playing:
                self._touch()
            elif now - self._last_activity > self.silence_timeout_secs:
                self._finish(EndReason.SILENCE_TIMEOUT)

    async def _poll_status(self) -> None:
        while not self._done.is_set():
            await asyncio.sleep(self.status_poll_secs)
            try:
                status = await self.session.status()
            except Exception as e:
                logger.debug("Polling session %s failed: %s", self.session.session_id, e)
                continue
            if status in ("ENDED", "FAILED"):
                self._finish(EndReason.SESSION_ENDED, status)
