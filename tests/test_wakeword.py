from __future__ import annotations

import os
import wave
from pathlib import Path

import numpy as np
import pytest
from conftest import load_wav

from roark_device.audio.base import FRAME_SAMPLES
from roark_device.wakeword import models
from roark_device.wakeword.base import WakeWordEngine
from roark_device.wakeword.openwakeword import BLOCK_SAMPLES, OpenWakeWordEngine
from roark_device.wakeword.porcupine import PorcupineEngine
from roark_device.wakeword.push_to_talk import PushToTalk


class LoudnessRuntime:
    """Stands in for openWakeWord's models: "detects" any loud sound.

    Same shapes and hop sizes as the real models (a mel frame per 10 ms, 76-frame
    windows, 96-d embeddings, 16-embedding scoring windows), so the engine's
    streaming, buffering and thresholding run exactly as with the real ones.
    """

    feature_frames = 16

    def melspectrogram(self, audio):
        audio = audio.astype(np.float64)
        frames = 1 + (audio.size - 400) // 160
        energy = [np.mean(audio[i * 160 : i * 160 + 400] ** 2) for i in range(frames)]
        return np.repeat(np.log10(np.asarray(energy) + 1)[:, None], 32, axis=1).astype(np.float32)

    def embed(self, window):
        return np.full(96, window[-8:, 0].mean(), dtype=np.float32)

    def score(self, features):
        return 1.0 if features[-1, 0] > 6 else 0.0


def frames_of(audio, size=FRAME_SAMPLES):
    for i in range(0, audio.size - size + 1, size):
        yield audio[i : i + size]


def detections(engine, audio, size=FRAME_SAMPLES):
    """The times (seconds into ``audio``) at which the engine fired."""
    out = []
    for n, frame in enumerate(frames_of(audio, size)):
        if engine.feed(frame):
            out.append(round((n + 1) * size / 16_000, 2))
    return out


@pytest.fixture
def fixture_audio():
    return load_wav("wake_fixture.wav")


def test_the_prerecorded_fixture_fires_once_during_the_sound(fixture_audio):
    engine = OpenWakeWordEngine("custom.onnx", runtime=LoudnessRuntime(), threshold=0.5)
    assert isinstance(engine, WakeWordEngine)
    fired = detections(engine, fixture_audio)
    assert len(fired) == 1
    assert 1.0 <= fired[0] <= 1.8  # the chirp is at 1.0 to 1.6 s


def test_one_score_per_80ms_block(fixture_audio):
    engine = OpenWakeWordEngine("custom.onnx", runtime=LoudnessRuntime())
    scores = [s for frame in frames_of(fixture_audio) for s in engine.scores(frame)]
    assert len(scores) == fixture_audio.size // BLOCK_SAMPLES
    assert scores[:5] == [0.0] * 5  # warm-up, as openWakeWord does


def test_frame_size_does_not_change_the_scores(fixture_audio):
    small = OpenWakeWordEngine("custom.onnx", runtime=LoudnessRuntime())
    large = OpenWakeWordEngine("custom.onnx", runtime=LoudnessRuntime())
    a = [s for f in frames_of(fixture_audio, 320) for s in small.scores(f)]
    b = [s for f in frames_of(fixture_audio, 1280) for s in large.scores(f)]
    c = OpenWakeWordEngine("custom.onnx", runtime=LoudnessRuntime()).scores(fixture_audio)
    assert a == b == c


def test_cooldown_and_repeat(fixture_audio):
    engine = OpenWakeWordEngine("custom.onnx", runtime=LoudnessRuntime(), cooldown_secs=2.0)
    twice = np.concatenate((fixture_audio, fixture_audio))
    fired = detections(engine, twice)
    assert len(fired) == 2
    assert fired[1] - fired[0] >= 3.5


def test_patience_longer_than_the_sound_never_fires(fixture_audio):
    engine = OpenWakeWordEngine("custom.onnx", runtime=LoudnessRuntime(), patience=20)
    assert detections(engine, fixture_audio) == []


def test_reset_forgets_half_heard_audio(fixture_audio):
    engine = OpenWakeWordEngine("custom.onnx", runtime=LoudnessRuntime(), patience=3)
    head = fixture_audio[: int(1.15 * 16_000)]  # just into the chirp
    assert detections(engine, head) == []
    engine.reset()
    quiet = np.zeros(16_000, dtype=np.int16)
    assert detections(engine, quiet) == []


def test_threshold_is_validated():
    with pytest.raises(ValueError):
        OpenWakeWordEngine("custom.onnx", runtime=LoudnessRuntime(), threshold=1.5)


def test_unknown_wake_word_names_the_choices(tmp_path):
    with pytest.raises(FileNotFoundError, match="hey_jarvis"):
        models.resolve_wake_word("hey_toaster", tmp_path, download=False)


def test_missing_models_are_not_downloaded_when_told_not_to(tmp_path):
    with pytest.raises(FileNotFoundError, match="download-models"):
        models.ensure_model("melspectrogram.onnx", tmp_path, download=False)


def test_a_model_with_the_wrong_checksum_is_refused(tmp_path):
    (tmp_path / "melspectrogram.onnx").write_bytes(b"not the model")
    with pytest.raises(RuntimeError, match="checksum"):
        models.ensure_model("melspectrogram.onnx", tmp_path)


def test_openwakewords_non_commercial_models_are_neither_named_nor_downloaded():
    assert not any(name.endswith("_v0.1.onnx") for name in models.CHECKSUMS)
    assert set(models.FEATURE_MODELS) == set(models.CHECKSUMS)
    with pytest.raises(FileNotFoundError, match="CC BY-NC-SA"):
        models.check_wake_word("hey_rhasspy")


def test_the_default_wake_word_is_microwakewords():
    assert models.DEFAULT_WAKE_WORD == "hey_jarvis"
    assert models.DEFAULT_WAKE_WORD in models.WAKE_WORDS
    models.check_wake_word("hey_jarvis")  # bundled: nothing to download or find


def test_a_missing_microwakeword_manifest_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="manifest"):
        models.check_wake_word(str(tmp_path / "mine.json"))


# --- microWakeWord ------------------------------------------------------------------------------


class LoudModel:
    """Stands in for a microWakeWord model: probability 1 for loud features, else 0.

    Like the real one, it is fed 10 ms features (30 ms strides) and its score is the
    mean of its last ``window`` probabilities.
    """

    probability_cutoff = 0.9

    def __init__(self, window: int = 3) -> None:
        self.window = window
        self.resets = 0
        self.reset()

    def process_streaming_prob(self, features):
        self._pending.append(features)
        if len(self._pending) < 3:
            return 0.0
        loud = max(self._pending) > 1000
        self._pending = []
        self._probs = [*self._probs, 1.0 if loud else 0.0][-self.window :]
        return sum(self._probs) / self.window

    def reset(self) -> None:
        self._pending: list[float] = []
        self._probs: list[float] = []
        self.resets += 1


class LoudFeatures:
    """One "feature" (the 10 ms block's peak) per 160 samples, as the micro frontend's hop."""

    def __init__(self) -> None:
        self._buf = np.zeros(0, dtype=np.int16)

    def process_streaming(self, audio_bytes):
        self._buf = np.concatenate((self._buf, np.frombuffer(audio_bytes, dtype=np.int16)))
        while self._buf.size >= 160:
            yield float(np.abs(self._buf[:160]).max())
            self._buf = self._buf[160:]


def micro(**kw):
    from roark_device.wakeword.microwakeword import MicroWakeWordEngine

    model = kw.pop("model", None) or LoudModel()
    return MicroWakeWordEngine("hey_jarvis", model=model, features=LoudFeatures, **kw)


def test_microwakeword_fires_once_on_a_loud_sound_and_stays_quiet_in_the_cooldown():
    engine = micro(cooldown_secs=2.0)
    assert isinstance(engine, WakeWordEngine)
    assert engine.threshold == 0.9  # the model's cutoff by default
    loud = (np.ones(16_000) * 8000).astype(np.int16)
    quiet = np.zeros(16_000 * 2, dtype=np.int16)
    times = detections(engine, np.concatenate((quiet, loud, quiet, loud)))
    assert len(times) == 2
    assert 2.0 < times[0] < 2.2  # three 30 ms strides into the sound
    assert times[1] - times[0] > 2.0
    assert engine.last_score == 1.0


def test_microwakeword_threshold_overrides_the_cutoff_and_is_validated():
    assert micro(threshold=0.4).threshold == 0.4
    with pytest.raises(ValueError):
        micro(threshold=1.0)


def test_microwakeword_reset_clears_the_model_and_the_cooldown():
    model = LoudModel()
    engine = micro(model=model)
    loud = (np.ones(8_000) * 8000).astype(np.int16)
    assert detections(engine, loud)
    engine.reset()
    assert model.resets == 3  # the model's own, the engine's first, this one
    assert engine.last_score == 0.0
    assert detections(engine, loud)  # no cooldown carried over


_needs_micro = pytest.mark.skipif(
    __import__("importlib").util.find_spec("pymicro_wakeword") is None,
    reason="pymicro-wakeword not installed (the wakeword extra)",
)


@_needs_micro
def test_the_bundled_model_ignores_a_sound_that_is_not_the_wake_word(fixture_audio):
    from roark_device.wakeword.microwakeword import MicroWakeWordEngine

    engine = MicroWakeWordEngine()
    assert engine.name == "hey_jarvis" and engine.threshold == pytest.approx(0.97)
    assert detections(engine, fixture_audio) == []
    assert 0.0 <= engine.last_score < 0.5


_SAMPLE = os.environ.get("ROARK_DEVICE_WAKE_SAMPLE")


@_needs_micro
@pytest.mark.skipif(
    not _SAMPLE, reason="set ROARK_DEVICE_WAKE_SAMPLE to a 16 kHz wav of 'hey jarvis'"
)
def test_the_bundled_model_hears_the_wake_word():
    from roark_device.wakeword.microwakeword import MicroWakeWordEngine

    with wave.open(str(Path(_SAMPLE or ""))) as w:
        speech = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    pad = np.zeros(32_000, dtype=np.int16)
    engine = MicroWakeWordEngine()
    assert len(detections(engine, np.concatenate((pad, speech, pad)))) == 1


# --- push-to-talk and Porcupine -----------------------------------------------------------------


def test_push_to_talk_fires_once_per_press():
    ptt = PushToTalk()
    frame = np.zeros(FRAME_SAMPLES, dtype=np.int16)
    assert isinstance(ptt, WakeWordEngine)
    assert not ptt.feed(frame)
    ptt.press()
    assert ptt.feed(frame)
    assert not ptt.feed(frame)
    ptt.press()
    ptt.reset()  # a press during a call does not start another one
    assert not ptt.feed(frame)


class FakePorcupine:
    sample_rate = 16_000
    frame_length = 512

    def __init__(self, fire_at: int) -> None:
        self.calls = 0
        self.fire_at = fire_at
        self.deleted = False

    def process(self, pcm):
        assert len(pcm) == 512
        self.calls += 1
        return 0 if self.calls == self.fire_at else -1

    def delete(self):
        self.deleted = True


def test_porcupine_regroups_frames_to_512_samples():
    handle = FakePorcupine(fire_at=3)
    engine = PorcupineEngine("key", keywords=["jarvis"], handle=handle)
    frame = np.zeros(FRAME_SAMPLES, dtype=np.int16)
    fired = [engine.feed(frame) for _ in range(8)]  # 2560 samples = 5 Porcupine frames
    assert handle.calls == 5
    assert fired.count(True) == 1
    assert engine.name == "porcupine:jarvis"
    engine.close()
    assert handle.deleted
