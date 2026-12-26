from __future__ import annotations

import sys
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from handshake import FakeRoarkApi, start_fake_api

FIXTURES = Path(__file__).parent / "fixtures"


def load_wav(name: str) -> np.ndarray:
    with wave.open(str(FIXTURES / name)) as w:
        assert w.getframerate() == 16_000 and w.getnchannels() == 1 and w.getsampwidth() == 2
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).copy()


@pytest.fixture
async def api():
    """A fake Roark API on 127.0.0.1. Nothing in the suite talks to a real Roark host."""
    fake = FakeRoarkApi()
    runner = await start_fake_api(fake)
    try:
        yield fake
    finally:
        await runner.cleanup()


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch, tmp_path):
    for name in (
        "ROARK_API_KEY",
        "ROARK_AGENT_ID",
        "ROARK_BASE_URL",
        "ROARK_WAKE_WORD",
        "ROARK_TIMEZONE",
        "ROARK_DEVICE_CONFIG",
        "PICOVOICE_ACCESS_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.chdir(tmp_path)
