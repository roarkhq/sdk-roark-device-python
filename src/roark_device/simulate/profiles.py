"""Device profiles: the hardware a simulator run pretends to be.

A profile sets what the SDK runs differently on that hardware (the sound card's rates, half
duplex) and what the virtual room gives its microphone back (the echo path)::

    await run_simulation(scenario, config, out, profile="mele-n150-respeaker-xvf3800-aec")
    python -m roark_device.simulate --scenario ... --profile mele-n150-respeaker-xvf3800-aec
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from roark_device.audio.virtual import EchoPath
from roark_device.config import DeviceConfig
from roark_device.errors import ConfigError

# What is left of the agent's voice in the XVF3800's processed beam, against the level the
# device played it at. A round figure for the chip's canceller, not a measurement.
XVF3800_RESIDUAL_ECHO_DB = -25.0
# Speaker to microphone: the USB output and input buffers, and the air between them.
USB_ECHO_DELAY_MS = 60.0

# Estimates, to be replaced by measurements of the real devices. A MEMS capsule gives about -26
# dBFS for 94 dB SPL. The XVF3800's gain control brings speech up to a working level, taken as
# 26 dB; a plain USB microphone is taken to have 16 dB of fixed gain.
XVF3800_SENSITIVITY_DBFS = 0.0
DEFAULT_MIC_SENSITIVITY_DBFS = -10.0


@dataclass(frozen=True)
class DeviceProfile:
    id: str
    # The rates the virtual sound card runs at; the SDK resamples the microphone to 16 kHz.
    input_rate: int
    output_rate: int
    half_duplex: bool = True
    # Where the echo is cancelled. "on-chip": in the microphone array, before the SDK hears it,
    # so ``echo`` is only what the chip leaves and the SDK's own SpeexDSP canceller
    # (``config.echo_cancellation``) stays off, as on the real device.
    echo_cancellation: Literal["none", "on-chip"] = "none"
    # The speaker heard by the microphone. None: not modelled, so the microphone never hears it.
    echo: EchoPath | None = None
    # What the SDK gets from the microphone for 94 dB SPL, in dBFS: the capsule's sensitivity
    # plus the gain behind it. Used only for sounds with a level in dB SPL (a run in a room).
    mic_sensitivity_dbfs: float = DEFAULT_MIC_SENSITIVITY_DBFS

    @property
    def barge_in(self) -> bool:
        """Whether the caller can be heard over the agent: only with an open microphone."""
        return not self.half_duplex

    def apply(self, config: DeviceConfig) -> DeviceConfig:
        """Set this hardware's rates and duplex on ``config`` (changed in place, and returned)."""
        config.input_rate = self.input_rate
        config.output_rate = self.output_rate
        config.half_duplex = self.half_duplex
        return config


PROFILES: dict[str, DeviceProfile] = {
    p.id: p
    for p in (
        # The XVF3800 hands the host its processed 16 kHz beam over USB.
        DeviceProfile(
            "mele-n150-respeaker-xvf3800",
            input_rate=16_000,
            output_rate=48_000,
            mic_sensitivity_dbfs=XVF3800_SENSITIVITY_DBFS,
        ),
        # The same device at full duplex, leaning on the array's own echo canceller.
        DeviceProfile(
            "mele-n150-respeaker-xvf3800-aec",
            input_rate=16_000,
            output_rate=48_000,
            half_duplex=False,
            echo_cancellation="on-chip",
            echo=EchoPath(level_db=XVF3800_RESIDUAL_ECHO_DB, delay_ms=USB_ECHO_DELAY_MS),
            mic_sensitivity_dbfs=XVF3800_SENSITIVITY_DBFS,
        ),
        # A generic USB microphone at 48 kHz, so the SDK's input resampler is in the path.
        DeviceProfile("raspberry-pi-usb-mic", input_rate=48_000, output_rate=48_000),
    )
}


def get_profile(profile_id: str) -> DeviceProfile:
    try:
        return PROFILES[profile_id]
    except KeyError:
        known = ", ".join(sorted(PROFILES))
        raise ConfigError(f"Unknown device profile {profile_id!r}: one of {known}") from None
