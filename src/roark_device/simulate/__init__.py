"""A headless device simulator: the real device loop on virtual audio, driven by a scenario.

``python -m roark_device.simulate --scenario <file>``. See ``roark_device.simulate.scenario``
for the format and ``roark_device.audio.virtual`` for the audio seam.
"""

from roark_device.simulate.scenario import SimScenario, load_scenario

__all__ = ["SimScenario", "load_scenario"]
