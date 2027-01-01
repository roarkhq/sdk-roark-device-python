"""A headless device simulator: the real device loop on virtual audio, driven by a scenario.

``python -m roark_device.simulate --scenario <file>``, or in code::

    scenario = SimScenario.of("persona", expect=Expect(wake=True, session=True))
    await run_simulation(scenario, config, out_dir, steps=[...], speaker_sink=...)

See ``roark_device.simulate.scenario`` for the format and ``roark_device.audio.virtual`` for
the audio seam and its steps (``Clip``, ``Silence``, ``Gate``, ``Stream``).
"""

from roark_device.simulate.profiles import PROFILES, DeviceProfile, get_profile
from roark_device.simulate.runner import RunOutcome, run_simulation
from roark_device.simulate.scenario import Expect, SimScenario, load_scenario

__all__ = [
    "PROFILES",
    "DeviceProfile",
    "Expect",
    "RunOutcome",
    "SimScenario",
    "get_profile",
    "load_scenario",
    "run_simulation",
]
