"""The run loop in code: what `roark-device run` does, with your own hooks.

export ROARK_API_KEY=...   # an API key with conversation:start
export ROARK_AGENT_ID=...
python examples/basic.py               # wake word "hey jarvis"
python examples/basic.py --ptt         # press Enter instead
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys

from roark_device import DeviceState, RoarkDevice
from roark_device.audio import SoundDeviceAudio
from roark_device.events import AgentEvent, TranscriptEvent, TurnLatencyEvent
from roark_device.wakeword import MicroWakeWordEngine, PushToTalk


def on_event(event: AgentEvent) -> None:
    if isinstance(event, TranscriptEvent) and event.final:
        print(f"{'you' if event.is_user else 'agent'}: {event.text}")
    elif isinstance(event, TurnLatencyEvent):
        print(f"(answered in {event.latency_ms:.0f} ms)")


def on_state(state: DeviceState) -> None:
    # A good place to drive an LED ring: idle, connecting, in_call.
    print(f"[{state.value}]")


async def main() -> None:
    logging.basicConfig(level=logging.INFO)
    if "--ptt" in sys.argv:
        wake: PushToTalk | MicroWakeWordEngine = PushToTalk().listen_keyboard()
    else:
        wake = MicroWakeWordEngine("hey_jarvis")
    device = RoarkDevice(
        api_key=os.environ["ROARK_API_KEY"],
        agent_id=os.environ["ROARK_AGENT_ID"],
        audio=SoundDeviceAudio(),
        wake_word=wake,
        on_event=on_event,
        on_state=on_state,
    )
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGINT, device.stop)
    await device.run()


if __name__ == "__main__":
    asyncio.run(main())
