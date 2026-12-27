"""Roark device SDK: run your Roark-hosted voice agent on local hardware."""

from roark_device._version import __version__
from roark_device.call import Call, CallResult, EndReason
from roark_device.client import Backoff, DeviceState, RoarkDevice
from roark_device.config import DeviceConfig, load_config
from roark_device.errors import ConfigError, RoarkApiError, RoarkDeviceError, SessionJoinError
from roark_device.events import (
    TURN_STATES,
    AgentEvent,
    OtherEvent,
    TurnStateEvent,
    parse_agent_event,
)
from roark_device.signaling import (
    DEFAULT_BASE_URL,
    DeviceConversation,
    DeviceSession,
    join_device_session,
    mint_device_conversation,
    set_ice_gather_timeout,
)
from roark_device.tools import Param, Tool, ToolRegistry

__all__ = [
    "DEFAULT_BASE_URL",
    "TURN_STATES",
    "AgentEvent",
    "Backoff",
    "Call",
    "CallResult",
    "ConfigError",
    "DeviceConfig",
    "DeviceConversation",
    "DeviceSession",
    "DeviceState",
    "EndReason",
    "OtherEvent",
    "Param",
    "RoarkApiError",
    "RoarkDevice",
    "RoarkDeviceError",
    "SessionJoinError",
    "Tool",
    "ToolRegistry",
    "TurnStateEvent",
    "__version__",
    "join_device_session",
    "load_config",
    "mint_device_conversation",
    "parse_agent_event",
    "set_ice_gather_timeout",
]
