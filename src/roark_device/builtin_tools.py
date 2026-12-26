"""Device tools the SDK answers on its own: the time on the device, and the weather.

A device serves a built-in when the agent calls a tool by that name and none of the
device's own tools has it, so an agent made from Roark's Home assistant template
works on a fresh device with no tools module. A tool of your own with the same name
always wins. The agent still needs each tool's entry: ``roark-device tools --builtin``.

``get_weather`` asks Open-Meteo (no API key) over the internet.
"""

from __future__ import annotations

import datetime

import aiohttp

from roark_device.tools import ToolRegistry

_SKY = {
    0: "clear",
    1: "mostly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "foggy",
    51: "drizzle",
    61: "light rain",
    63: "rain",
    65: "heavy rain",
    71: "snow",
    80: "rain showers",
    95: "thunderstorms",
}

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
# Open-Meteo gets this long for both requests; the tool's own timeout leaves a margin.
WEATHER_HTTP_TIMEOUT_SECS = 6


def get_time() -> str:
    """The current local time on the device."""
    now = datetime.datetime.now().astimezone()
    return now.strftime("It's %A, %-I:%M %p") + f" ({now.tzname()})."


async def get_weather(location: str) -> str:
    """Current weather for a place.

    Args:
        location: A city name, for example Valletta.
    """
    timeout = aiohttp.ClientTimeout(total=WEATHER_HTTP_TIMEOUT_SECS)
    async with aiohttp.ClientSession(timeout=timeout) as http:
        async with http.get(GEOCODING_URL, params={"name": location, "count": 1}) as r:
            found = (await r.json()).get("results") or []
        if not found:
            return f"I couldn't find a place called {location}."
        spot = found[0]
        async with http.get(
            FORECAST_URL,
            params={
                "latitude": spot["latitude"],
                "longitude": spot["longitude"],
                "current": "temperature_2m,weather_code",
            },
        ) as r:
            r.raise_for_status()
            current = (await r.json())["current"]
    sky = _SKY.get(current["weather_code"], "unsettled")
    return f"In {spot['name']} it's {sky} and {round(current['temperature_2m'])}°C."


def builtin_tools() -> ToolRegistry:
    """A fresh registry of the built-in tools."""
    registry = ToolRegistry()
    registry.add(get_time)
    registry.add(get_weather, timeout=8)
    return registry
