"""Device tools for the eval examples: the time on the device, and the weather (Open-Meteo, no key).

Add their entries to the agent first: ``roark-device tools examples/evals/tools.py``.
The device also has both built in, so this file is only needed to change them.
"""

from __future__ import annotations

import datetime

import aiohttp

from roark_device import ToolRegistry

device = ToolRegistry()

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


@device.tool
def get_time() -> str:
    """The current local time on the device."""
    now = datetime.datetime.now().astimezone()
    return now.strftime("It's %A, %-I:%M %p") + f" ({now.tzname()})."


@device.tool(timeout=8)
async def get_weather(location: str) -> str:
    """Current weather for a place.

    Args:
        location: A city name, for example Valletta.
    """
    timeout = aiohttp.ClientTimeout(total=6)
    async with aiohttp.ClientSession(timeout=timeout) as http:
        async with http.get(
            "https://geocoding-api.open-meteo.com/v1/search", params={"name": location, "count": 1}
        ) as r:
            found = (await r.json()).get("results") or []
        if not found:
            return f"I couldn't find a place called {location}."
        spot = found[0]
        async with http.get(
            "https://api.open-meteo.com/v1/forecast",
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
