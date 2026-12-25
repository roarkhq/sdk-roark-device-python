# Home Assistant (stub)

> **Not working yet.** Roark-hosted agents cannot call device tools yet. The
> server-side "device tool" arrives in a later release. This folder shows the
> shape of the example so it is ready when it does: the tools register, their
> schemas print, and they can be called locally, but no agent will call them during a call.

The idea: your agent runs on Roark, your Raspberry Pi sits on the same network
as Home Assistant, and the agent's tool calls run **on the Pi**, so a LAN-only
`http://homeassistant.local:8123` is reachable without exposing it to the internet.

## What is here

- `tools.py` registers `turn_on`, `turn_off`, `set_temperature` and `get_state`
  with `@device.tool`. The bodies are placeholders that do not call Home Assistant yet.
- `roark-device.toml` is a config for a Pi with a USB speakerphone.

## Try what works today

```bash
pip install roark-device
cd examples/home_assistant
roark-device tools tools:device     # prints the JSON schemas the agent will see
python tools.py                     # calls one tool locally through the dispatcher
```

## What the full example will do

1. Read `HA_URL` and a long-lived access token (`HA_TOKEN`) from the environment.
2. Call Home Assistant's REST API (`/api/services/light/turn_on`, `/api/states/<entity_id>`).
3. Declare the same tools on your agent in Roark as device tools, and run
   `roark-device run` with `tools.py` loaded.
