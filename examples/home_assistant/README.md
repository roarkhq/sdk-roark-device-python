# Home Assistant

Your agent runs on Roark. A Raspberry Pi on the same network as Home Assistant
runs its tool calls, so a LAN-only `http://homeassistant.local:8123` is reachable
without exposing Home Assistant to the internet.

| Tool | What it does | Home Assistant call |
| --- | --- | --- |
| `turn_on(entity_id)` | Turns on a light, switch, fan, input_boolean, media_player or climate entity | `POST /api/services/homeassistant/turn_on` |
| `turn_off(entity_id)` | Turns it off | `POST /api/services/homeassistant/turn_off` |
| `set_temperature(entity_id, temperature)` | Sets a thermostat, within its own min and max | `POST /api/services/climate/set_temperature` |
| `get_state(entity_id)` | Reads a device or sensor, as one short sentence ("Outside is 12.5°C.") | `GET /api/states/<entity_id>` |

Each schema accepts only well-formed entity ids of the domains its tool handles.
Scripts, automations, locks and alarms are left out on purpose: a voice agent
should not unlock a door because it misheard. Every result is one short sentence
for the agent to say, and every failure is a short reason ("Home Assistant has no
entity light.attic.", "Cannot reach Home Assistant at …").

## 1. Create a Home Assistant access token

1. In Home Assistant, open your **profile** (your name, bottom left), then the **Security** tab.
2. Under **Long-lived access tokens**, choose **Create token**, name it (for example `roark-device`), and copy it. Home Assistant shows it only once.
3. On the Pi, put it in the environment, not in a file others can read:

   ```bash
   export HA_TOKEN=...                                   # the long-lived token
   export HA_URL=http://homeassistant.local:8123         # optional, this is the default
   ```

   Under systemd, add `HA_TOKEN=...` to the service's `EnvironmentFile`
   (`deploy/roark-device.env.example`), readable only by the service's user.

The token acts as you in Home Assistant. Narrow what the agent may touch with
`allowed_domains` and `allowed_entities` in `roark-device.toml`, or create a
Home Assistant user just for the device and make the token as that user.

## 2. Check the tools against your Home Assistant

```bash
pip install roark-device          # or pipx install 'roark-device[wakeword]'
cd examples/home_assistant
python home_assistant.py get_state '{"entity_id": "light.kitchen"}'
python home_assistant.py turn_on '{"entity_id": "light.kitchen"}'
```

This runs one tool on the Pi through the same dispatcher a call uses, so a bad
token or an unreachable host shows up here first.

## 3. Add the tools to your agent

```bash
roark-device tools home_assistant.py
```

prints one `{"type": "device", ...}` entry per tool. Add these four to your
agent's tools in Roark. The agent can only call tools it has an entry for.

## 4. Run

```bash
export ROARK_API_KEY=...  ROARK_AGENT_ID=...  HA_TOKEN=...
cd examples/home_assistant
roark-device run                  # roark-device.toml here loads home_assistant.py
# or, from anywhere:
roark-device run --tools path/to/home_assistant.py
```

The device prints `Device tools: turn_on, turn_off, set_temperature, get_state`
at start. Say "hey jarvis, turn on the kitchen light".

## Settings

`roark-device.toml`:

```toml
tools = ["home_assistant.py"]   # relative to this file

[home_assistant]
url = "http://homeassistant.local:8123"       # HA_URL overrides it
# allowed_domains = ["light", "climate"]
# allowed_entities = ["light.kitchen", "climate.living_room"]
# timeout_secs = 8                            # per Home Assistant request
```

`HA_TOKEN` is read from the environment (a `token` key in the table works too,
but keep keys out of files).
