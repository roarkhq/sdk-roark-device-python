# Device UI event stream, protocol 1

`DeviceUI` serves it at `ws://<host>:<port>/events` (default `ws://127.0.0.1:8787/events`).
Every message is one JSON object with a `type`. A client ignores types and fields it does not
know, so new ones can be added within a protocol version; a change that breaks a client bumps
`protocol`.

## Device to screen

| type | fields | notes |
|---|---|---|
| `hello` | `protocol`, `hint`? | First message on every connection. |
| `state` | `state`, `seq` | `idle`, `wake` (the wake word or a tap; the call is starting), `listening`, `thinking`, `speaking`. `speaking` follows the device's own speaker. |
| `level` | `m`, `o` (0..1) | Microphone and speaker level, about 30 a second while a call is up. |
| `transcript` | `role` (`user`, `assistant`), `turn`, `text`, `final` | One caption per turn. `turn` goes up with each new turn in a call; a message for the turn on screen replaces its text, a lower `turn` is stale. `text` is the turn's words only. |
| `action` | `id`, `title`, `detail`, `icon`, `status` (`pending`, `done`, `error`), `quiet` | A chip for something the agent is doing. The same `id` updates it. `quiet`: show only if still pending after a moment. |
| `confirm` | `id`, `title`, `rows` (`[[label, value], ...]`), `label`, `hint`, `icon`, `tone` (`""`, `danger`) | A card asking for confirmation; stays until `confirm_clear` or the call ends. |
| `confirm_clear` | | |
| `toast` | `title`, `detail`, `icon`, `alert` | A short note, also between calls. |
| `timers` | `timers` (`[{id, label, ends_at}]`, epoch ms) | The whole list each time; `[]` clears it. |

On connecting, a client also gets the latest `state`, `timers` and any open `confirm`.

Icons: `power`, `light`, `light_off`, `thermo`, `eye`, `clock`, `timer`, `list`, `media`,
`volume`, `speaker`, `auto`, `check`, `x`, `trash`, `mic`. An unknown name shows `auto`.

## Screen to device

| type | effect |
|---|---|
| `tap` | Start a call, as the wake word would (`RoarkDevice.trigger()`). Only while idle. |
| `stop` | End the call (`RoarkDevice.end_call()`). |
