# Device UI event stream, protocol 1

`DeviceUI` serves it at `ws://<host>:<port>/events` (default `ws://127.0.0.1:8787/events`).
Every message is one JSON object with a `type`.

Within a protocol version, new message types, new fields and new values of the closed fields
below may be added. A client ignores types and fields it does not know, and treats an
unknown `state` as an active (non-idle) state and an unknown `status` as `pending`. A change
that would break a client following these rules bumps `protocol`.

## Who may connect

- A browser page may join only from an allowed origin: the device's own page
  (`http://localhost:<port>`, `http://127.0.0.1:<port>`, `http://[::1]:<port>`, and
  `http://<host>:<port>` when `host` is set) and any in `origins` (`ui_origins`). Others get
  403. Browsers apply no CORS to websockets, so this is what keeps other pages from starting
  calls. Clients that send no `Origin` header (not a browser) are let in: a
  browser always sends one, and a program could send any it likes, so against programs
  only a `token` helps.
- With a `token` (`ui_token`), the page (`/`) and the stream need `?token=<token>`. Set one
  whenever `host` is not a loopback address. With a valid token, a page whose origin is the
  `Host` it asked for (the device's own page opened as `http://<device>:8787/?token=...`) is
  also let in.
- Origins are compared in lower case.
- A page that falls behind stops getting `level` messages; one still behind on other
  messages is closed (it reconnects and gets the sticky state again).

## Device to screen

| type | fields | notes |
|---|---|---|
| `hello` | `protocol`, `sdk`, `device_id`?, `hint`? | First message on every connection, before anything else. `sdk` is the roark-device version. |
| `state` | `state`, `call` | `idle`, `wake` (the wake word or a tap; the call is starting), `listening`, `thinking`, `speaking`. `speaking` follows the device's own speaker. `call` goes up with each call. |
| `level` | `mic`, `speaker` (0..1) | About 30 a second while a call is up. May be dropped for a page that falls behind. |
| `transcript` | `role` (`user`, `assistant`), `call`, `turn`, `text`, `final` | One caption per turn. `turn` starts at 1 in each call and goes up with each new turn; a message for the turn on screen replaces its text, and within a `call` a lower `turn` is stale. `text` is that turn's words only. |
| `action` | `id`, `title`, `detail`, `icon`, `status` (`pending`, `done`, `error`), `quiet` | A chip for something the agent is doing. The same `id` updates it. `quiet`: show only if still pending after a moment. |
| `confirm` | `id`, `title`, `rows` (`[[label, value], ...]`), `label`, `hint`, `icon`, `tone`? (`danger`) | A card asking for confirmation; stays until `confirm_clear` or the call ends. No `tone` is the default look. |
| `confirm_clear` | | |
| `toast` | `title`, `detail`, `icon`, `alert` | A short note, also between calls. |
| `timers` | `timers` (`[{id, label, ends_at}]`, epoch ms) | The whole list each time; `[]` clears it. |

After `hello`, a new client gets the latest `state`, `timers` and any open `confirm`.

Icons: `power`, `light`, `light_off`, `thermo`, `eye`, `clock`, `timer`, `list`, `media`,
`volume`, `speaker`, `auto`, `check`, `x`, `trash`, `mic`. An unknown name shows `auto`.

## Screen to device

| type | effect |
|---|---|
| `tap` | Start a call, as the wake word would (`RoarkDevice.trigger()`). Only while idle. |
| `stop` | End the call (`RoarkDevice.end_call()`). The agent falls silent at once. |
