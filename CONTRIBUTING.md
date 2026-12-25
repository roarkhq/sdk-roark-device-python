# Contributing

Bug reports, docs, tests and code are all welcome. For security issues, follow [SECURITY.md](./SECURITY.md) instead of opening a public issue.

## Setup

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e '.[dev,wakeword]'
roark-device download-models    # optional: runs the wake-word tests against the real models
```

## Checks

```bash
ruff check . && ruff format --check .
mypy            # strict
pytest
```

The tests must never reach a real Roark API: the handshake runs against the fake API in `tests/handshake.py`, and WebRTC runs over localhost. Audio and wake-word changes that need real hardware should say in the pull request which device they were tried on.

## Pull requests

Keep them focused, add tests for behaviour changes, and note user-facing changes in `CHANGELOG.md`. CI must be green.
