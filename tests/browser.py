"""A headless browser for the tests of the device's page, over the DevTools protocol.

Nothing to install: it uses a Chrome or Chromium that is already there (GitHub's Ubuntu runners
have one), and the tests that need it are skipped without one.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
import tempfile
from pathlib import Path
from types import TracebackType
from typing import Any

import aiohttp

_NAMES = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome")
_CACHES = ("Library/Caches/ms-playwright", ".cache/ms-playwright")


_MAC = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


def find_browser() -> str | None:
    for name in _NAMES:
        if path := shutil.which(name):
            return path
    for cache in _CACHES:  # a browser Playwright downloaded for something else
        found = sorted((Path.home() / cache).glob("chromium_headless_shell-*/*/*headless*shell"))
        if found:
            return str(found[-1])
    return str(_MAC) if _MAC.exists() else None


class Browser:
    """One page of its own: ``async with Browser(path, width, height) as page``."""

    def __init__(self, path: str, width: int = 1280, height: int = 800) -> None:
        self.path = path
        self.size = (width, height)
        self._next = 0

    async def __aenter__(self) -> Browser:
        self._profile = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.process = await asyncio.create_subprocess_exec(
            self.path,
            "--headless",
            "--no-sandbox",
            "--disable-gpu",
            "--mute-audio",
            "--no-first-run",
            "--remote-debugging-port=0",
            f"--user-data-dir={self._profile.name}",
            "about:blank",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        self._http = aiohttp.ClientSession()
        try:
            port_file = Path(self._profile.name) / "DevToolsActivePort"
            async with asyncio.timeout(30):
                while not (port_file.exists() and port_file.read_text().strip()):
                    await asyncio.sleep(0.05)
                port = port_file.read_text().split()[0]
                async with self._http.get(f"http://127.0.0.1:{port}/json") as r:
                    page = next(t for t in await r.json() if t["type"] == "page")
            self._ws = await self._http.ws_connect(page["webSocketDebuggerUrl"], max_msg_size=0)
            width, height = self.size
            await self.send(
                "Emulation.setDeviceMetricsOverride",
                width=width,
                height=height,
                deviceScaleFactor=1,
                mobile=False,
            )
        except BaseException:
            await self._close()
            raise
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self._close()

    async def _close(self) -> None:
        await self._http.close()
        with contextlib.suppress(ProcessLookupError):
            self.process.kill()
        await self.process.wait()
        self._profile.cleanup()

    async def send(self, method: str, **params: Any) -> dict[str, Any]:
        self._next += 1
        await self._ws.send_json({"id": self._next, "method": method, "params": params})
        while True:
            answer = json.loads((await asyncio.wait_for(self._ws.receive(), 30)).data)
            if answer.get("id") == self._next:
                assert "error" not in answer, answer
                return answer["result"]  # type: ignore[no-any-return]

    async def js(self, expression: str) -> Any:
        """The value of an expression in the page; a promise is awaited."""
        out = await self.send(
            "Runtime.evaluate", expression=expression, awaitPromise=True, returnByValue=True
        )
        assert "exceptionDetails" not in out, out
        return out["result"].get("value")

    async def open(self, url: str, *, first: str = "") -> None:
        """Load a page; ``first`` is a script that runs before the page's own."""
        await self.send("Page.enable")
        if first:
            await self.send("Page.addScriptToEvaluateOnNewDocument", source=first)
        await self.send("Page.navigate", url=url)
        await self.until("document.readyState === 'complete'")

    async def until(self, expression: str, secs: float = 10.0) -> None:
        async with asyncio.timeout(secs):
            while not await self.js(expression):
                await asyncio.sleep(0.05)
