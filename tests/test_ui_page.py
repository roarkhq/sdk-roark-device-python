"""The device's page in a real browser: what the caption shows, and that an idle page rests."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest
from browser import Browser, find_browser

from roark_device.ui import DeviceUI

BROWSER = find_browser()
pytestmark = pytest.mark.skipif(BROWSER is None, reason="needs Chrome or Chromium")

ROOT = "document.querySelector('roark-device-ui').shadowRoot"
# Counts the frames the page asks for.
COUNT_FRAMES = """
  window.frames_drawn = 0;
  const ask = window.requestAnimationFrame.bind(window);
  window.requestAnimationFrame = (f) => ask((t) => { window.frames_drawn++; f(t); });
"""
# The words of the caption whose box is inside the caption's visible part.
VISIBLE_WORDS = f"""(() => {{
  const el = {ROOT}.querySelector(".caption .txt"), box = el.getBoundingClientRect();
  const text = el.firstChild, seen = [];
  for (const m of text.data.matchAll(/\\S+/g)) {{
    const r = document.createRange();
    r.setStart(text, m.index); r.setEnd(text, m.index + m[0].length);
    const b = r.getBoundingClientRect();
    if (b.top >= box.top - 4 && b.bottom <= box.bottom + 4) seen.push(m[0]);
  }}
  return seen;
}})()"""
# Animations that keep the browser drawing: endless and running, on something that is shown.
ENDLESS = f"""{ROOT}.getAnimations().filter((a) =>
  a.playState === "running" && a.effect.getComputedTiming().iterations === Infinity).length"""


@asynccontextmanager
async def open_page(width: int = 800, height: int = 480) -> AsyncIterator[tuple[DeviceUI, Browser]]:
    assert BROWSER is not None
    ui = DeviceUI(port=0)
    async with ui, Browser(BROWSER, width, height) as page:
        await page.open(ui.url, first=COUNT_FRAMES)
        await page.until(f"!{ROOT}.querySelector('#root').classList.contains('unlinked')")
        yield ui, page


def say(ui: DeviceUI, text: str) -> None:
    ui.send(
        {
            "type": "transcript",
            "role": "assistant",
            "call": ui.call,
            "turn": 1,
            "text": text,
            "final": False,
        }
    )


@pytest.mark.parametrize(("width", "height"), [(480, 320), (1920, 1080)])
async def test_a_long_caption_shows_the_words_being_said(width: int, height: int) -> None:
    words = [f"word{i}" for i in range(120)]
    async with open_page(width, height) as (ui, page):
        ui.set_state("speaking")
        say(ui, "A short one")
        await page.until(f"{ROOT}.querySelector('.caption .txt').textContent === 'A short one'")
        assert await page.js(VISIBLE_WORDS) == ["A", "short", "one"]
        for end in (60, 90, 120):
            say(ui, " ".join(words[:end]))
            await page.until(
                f"{ROOT}.querySelector('.caption .txt').textContent.endsWith('word{end - 1}')"
            )
            seen = await page.js(VISIBLE_WORDS)
            assert seen == words[end - len(seen) : end]  # the last ones, in order
            assert 6 <= len(seen) < 60


async def test_an_idle_page_draws_nothing() -> None:
    async with open_page() as (ui, page):

        async def frames(secs: float) -> int:
            before = await page.js("frames_drawn")
            await asyncio.sleep(secs)
            return int(await page.js("frames_drawn") - before)

        assert await frames(1) == 0
        assert await page.js(ENDLESS) == 0

        ui.set_state("speaking")  # a call: the orb moves
        ui.send({"type": "level", "mic": 0, "speaker": 0.8})
        await page.until(f"new DOMMatrix({ROOT}.querySelector('.lvl').style.transform).a > 1.15")
        assert await frames(1) > 5
        assert await page.js(ENDLESS) > 0

        ui.set_state("idle")  # over: the level falls back to rest, and then it is still again
        await page.until(f"{ROOT}.querySelector('.lvl').style.transform === 'scale(1)'")
        await asyncio.sleep(0.2)
        assert await frames(1) == 0
        assert await page.js(ENDLESS) == 0
