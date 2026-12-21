"""Wait for JS-rendered content without sleeping blindly."""
from __future__ import annotations

import logging

from playwright.async_api import Page

from .models import RenderPolicy

log = logging.getLogger(__name__)

_VISIBLE_CHARS_JS = "() => (document.body ? document.body.innerText.length : 0)"


async def visible_chars(page: Page) -> int:
    """Length of the page's *visible* text (innerText respects CSS display/visibility)."""
    try:
        return int(await page.evaluate(_VISIBLE_CHARS_JS))
    except Exception:  # page navigated / context closed mid-measure
        return 0


async def render_until_content(page: Page, policy: RenderPolicy) -> bool:
    """Wait with exponential steps until the page shows >= min_visible_chars of text.

    Measures *before* the first wait too: server-rendered pages exit with zero delay.
    If still thin after all waits, scroll to the bottom and back once (triggers lazy
    loaders) and wait briefly for network idle. Returns False if the page stays thin.
    """
    waited = 0.0
    for step in (0.0, *policy.waits_s):
        step = min(step, policy.max_total_wait_s - waited)
        if step < 0:
            break
        if step:
            await page.wait_for_timeout(step * 1000)
            waited += step
        if await visible_chars(page) >= policy.min_visible_chars:
            return True
        if waited >= policy.max_total_wait_s:
            break

    if not policy.scroll_fallback:
        return False
    try:
        await page.evaluate("() => window.scrollTo(0, document.body.scrollHeight)")
        await page.wait_for_timeout(1500)
        await page.evaluate("() => window.scrollTo(0, 0)")
        await page.wait_for_load_state("networkidle", timeout=3000)
    except Exception:  # networkidle never reached on chatty sites: fine, just measure
        pass
    chars = await visible_chars(page)
    log.debug("render thin after %.1fs: %d chars on %s", waited, chars, page.url)
    return chars >= policy.min_visible_chars
