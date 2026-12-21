"""Run-scoped resources shared by graph nodes (one headless browser per run).

The browser is NOT stored in graph state or ScrapeConfig: it is a live resource, not data.
It is passed to every node through LangGraph's typed runtime context:

    app.ainvoke(state, context=RunContext(browser=b))
    async def node(state: GraphState, runtime: Runtime[RunContext]) -> dict: ...

Pages still get a fresh BrowserContext each (cheap, isolated cookies/UA); only the
expensive Chromium process is shared.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator, Optional

from playwright.async_api import Browser, async_playwright


@dataclass
class RunContext:
    """Objects shared by all nodes of all domains in one run."""
    browser: Optional[Browser] = None   # None only in tests / visualization
    llm: Any = None                     # async Instructor client (None in dry-run / tests)
    llm_error: Optional[str] = None     # why the client could not be created
    search: Any = None                  # AsyncTavilyClient, None if no key / disabled


@asynccontextmanager
async def launch_browser(headless: bool = True) -> AsyncIterator[Browser]:
    """Launch one Chromium for the whole run and always close it, even on errors."""
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(
            headless=headless,
            args=["--disable-blink-features=AutomationControlled"],  # hides navigator.webdriver flag
        )
        try:
            yield browser
        finally:
            await browser.close()


def require_browser(ctx: RunContext) -> Browser:
    """Return the shared browser or fail loudly (the node guard turns this into an error entry)."""
    if ctx.browser is None:
        raise RuntimeError("No browser in RunContext; run via run_all() or pass context=RunContext(browser=...)")
    return ctx.browser
