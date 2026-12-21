"""Resilient page fetching with Playwright. `fetch_page` never raises."""
from __future__ import annotations

import asyncio
import logging
import random
import re
import time
from enum import Enum
from typing import Optional

from playwright.async_api import Browser, Error as PlaywrightError, TimeoutError as PlaywrightTimeout

from .models import FetchedPage, PageStatus, RetryPolicy, ScrapeConfig
from .render import render_until_content

log = logging.getLogger(__name__)

USER_AGENTS = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.6 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
)

# Only judged on SHORT pages: a long page that merely mentions "captcha" is not a wall.
BOT_WALL_RE = re.compile(
    r"just a moment|checking your browser|verify you are (a )?human|are you a robot|"
    r"attention required|cf-chl|captcha|access denied|request blocked|unusual traffic",
    re.I,
)
BOT_WALL_MAX_CHARS = 2500
HEAVY_RESOURCES = {"image", "media", "font"}
# DNS / refused / TLS: retrying will not help (bogus domains fail fast)
FATAL_NET_RE = re.compile(r"ERR_NAME_NOT_RESOLVED|ERR_NAME_RESOLUTION_FAILED|ERR_CERT_|ERR_SSL_|"
                          r"ERR_ADDRESS_UNREACHABLE|ERR_CONNECTION_REFUSED", re.I)


class Decision(str, Enum):
    DONE = "done"              # success
    RETRY = "retry"            # backoff + retry
    RETRY_FRESH = "retry_fresh"  # 403 / bot wall: one retry with a new context + UA
    GIVE_UP = "give_up"


def classify_status(status: Optional[int], policy: RetryPolicy, attempt: int,
                    fresh_retry_used: bool) -> Decision:
    """Pure retry decision for an HTTP status (None = network error/timeout)."""
    if status is not None and status < 400:
        return Decision.DONE
    if attempt > policy.max_retries:
        return Decision.GIVE_UP
    if status is None or status in policy.retry_statuses:
        return Decision.RETRY
    if status in policy.retry_once_statuses:
        return Decision.GIVE_UP if fresh_retry_used else Decision.RETRY_FRESH
    return Decision.GIVE_UP     # never_retry (400/401/404) and any other 4xx


def backoff_delay(attempt: int, policy: RetryPolicy, retry_after: Optional[str] = None) -> float:
    """Exponential backoff with full jitter, capped. Honors a numeric Retry-After header."""
    if retry_after:
        try:
            return min(float(retry_after), policy.backoff_cap_s)
        except ValueError:      # HTTP-date form: fall back to backoff
            pass
    ceiling = min(policy.backoff_cap_s, policy.backoff_base ** attempt)
    return random.uniform(ceiling / 2, ceiling)


def status_for_failure(http_status: Optional[int], timed_out: bool, blocked: bool) -> PageStatus:
    """Map the last failed attempt to a PageStatus."""
    if blocked or http_status == 403:
        return PageStatus.BLOCKED
    if http_status == 404 or http_status == 410:
        return PageStatus.NOT_FOUND
    if timed_out:
        return PageStatus.TIMEOUT
    return PageStatus.ERROR


def looks_like_bot_wall(title: str, text: str) -> bool:
    """Challenge pages are short and contain tell-tale phrases."""
    return len(text) < BOT_WALL_MAX_CHARS and bool(BOT_WALL_RE.search(f"{title}\n{text}"))


async def _attempt(browser: Browser, url: str, cfg: ScrapeConfig, ua: str) -> dict:
    """One navigation in a fresh context. Returns a dict describing the outcome; raises on network errors."""
    context = await browser.new_context(
        user_agent=ua, locale="en-US", viewport={"width": 1366, "height": 900},
        extra_http_headers={"Accept-Language": "en-US,en;q=0.9"},
    )
    try:
        if cfg.block_heavy_resources:
            await context.route("**/*", lambda route: route.abort()
                                if route.request.resource_type in HEAVY_RESOURCES else route.continue_())
        page = await context.new_page()
        resp = await page.goto(url, wait_until="domcontentloaded", timeout=cfg.page_timeout_s * 1000)
        status = resp.status if resp else None
        headers = await resp.all_headers() if resp else {}
        if status is not None and status >= 400:
            text = await page.evaluate("() => document.body ? document.body.innerText.slice(0, 3000) : ''")
            return {"status": status, "retry_after": headers.get("retry-after"),
                    "blocked": looks_like_bot_wall(await page.title(), text)}
        rendered = await render_until_content(page, cfg.render)
        text = await page.evaluate("() => document.body ? document.body.innerText.slice(0, 3000) : ''")
        if looks_like_bot_wall(await page.title(), text):
            return {"status": status, "blocked": True}
        return {"status": status or 200, "html": await page.content(), "final_url": page.url,
                "rendered": rendered}
    finally:
        await context.close()


async def fetch_page(browser: Browser, url: str, cfg: ScrapeConfig, kind: str = "other") -> FetchedPage:
    """Fetch + render one URL with the retry policy. Never raises; failures become data.

    - 408/425/429/5xx/network errors: exponential backoff + jitter (Retry-After honored)
    - 403 or bot-wall page: ONE retry with a fresh context and different UA, then BLOCKED
    - 400/401/404, DNS/TLS errors: no retry
    """
    policy, start = cfg.retry, time.monotonic()
    attempt, fresh_used, ua = 0, False, random.choice(USER_AGENTS)
    last_status: Optional[int] = None
    timed_out = blocked = False
    error: Optional[str] = None

    while True:
        attempt += 1
        retry_after = None
        try:
            out = await _attempt(browser, url, cfg, ua)
            last_status, blocked, timed_out, error = out["status"], out.get("blocked", False), False, None
            retry_after = out.get("retry_after")
            if "html" in out:
                return FetchedPage(
                    url=url, kind=kind, final_url=out["final_url"], http_status=last_status,
                    status=PageStatus.OK if out["rendered"] else PageStatus.LOW_CONTENT,
                    html=out["html"], attempts=attempt, elapsed_s=round(time.monotonic() - start, 2))
            decision = (Decision.GIVE_UP if fresh_used else Decision.RETRY_FRESH) if blocked else \
                classify_status(last_status, policy, attempt, fresh_used)
        except PlaywrightTimeout as e:
            last_status, timed_out, error = None, True, f"timeout: {str(e).splitlines()[0]}"
            decision = classify_status(None, policy, attempt, fresh_used)
        except PlaywrightError as e:
            last_status, error = None, str(e).splitlines()[0]
            decision = Decision.GIVE_UP if FATAL_NET_RE.search(error) else \
                classify_status(None, policy, attempt, fresh_used)
        except Exception as e:  # anything unexpected is still data, never a crash
            last_status, error = None, f"{type(e).__name__}: {e}"
            decision = Decision.GIVE_UP

        if decision == Decision.GIVE_UP or attempt > policy.max_retries:
            status = status_for_failure(last_status, timed_out, blocked)
            log.info("give up %s after %d attempt(s): %s", url, attempt, status.value)
            return FetchedPage(url=url, kind=kind, status=status, http_status=last_status,
                               attempts=attempt, error=error or (f"HTTP {last_status}" if last_status else None),
                               elapsed_s=round(time.monotonic() - start, 2))
        if decision == Decision.RETRY_FRESH:
            fresh_used = True
            ua = random.choice([u for u in USER_AGENTS if u != ua])
            await asyncio.sleep(random.uniform(1.0, 2.5))
        else:
            delay = backoff_delay(attempt, policy, retry_after)
            log.info("retry %s in %.1fs (attempt %d, status=%s)", url, delay, attempt, last_status)
            await asyncio.sleep(delay)


async def fetch_many(browser: Browser, urls: list[tuple[str, str]], cfg: ScrapeConfig) -> list[FetchedPage]:
    """Fetch (url, kind) pairs concurrently, bounded by cfg.page_concurrency. Order preserved."""
    sem = asyncio.Semaphore(cfg.page_concurrency)

    async def one(url: str, kind: str) -> FetchedPage:
        async with sem:
            return await fetch_page(browser, url, cfg, kind)

    return list(await asyncio.gather(*(one(u, k) for u, k in urls)))
