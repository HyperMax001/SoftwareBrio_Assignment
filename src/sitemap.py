"""sitemap.xml lookup: the site's own list of pages, read with plain HTTP (no browser).

robots.txt "Sitemap:" lines (fallback /sitemap.xml) -> urlset or sitemapindex.
For an index we open only the sub-sitemaps that look like the marketing site
(www/pages/main), never docs/blog/api-network dumps, which can hold millions of URLs.
Bounded everywhere: files opened, bytes read, URLs kept. Never raises.
"""
from __future__ import annotations

import gzip
import logging
import re
from dataclasses import dataclass, field
from typing import Optional

import httpx

from .fetch import USER_AGENTS

log = logging.getLogger(__name__)

LOC_RE = re.compile(r"<loc>\s*(?:<!\[CDATA\[)?\s*([^<\s\]]+)", re.I)
ROBOTS_SITEMAP_RE = re.compile(r"(?im)^\s*sitemap:\s*(\S+)")
GOOD_CHILD_RE = re.compile(r"www|pages?|main|marketing|site|static|mk|company|default", re.I)
BAD_CHILD_RE = re.compile(r"docs?|kb|knowledge|library|blog|posts?|api-network|help|community|changelog|"
                          r"templates?|integrations?|customers?|learn|academy|news|events?|careers|jobs|"
                          r"partners?|marketplace|forum|videos?|images?|products?|collections|workspaces|requests", re.I)
MAX_BYTES = 8_000_000           # per file
MAX_FILES = 4                   # robots/sitemap + a few children


@dataclass
class SitemapResult:
    urls: list[str] = field(default_factory=list)     # page URLs (same order as in the files)
    files: list[str] = field(default_factory=list)    # sitemap files actually read
    complete: bool = False                             # read a page list (urlset) without hitting caps
    error: Optional[str] = None


def child_score(url: str) -> int:
    """Rank sub-sitemaps by name: marketing pages good, docs/blog/data dumps bad."""
    name = url.rsplit("/", 2)[-2] + "/" + url.rsplit("/", 1)[-1]
    return (3 if GOOD_CHILD_RE.search(name) else 0) - (5 if BAD_CHILD_RE.search(name) else 0)


def parse_sitemap(xml: str) -> tuple[bool, list[str]]:
    """(is_index, locs). Regex instead of an XML parser: tolerant of namespaces and broken files."""
    return "<sitemapindex" in xml[:2000].lower(), LOC_RE.findall(xml)


async def _get_text(client: httpx.AsyncClient, url: str) -> Optional[str]:
    """GET with a byte cap; transparently gunzips .gz sitemaps. None on any failure."""
    try:
        async with client.stream("GET", url) as r:
            if r.status_code != 200:
                return None
            buf = bytearray()
            async for chunk in r.aiter_bytes():
                buf += chunk
                if len(buf) > MAX_BYTES:
                    break
        data = bytes(buf)
        if data[:2] == b"\x1f\x8b":
            data = gzip.decompress(data)
        return data.decode("utf-8", errors="replace")
    except Exception as e:  # network, TLS, bad gzip: sitemap is optional
        log.debug("sitemap fetch failed %s: %s", url, e)
        return None


async def fetch_sitemap(domain: str, timeout_s: float = 10.0, max_urls: int = 5000,
                        transport: Optional[httpx.AsyncBaseTransport] = None) -> SitemapResult:
    """Find and read the site's sitemap. Returns whatever it could read; never raises."""
    res = SitemapResult()
    headers = {"User-Agent": USER_AGENTS[0], "Accept": "application/xml,text/xml,*/*"}
    async with httpx.AsyncClient(follow_redirects=True, timeout=timeout_s, headers=headers,
                                 transport=transport) as client:
        robots = await _get_text(client, f"https://{domain}/robots.txt") or ""
        queue = ROBOTS_SITEMAP_RE.findall(robots)[:2] or [f"https://{domain}/sitemap.xml"]
        seen: set[str] = set()
        while queue and len(res.files) < MAX_FILES and len(res.urls) < max_urls:
            url = queue.pop(0)
            if url in seen:
                continue
            seen.add(url)
            xml = await _get_text(client, url)
            if xml is None:
                continue
            res.files.append(url)
            is_index, locs = parse_sitemap(xml)
            if is_index:            # open the most marketing-looking children first, skip data dumps
                children = sorted((c for c in locs if child_score(c) >= 0), key=child_score, reverse=True)
                queue = children[:2] + queue
            else:
                res.urls.extend(locs[: max_urls - len(res.urls)])
                res.complete = len(locs) < max_urls and len(xml) < MAX_BYTES
    if not res.files:
        res.error = "no sitemap found"
    log.info("[%s] sitemap: %d URLs from %s", domain, len(res.urls), res.files or "none")
    return res
