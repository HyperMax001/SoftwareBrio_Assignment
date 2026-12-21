"""Find the few subpages worth reading: about / team / contact / pricing.

Sources, in order: (1) sitemap.xml, (2) homepage links, (3) guessed paths (skipped when a
complete sitemap says they don't exist), then later (4) a second hop from fetched about pages.
Every URL is compared through `url_key()`, so a page is never fetched twice.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional
from urllib.parse import urljoin, urlsplit, urlunsplit

from playwright.async_api import Browser
from selectolax.lexbor import LexborHTMLParser

from .fetch import fetch_page
from .models import FetchedPage, PageStatus, ScrapeConfig
from .sitemap import SitemapResult, fetch_sitemap

OK_STATUSES = (PageStatus.OK, PageStatus.LOW_CONTENT)
MIN_TRUSTED_SITEMAP = 20       # a complete sitemap this big is trusted to veto guessed paths


@dataclass(frozen=True)
class Pick:
    url: str
    kind: str                  # about | team | contact | pricing | other
    source: str                # homepage | sitemap | guess | second_hop

# kind -> (path/anchor keywords, score). Order = tie-break priority.
KIND_RULES: dict[str, tuple[tuple[str, ...], int]] = {
    "team": (("team", "leadership", "founders", "our-team", "leaders"), 10),
    "about": (("about", "company", "story", "mission", "who-we-are"), 9),
    "contact": (("contact", "get-in-touch"), 8),
    "pricing": (("pricing", "plans"), 5),
    "careers": (("careers", "jobs"), 1),
}
# The LAST path segment must be one of these whole slugs. Loose "contains team" matching picks
# product/blog pages from sitemaps: sales-team-agent, contact-center, how-to-lead-your-team-...
SLUG_RULES: dict[str, re.Pattern[str]] = {
    "team": re.compile(r"^(our-|meet-(the-)?|the-)?(team|leadership(-team)?|founders|leaders|people|"
                       r"management(-team)?|executives?|executive-team)$"),
    "about": re.compile(r"^(about|about-us|about-[a-z0-9]+|company|our-company|our-story|story|mission|who-we-are)$"),
    "contact": re.compile(r"^(contact|contact-us|contact-sales|get-in-touch)$"),
    "pricing": re.compile(r"^(pricing|plans|pricing-plans)$"),
    "careers": re.compile(r"^(careers|jobs)$"),
}
GUESSED_PATHS = (("/about", "about"), ("/company", "about"), ("/team", "team"),
                 ("/contact", "contact"), ("/pricing", "pricing"))
SKIP_PATH_RE = re.compile(
    r"/(blog|docs?|documentation|legal|privacy|terms|cookie|login|log-in|signin|sign-in|signup|sign-up|"
    r"register|auth|cdn-cgi|wp-|tag|category|events?|webinars?|changelog|status|download|templates?|"
    r"integrations?|customers?/.+|news/.+|press/.+)(/|$)", re.I)
FILE_EXT_RE = re.compile(r"\.(pdf|png|jpe?g|gif|svg|webp|zip|mp4|mp3|xml|json|txt|css|js|ico)$", re.I)
LOCALE_RE = re.compile(r"^/[a-z]{2}(-[a-z]{2})?(/|$)", re.I)   # /de/, /fr-fr/ duplicates


def normalize_domain(raw: str) -> str:
    """'https://www.Example.com/x' -> 'example.com'."""
    raw = raw.strip().lower()
    host = urlsplit(raw if "//" in raw else f"//{raw}").hostname or raw
    return host.removeprefix("www.")


def same_site(url: str, domain: str) -> bool:
    """Host is the domain or its www variant (subdomains like docs./blog. are excluded)."""
    host = (urlsplit(url).hostname or "").lower().removeprefix("www.")
    return host == domain


def url_key(url: str) -> str:
    """Identity of a page for 'already visited?' checks: scheme, www., query, fragment and
    trailing slash ignored. https://www.x.com/About/?a=1#t == http://x.com/About"""
    parts = urlsplit(url.strip())
    host = (parts.hostname or "").lower().removeprefix("www.")
    path = re.sub(r"/{2,}", "/", parts.path).rstrip("/") or "/"
    return f"{host}{path}"


def normalize_url(href: str, base: str) -> Optional[str]:
    """Absolute https URL without query/fragment/trailing slash, or None if not a page link."""
    href = (href or "").strip()
    if not href or href.startswith(("#", "mailto:", "tel:", "javascript:", "data:")):
        return None
    parts = urlsplit(urljoin(base, href))
    if parts.scheme not in ("http", "https") or FILE_EXT_RE.search(parts.path):
        return None
    path = re.sub(r"/{2,}", "/", parts.path).rstrip("/") or "/"
    return urlunsplit(("https", parts.netloc.lower(), path, "", ""))


def _has_word(text: str, words: tuple[str, ...]) -> bool:
    return any(re.search(rf"(^|[^a-z]){re.escape(w)}([^a-z]|$)", text) for w in words)


def classify_url(url: str, anchor: str = "") -> tuple[str, int]:
    """(kind, score). The LAST path segment decides (/company/careers is careers, not about);
    parent segments and anchor text are weaker signals. Deep paths are penalised."""
    segs = [x for x in urlsplit(url).path.lower().split("/") if x]
    if not segs:
        return "home", 0
    last, parents, depth_penalty = segs[-1], "/".join(segs[:-1]), 2 * (len(segs) - 1)
    for kind, rx in SLUG_RULES.items():                       # strongest: the slug IS the page type
        if rx.match(last):
            return kind, max(1, KIND_RULES[kind][1] - depth_penalty)
    anchor = anchor.lower().strip()
    for text, penalty in ((anchor if len(anchor.split()) <= 3 else "", 3), (parents, 5)):   # weaker signals
        hits = [(kind, score - penalty) for kind, (words, score) in KIND_RULES.items() if text and _has_word(text, words)]
        if hits:
            kind, s = max(hits, key=lambda h: h[1])
            return kind, max(1, s - depth_penalty)
    return "other", 0


class Link(tuple):
    """(url, kind, score, source) for one page."""
    __slots__ = ()

    def __new__(cls, url: str, kind: str, score: int, source: str):
        return super().__new__(cls, (url, kind, score, source))

    url = property(lambda self: self[0])
    kind = property(lambda self: self[1])
    score = property(lambda self: self[2])
    source = property(lambda self: self[3])


Scored = dict[str, Link]          # url_key -> Link: one entry per page, so duplicates can't exist


def _accept(url: Optional[str], domain: str) -> bool:
    if not url or not same_site(url, domain):
        return False
    path = urlsplit(url).path
    return not (SKIP_PATH_RE.search(path) or LOCALE_RE.match(path) or FILE_EXT_RE.search(path))


def _add(out: Scored, link: Link) -> None:
    """Keep the best score per page; the label stays with the source that found it first."""
    key = url_key(link.url)
    prev = out.get(key)
    if prev is None:
        out[key] = link
    elif link.score > prev.score:
        out[key] = Link(prev.url, link.kind, link.score, prev.source)


def extract_links(html: str, base_url: str, domain: str, source: str = "homepage") -> Scored:
    """Same-site page links -> {url_key: Link}, best score kept per page."""
    out: Scored = {}
    for a in LexborHTMLParser(html).css("a[href]"):
        url = normalize_url(a.attributes.get("href") or "", base_url)
        if _accept(url, domain):
            kind, score = classify_url(url, a.text(strip=True)[:60])
            _add(out, Link(url, kind, score, source))
    return out


def sitemap_links(sitemap: SitemapResult, domain: str) -> Scored:
    """Sitemap URLs scored by path only (there is no anchor text)."""
    out: Scored = {}
    for raw in sitemap.urls:
        url = normalize_url(raw, f"https://{domain}/")
        if _accept(url, domain):
            kind, score = classify_url(url)
            if score > 0:
                _add(out, Link(url, kind, score, "sitemap"))
    return out


def merge_links(*sources: Scored) -> Scored:
    """Union by url_key; best score wins, earliest source is kept as the label."""
    out: Scored = {}
    for src in sources:
        for link in src.values():
            _add(out, link)
    return out


def select_pages(links: Scored, max_pages: int, base_url: str, known_pages: Optional[set[str]] = None,
                 visited: Iterable[str] = (), reserve_for_hop: int = 0) -> list[Pick]:
    """Pick up to max_pages-1 subpages: best URL per kind first (diversity), then guessed paths for
    missing kinds, then runners-up. `known_pages` (url_keys from a complete sitemap) vetoes guesses
    for pages the site says don't exist. Nothing whose url_key is in `visited` is picked.
    If no team page was found, `reserve_for_hop` slots are kept free from runners-up so the
    second hop can still fetch a leadership page linked from the about page."""
    budget = max_pages - 1
    ranked = sorted(((l.url, l.kind, l.score, l.source) for l in links.values() if l.score > 0 and l.kind != "careers"),
                    key=lambda x: (-x[2], len(x[0])))
    tier1: list[Pick] = []                                    # best link per kind
    for kind in ("team", "about", "contact", "pricing"):
        best = next((Pick(u, k, src) for u, k, _, src in ranked if k == kind), None)
        if best:
            tier1.append(best)
    have = {p.kind for p in tier1}
    root = f"{urlsplit(base_url).scheme}://{urlsplit(base_url).netloc}"
    tier2: list[Pick] = []                                    # guessed paths for missing key kinds
    for path, kind in GUESSED_PATHS:
        if kind in have or kind == "pricing":
            continue
        if known_pages is not None and url_key(root + path) not in known_pages:
            continue                                          # sitemap says it doesn't exist
        tier2.append(Pick(root + path, kind, "guess"))
        have.add(kind)
    tier3 = [Pick(u, k, src) for u, k, _, src in ranked]      # runners-up
    picked: list[Pick] = []
    taken = set(visited)
    for p in tier1 + tier2:
        if url_key(p.url) not in taken:
            taken.add(url_key(p.url))
            picked.append(p)
    runner_budget = budget - (reserve_for_hop if "team" not in have else 0)
    for p in tier3:
        if len(picked) >= runner_budget:
            break
        if url_key(p.url) not in taken:
            taken.add(url_key(p.url))
            picked.append(p)
    return picked[:budget]


def plan_second_hop(pages: list[FetchedPage], domain: str, visited: set[str], max_pages: int,
                    hop_max: int = 2) -> list[Pick]:
    """Links found ON the fetched about/team pages, for kinds we still lack (mostly team/leadership),
    within the remaining page budget, never revisiting a url_key."""
    ok = [p for p in pages if p.status in OK_STATUSES]
    missing = [k for k in ("team", "about", "contact") if k not in {p.kind for p in ok}]
    budget = min(hop_max, max_pages - len(ok))
    if not missing or budget <= 0:
        return []
    links = merge_links(*(extract_links(p.html, p.final_url or p.url, domain, "second_hop")
                          for p in ok if p.kind in ("about", "team")))
    ranked = sorted(((l.url, l.kind, l.score) for key, l in links.items()
                     if l.kind in missing and l.score > 0 and key not in visited),
                    key=lambda x: (missing.index(x[1]), -x[2], len(x[0])))
    picks: list[Pick] = []
    for u, k, _ in ranked:
        if k not in {p.kind for p in picks}:        # one per missing kind
            picks.append(Pick(u, k, "second_hop"))
    return picks[:budget]


async def fetch_homepage(browser: Browser, domain: str, cfg: ScrapeConfig) -> FetchedPage:
    """Try https://domain, then https://www.domain if the bare host fails at network level."""
    home = await fetch_page(browser, f"https://{domain}", cfg, kind="home")
    if home.status in (PageStatus.ERROR, PageStatus.TIMEOUT):
        alt = await fetch_page(browser, f"https://www.{domain}", cfg, kind="home")
        if alt.status in (PageStatus.OK, PageStatus.LOW_CONTENT):
            return alt
    return home


async def discover(browser: Browser, domain: str, cfg: ScrapeConfig
                   ) -> tuple[FetchedPage, list[Pick], SitemapResult]:
    """Sitemap first, then the homepage; merge, rank, pick. Returns (homepage, picks, sitemap)."""
    sitemap = await fetch_sitemap(domain, max_urls=cfg.sitemap_max_urls) if cfg.use_sitemap else SitemapResult()
    home = await fetch_homepage(browser, domain, cfg)
    if home.status not in OK_STATUSES:
        return home, [], sitemap          # dead/blocked site: don't probe subpages on it
    base = home.final_url or home.url
    links = merge_links(sitemap_links(sitemap, domain), extract_links(home.html, base, domain))
    trusted = sitemap.complete and len(sitemap.urls) >= MIN_TRUSTED_SITEMAP
    known = {url_key(u) for u in sitemap.urls} if trusted else None
    visited = {url_key(home.url), url_key(base)}
    reserve = 1 if cfg.second_hop else 0
    return home, select_pages(links, cfg.max_pages, base, known, visited, reserve), sitemap
