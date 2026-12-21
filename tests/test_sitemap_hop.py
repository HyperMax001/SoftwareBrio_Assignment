"""sitemap.xml reading, merge with homepage links, guess veto, visited filter, second hop. No network."""
import gzip

import httpx

from src.discovery import (Link, extract_links, merge_links, plan_second_hop, select_pages, sitemap_links,
                           url_key)
from src.graph import dedupe_pages
from src.models import FetchedPage, PageStatus
from src.sitemap import SitemapResult, child_score, fetch_sitemap, parse_sitemap

INDEX = """<?xml version="1.0"?><sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
<sitemap><loc>https://x.com/api-network-sitemap-requests.xml</loc></sitemap>
<sitemap><loc>https://x.com/docs/sitemap.xml</loc></sitemap>
<sitemap><loc>https://x.com/sitemap_www.xml.gz</loc></sitemap></sitemapindex>"""
PAGES = "<urlset>" + "".join(f"<url><loc>https://www.x.com/{p}</loc></url>" for p in
                             ["", "company", "company/leadership", "pricing", "blog/post-1", "de/company"]
                             + [f"product/f{i}" for i in range(30)]) + "</urlset>"


def _transport(requested: list[str]) -> httpx.MockTransport:
    def handler(req: httpx.Request) -> httpx.Response:
        requested.append(str(req.url))
        path = req.url.path
        if path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nSitemap: https://x.com/sitemap.xml\n")
        if path == "/sitemap.xml":
            return httpx.Response(200, text=INDEX)
        if path == "/sitemap_www.xml.gz":
            return httpx.Response(200, content=gzip.compress(PAGES.encode()))
        return httpx.Response(404)
    return httpx.MockTransport(handler)


async def test_fetch_sitemap_follows_robots_index_and_gzip_skips_dumps():
    requested: list[str] = []
    res = await fetch_sitemap("x.com", transport=_transport(requested))
    assert "https://www.x.com/company/leadership" in res.urls and res.complete
    assert not any("api-network" in u or "docs" in u for u in requested)   # data dumps never opened
    assert res.files == ["https://x.com/sitemap.xml", "https://x.com/sitemap_www.xml.gz"]


async def test_fetch_sitemap_missing_is_not_an_error_for_the_run():
    res = await fetch_sitemap("x.com", transport=httpx.MockTransport(lambda r: httpx.Response(404)))
    assert res.urls == [] and res.error == "no sitemap found"


def test_parse_and_child_score():
    assert parse_sitemap(INDEX)[0] is True and parse_sitemap(PAGES)[0] is False
    assert child_score("https://x.com/_mk-www-next/sitemap.xml") > 0
    assert child_score("https://x.com/api-network-sitemap-public-team-collections.xml") < 0
    assert child_score("https://x.com/docs/sitemap.xml") < 0


def test_url_key_ignores_www_scheme_query_fragment_slash():
    assert url_key("https://www.X.com/About/?a=1#t") == url_key("http://x.com/About") == "x.com/About"
    assert url_key("https://x.com") == url_key("https://x.com/") == "x.com/"


def test_sitemap_finds_unlinked_page_and_merges_with_homepage():
    sm = SitemapResult(urls=["https://www.x.com/company", "https://www.x.com/company/leadership",
                             "https://www.x.com/blog/post", "https://www.x.com/de/company"], complete=True)
    home = extract_links('<a href="/company/">Company</a><a href="/pricing">Pricing</a>', "https://x.com/", "x.com")
    links = merge_links(sitemap_links(sm, "x.com"), home)
    assert set(links) == {"x.com/company", "x.com/company/leadership", "x.com/pricing"}  # blog + /de/ filtered
    assert links["x.com/company"].source == "sitemap"            # first finder keeps the label
    picks = select_pages(links, 5, "https://x.com/")
    assert ("https://www.x.com/company/leadership", "team") in [(p.url, p.kind) for p in picks]


def test_complete_sitemap_vetoes_guessed_paths():
    links = {"x.com/pricing": Link("https://x.com/pricing", "pricing", 5, "homepage")}
    known = {url_key(u) for u in ["https://x.com/", "https://x.com/pricing", "https://x.com/contact"]}
    picks = select_pages(links, 5, "https://x.com/", known_pages=known)
    assert [p.url for p in picks if p.source == "guess"] == ["https://x.com/contact"]   # /about,/team don't exist
    no_sitemap = select_pages(links, 5, "https://x.com/")
    assert {"https://x.com/about", "https://x.com/team"} <= {p.url for p in no_sitemap}


def test_select_pages_never_returns_visited_or_duplicate_pages():
    links = merge_links(extract_links('<a href="/about">a</a><a href="https://www.x.com/about/">b</a>'
                                      '<a href="/contact">c</a>', "https://x.com/", "x.com"))
    picks = select_pages(links, 5, "https://x.com/", visited={"x.com/contact"})
    urls = [url_key(p.url) for p in picks]
    assert urls.count("x.com/about") == 1 and "x.com/contact" not in urls


def _page(url, kind, html="", status=PageStatus.OK, final=None):
    return FetchedPage(url=url, final_url=final or url, kind=kind, status=status, html=html)


def test_second_hop_follows_about_page_links_for_missing_kinds_only():
    about = _page("https://x.com/company", "about",
                  '<a href="/company/leadership">Leadership</a><a href="/">Home</a>'
                  '<a href="/pricing">Pricing</a><a href="/contact">Contact</a>')
    pages = [_page("https://x.com/", "home"), about, _page("https://x.com/pricing", "pricing")]
    visited = {url_key(p.url) for p in pages} | {"x.com/contact"}        # contact was tried (404)
    picks = plan_second_hop(pages, "x.com", visited, max_pages=5)
    assert [(p.url, p.kind, p.source) for p in picks] == [("https://x.com/company/leadership", "team", "second_hop")]


def test_second_hop_respects_page_budget():
    about = _page("https://x.com/about", "about", '<a href="/team">Team</a>')
    pages = [_page(f"https://x.com/p{i}", "other") for i in range(4)] + [about]
    assert plan_second_hop(pages, "x.com", set(), max_pages=5) == []     # 5 ok pages already


def test_dedupe_pages_drops_redirect_to_seen_page():
    pages = [_page("https://x.com/pricing", "pricing", final="https://www.x.com/pricing/"),
             _page("https://x.com/team", "team", final="https://www.x.com/pricing")]
    assert [p.url for p in dedupe_pages(pages)] == ["https://x.com/pricing"]


def test_slug_rules_reject_product_and_blog_slugs():
    from src.discovery import classify_url
    for url in ("https://vapi.ai/custom-agents/sales-team-agent", "https://vapi.ai/solutions/contact-center",
                "https://x.com/customer-stories/finserv-company", "https://x.com/blog/how-to-lead-your-team"):
        assert classify_url(url) == ("other", 0), url
    assert classify_url("https://x.com/company/about-postman")[0] == "about"
    assert classify_url("https://x.com/contact-sales")[0] == "contact"
    assert classify_url("https://x.com/company/leadership")[0] == "team"
    assert classify_url("https://vapi.ai/sales", anchor="Contact sales")[0] == "contact"   # anchor still counts


def test_runner_ups_leave_a_slot_for_the_second_hop_when_team_missing():
    html = ('<a href="/about">a</a><a href="/contact">c</a><a href="/contact-sales">s</a>'
            '<a href="/pricing">p</a><a href="/company">co</a>')
    links = extract_links(html, "https://x.com/", "x.com")
    known = set(links) | {"x.com/"}                      # complete sitemap: no /team on this site
    picks = select_pages(links, 5, "https://x.com/", known_pages=known, reserve_for_hop=1)
    assert len(picks) == 3 and "team" not in {p.kind for p in picks}      # 4th slot kept free
    assert len(select_pages(links, 5, "https://x.com/", known_pages=known)) == 4
