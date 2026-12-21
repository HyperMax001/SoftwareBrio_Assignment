"""Graph routing + resilience tests. No network, no browser: nodes are monkeypatched."""
from __future__ import annotations

import pytest

from src import graph
from src.browser import RunContext
from src.models import CompanyIntel, FetchedPage, Layer, PageStatus, ScrapeConfig, TeamMember

CFG = ScrapeConfig(enable_linkedin_search=False, debug_dir=None)


def _layer(level: int) -> Layer:
    return Layer(level=level, name="snippets", text="x", tokens=1, confidence_mult=1.0)


def _ok_page(url: str = "https://a.com") -> FetchedPage:
    return FetchedPage(url=url, status=PageStatus.OK, html="<p>hi</p>")


async def _run(domain: str = "a.com", cfg: ScrapeConfig = CFG):
    return await graph.run_domain(graph.build_graph(), domain, cfg, RunContext())


def _patch(monkeypatch, **fns) -> None:
    for name, fn in fns.items():
        monkeypatch.setattr(graph, name, fn)


async def test_stub_graph_fails_soft():
    """With every tool still a stub, the run must end in a failed DomainResult, not an exception."""
    res = await _run("thisdoesnotexist12345.com")
    assert res.status == "failed"
    assert res.domain == "thisdoesnotexist12345.com"
    assert any("discover_pages" in e for e in res.errors)
    assert any("fetch_pages" in e for e in res.errors)


async def test_all_pages_failed_routes_to_finalize(monkeypatch):
    calls: list[str] = []

    async def fetch(state, runtime):
        return {"pages": [FetchedPage(url="https://a.com", status=PageStatus.BLOCKED)]}

    async def layers(state, runtime):
        calls.append("build_layers")
        return {}

    _patch(monkeypatch, discover_pages=_noop({"page_urls": ["https://a.com"]}),
           fetch_pages=fetch, build_layers=layers)
    res = await _run()
    assert calls == []                          # skipped
    assert res.status == "failed"
    assert res.pages[0]["status"] == "blocked"


async def test_no_layers_skips_extraction(monkeypatch):
    calls: list[str] = []

    async def extract(state, runtime):
        calls.append("extract")
        return {}

    _patch(monkeypatch, discover_pages=_noop({}), fetch_pages=_noop({"pages": [_ok_page()]}),
           build_layers=_noop({"layers": [], "layer_idx": 0}), extract_layer=extract)
    res = await _run()
    assert calls == [] and res.status == "failed"


async def test_extract_error_still_escalates_and_terminates(monkeypatch):
    """A crashing extractor must advance layer_idx (guard fallback) -> one call per layer, then finalize."""
    calls: list[int] = []

    async def extract(state, runtime):
        calls.append(state["layer_idx"])
        raise RuntimeError("llm down")

    _patch(monkeypatch, discover_pages=_noop({}), fetch_pages=_noop({"pages": [_ok_page()]}),
           build_layers=_noop({"layers": [_layer(1), _layer(2), _layer(3)], "layer_idx": 0}),
           extract_layer=extract)
    res = await _run()
    assert calls == [0, 1, 2]
    assert sum("llm down" in e for e in res.errors) == 3   # errors appended, not overwritten


async def test_stops_escalating_when_complete_then_linkedin(monkeypatch):
    calls: list[str] = []
    full = CompanyIntel(overview="A. B.", icp="devs", contact_emails=["hi@a.com"],
                        team=[TeamMember(name="Ann", role="CEO")])

    async def extract(state, runtime):
        calls.append("extract")
        return {"intel": full, "missing_fields": [], "layer_idx": state["layer_idx"] + 1}

    async def search(state, runtime):
        calls.append("search")
        return {}

    _patch(monkeypatch, discover_pages=_noop({}), fetch_pages=_noop({"pages": [_ok_page()]}),
           build_layers=_noop({"layers": [_layer(1), _layer(2)], "layer_idx": 0}),
           extract_layer=extract, linkedin_search=search)
    res = await _run(cfg=ScrapeConfig(enable_linkedin_search=True, debug_dir=None))
    assert calls == ["extract", "search"]       # L2 never used; Ann has no LinkedIn -> search
    assert res.status == "success"


def _noop(update: dict):
    async def fn(state, runtime):
        return update
    return fn


@pytest.mark.parametrize("intel,expected", [
    (CompanyIntel(), "failed"),
    (CompanyIntel(icp="devs"), "partial"),
    (CompanyIntel(overview="a", icp="b", contact_emails=["x@y.z"], team=[TeamMember(name="n")]), "success"),
])
def test_compute_status(intel, expected):
    assert graph.compute_status(intel) == expected


def _real_layers_state():
    from src.models import Candidates
    return {"layers": [_layer(1), _layer(2), _layer(3)], "layer_idx": 0, "candidates": Candidates(),
            "missing_fields": ["overview", "icp", "team"]}


async def test_no_llm_client_one_error_no_escalation(monkeypatch):
    _patch(monkeypatch, discover_pages=_noop({}), fetch_pages=_noop({"pages": [_ok_page()]}),
           build_layers=_noop(_real_layers_state()))
    res = await _run(cfg=ScrapeConfig(enable_linkedin_search=False, debug_dir=None))
    assert len(res.errors) == 1 and "LLM unavailable" in res.errors[0]
    assert res.usage == []


async def test_dry_run_estimates_every_layer_without_calls(monkeypatch):
    _patch(monkeypatch, discover_pages=_noop({}), fetch_pages=_noop({"pages": [_ok_page()]}),
           build_layers=_noop(_real_layers_state()))
    res = await _run(cfg=ScrapeConfig(dry_run=True, debug_dir=None))
    assert [u.step for u in res.usage] == [f"extract_L{i} (dry-run estimate)" for i in (1, 2, 3)]
    assert all(u.cost_usd == 0 and u.prompt_tokens > 0 for u in res.usage)
    assert res.token_savings.sent_tokens == sum(u.prompt_tokens for u in res.usage)


def test_failed_domain_explains_why():
    from src.graph import build_result
    from src.models import FetchedPage, PageStatus
    page = FetchedPage(url="https://dead.example", kind="home", status=PageStatus.ERROR,
                       error="net::ERR_NAME_NOT_RESOLVED at https://dead.example/")
    r = build_result({"domain": "dead.example", "pages": [page]}, confidence=0.0)
    assert r.status == "failed" and r.pages[0]["error"].startswith("net::ERR_NAME_NOT_RESOLVED")
    assert r.errors[0].startswith("no page could be fetched: https://dead.example -> error (net::ERR_NAME")
