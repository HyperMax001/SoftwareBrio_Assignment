"""LangGraph state graph for one domain. Each node wraps a tool.

Resilience rules enforced here (not inside the tools):
- Every node is wrapped by `_guard`: an exception never escapes a node. It becomes an
  entry in `errors` plus a node-specific fallback update that keeps the graph moving.
- `extract_layer` always advances `layer_idx`, even on failure, so the escalation loop terminates.
- `finalize` only reads state with defaults, so it works on every path (incl. "all pages failed").
"""
from __future__ import annotations

import asyncio
import functools
import logging
from typing import Awaitable, Callable, Optional

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from .browser import RunContext, launch_browser, require_browser
from .cost import format_cost, llm_cost, total_cost
from .discovery import OK_STATUSES, classify_url, discover, plan_second_hop, url_key
from .extract import (LLMCallFailed, LeadershipOut, build_messages, build_search_messages, call_llm, make_client,
                      merge_fill_only, missing_llm_fields,
                      response_model_for)
from .fetch import fetch_many
from .layers import MULT, build_all_layers, is_company_email, save_debug
from .models import (CompanyIntel, DomainResult, FetchedPage, FieldProvenance, GraphState, PageStatus, ScrapeConfig,
                     TokenSavings, UsageRecord)
from .search import enrich_linkedin, has_top_leader, make_tavily_client

REQUIRED = ("overview", "icp", "contact_emails", "team")
log = logging.getLogger(__name__)

NodeFn = Callable[[GraphState, Runtime[RunContext]], Awaitable[dict]]


# ───────────────────────── Nodes (stubs: filled in stages 1-6) ─────────────────────────
async def discover_pages(state: GraphState, runtime: Runtime[RunContext]) -> dict:
    """Tool: fetch homepage, rank links by keyword (about/team/contact/pricing),
    fall back to guessed paths. Returns {'homepage': FetchedPage, 'page_urls': [...]}."""
    home, picks, sitemap = await discover(require_browser(runtime.context), state["domain"], state["config"])
    log.info("[%s] homepage %s, %d subpages: %s", state["domain"], home.status.value, len(picks),
             [f"{p.url} ({p.source})" for p in picks])
    visited = {url_key(home.url), url_key(home.final_url or home.url)} | {url_key(p.url) for p in picks}
    return {"homepage": home, "page_urls": [p.url for p in picks], "page_kinds": {p.url: p.kind for p in picks},
            "page_sources": {p.url: p.source for p in picks}, "visited": sorted(visited),
            "sitemap": {"files": sitemap.files, "urls": len(sitemap.urls)}}


async def fetch_pages(state: GraphState, runtime: Runtime[RunContext]) -> dict:
    """Tool: Playwright fetch per URL with RetryPolicy + render_until_content().
    Reuses state['homepage'] instead of fetching it again.
    Never raises; failures become FetchedPage(status=...). Returns {'pages': [...]}."""
    home = state.get("homepage")
    if home:
        home.source = "home"
    urls = [u for u in state.get("page_urls", []) if not home or url_key(u) != url_key(home.url)]
    kinds, sources = state.get("page_kinds", {}), state.get("page_sources", {})
    subpages = await fetch_many(require_browser(runtime.context),
                                [(u, kinds.get(u) or classify_url(u)[0]) for u in urls], state["config"]) if urls else []
    for p in subpages:
        p.source = sources.get(p.url, p.source)
    pages = dedupe_pages(([home] if home else []) + subpages)
    _log_pages(state["domain"], pages)
    return {"pages": pages, "visited": _visited_with(state, pages)}


async def follow_links(state: GraphState, runtime: Runtime[RunContext]) -> dict:
    """Tool (second hop): rank links found ON the fetched about/team pages and fetch the best page
    for each still-missing kind (usually team/leadership), within max_pages, skipping visited pages."""
    cfg, domain, pages = state["config"], state["domain"], state.get("pages", [])
    picks = plan_second_hop(pages, domain, set(state.get("visited", [])), cfg.max_pages, cfg.hop_max_pages)
    if not picks:
        log.info("[%s] second hop: nothing new to follow", domain)
        return {}
    log.info("[%s] second hop: %s", domain, [f"{p.url} ({p.kind})" for p in picks])
    new = await fetch_many(require_browser(runtime.context), [(p.url, p.kind) for p in picks], cfg)
    for p in new:
        p.source = "second_hop"
    merged = dedupe_pages(pages + new)
    _log_pages(domain, [p for p in merged if p in new])
    return {"pages": merged, "visited": _visited_with(state, new)}


def _visited_with(state: GraphState, pages: list[FetchedPage]) -> list[str]:
    """visited ∪ {requested URL, landed URL} of each page (redirect targets count as visited)."""
    keys = set(state.get("visited", []))
    for p in pages:
        keys |= {url_key(p.url), url_key(p.final_url or p.url)}
    return sorted(keys)


def _log_pages(domain: str, pages: list[FetchedPage]) -> None:
    for p in pages:
        log.info("[%s] %-11s %-8s %-10s %s (%d attempt(s), %.1fs)", domain, p.status.value, p.kind, p.source,
                 p.url, p.attempts, p.elapsed_s)


async def build_layers(state: GraphState, runtime: Runtime[RunContext]) -> dict:
    """Tool: BEFORE stripping anything: regex candidates (L0) + keyword snippets (L1),
    then L2 main-content md, L3 broad body. Token-capped, saved to debug_dir.
    Contact emails are filled here from L0 (regex is exact; an LLM can only add risk).
    Returns {'candidates','matches','layers','layer_idx':0,'savings', 'intel', ...}."""
    domain, cfg = state["domain"], state["config"]
    build = await asyncio.to_thread(build_all_layers, state.get("pages", []), domain, cfg)  # CPU work off the loop
    save_debug(build, cfg.debug_dir, domain)
    intel = (state.get("intel") or CompanyIntel()).model_copy(deep=True)
    prov: list[FieldProvenance] = []
    if not intel.contact_emails:
        intel.contact_emails = [e for e in build.candidates.emails if is_company_email(e, domain)][:10]
        if intel.contact_emails:
            prov.append(FieldProvenance(field="contact_emails", layer=0, via="regex"))
    log.info("[%s] raw HTML %d tok -> layers %s", domain, build.savings.raw_html_tokens,
             [f"L{l.level}:{l.tokens}" for l in build.layers])
    return {"candidates": build.candidates, "matches": build.matches, "layers": build.layers, "layer_idx": 0,
            "savings": build.savings, "intel": intel, "provenance": prov, "missing_fields": missing_llm_fields(intel)}


async def extract_layer(state: GraphState, runtime: Runtime[RunContext]) -> dict:
    """Tool: LLM structured extraction on layers[layer_idx] + candidates,
    asking ONLY for state['missing_fields']. Prompt tokens <= max_prompt_tokens.
    Merge fill-only into intel, record provenance + usage, bump layer_idx."""
    cfg, domain, idx = state["config"], state["domain"], state.get("layer_idx", 0)
    layer = state["layers"][idx]
    intel = state.get("intel") or CompanyIntel()
    fields = list(state.get("missing_fields") or missing_llm_fields(intel))
    messages, estimate = build_messages(domain, fields, layer, state["candidates"], cfg)   # may raise PromptTooLarge
    _save_prompt(cfg.debug_dir, domain, layer.level, messages, estimate)
    savings = (state.get("savings") or TokenSavings()).model_copy()
    savings.sent_tokens += estimate
    step = f"extract_L{layer.level}"
    update: dict = {"layer_idx": idx + 1, "savings": savings}

    if cfg.dry_run:
        update["usage"] = [UsageRecord(step=f"{step} (dry-run estimate)", model=cfg.model, prompt_tokens=estimate)]
        return update
    if runtime.context.llm is None:   # no client: one error, no pointless escalation through L2/L3
        update.update(missing_fields=[], errors=[f"{step}: LLM unavailable: {runtime.context.llm_error or 'not configured'}"])
        return update
    try:
        out, p_tok, c_tok = await call_llm(runtime.context.llm, cfg, messages, response_model_for(fields))
    except LLMCallFailed as e:
        update["usage"] = [UsageRecord(step=step, model=cfg.model, prompt_tokens=e.prompt_tokens,
                                       completion_tokens=e.completion_tokens,
                                       cost_usd=llm_cost(e.prompt_tokens, e.completion_tokens))]
        update["errors"] = [f"{step}: {e}"]
        if e.fatal:                    # bad key/model: stop escalating here and skip the LLM for other domains
            update["missing_fields"] = []
            runtime.context.llm, runtime.context.llm_error = None, str(e)
        return update
    p_tok = p_tok or estimate          # provider omitted usage: fall back to our estimate
    merged, prov, notes = merge_fill_only(intel, out, layer.level, state["candidates"], domain)
    update.update(intel=merged, provenance=prov, missing_fields=missing_llm_fields(merged),
                  usage=[UsageRecord(step=step, model=cfg.model, prompt_tokens=p_tok, completion_tokens=c_tok,
                                     cost_usd=llm_cost(p_tok, c_tok))])
    if notes:
        update["errors"] = notes
    log.info("[%s] %s asked %s -> still missing %s (%d+%d tok)", domain, step, fields,
             update["missing_fields"], p_tok, c_tok)
    return update


def make_interpreter(runtime: Runtime[RunContext], cfg: ScrapeConfig, domain: str):
    """LLM reading of Tavily results (one structured call). None if no LLM -> deterministic parsing."""
    if runtime.context.llm is None or cfg.dry_run:
        return None

    async def interpret(known, results):
        messages, estimate = build_search_messages(domain, known, results, cfg)
        _save_prompt(cfg.debug_dir, domain, "search", messages, estimate)
        try:
            out, p_tok, c_tok = await call_llm(runtime.context.llm, cfg, messages, LeadershipOut)
        except LLMCallFailed as e:
            usage = UsageRecord(step="linkedin_interpret", model=cfg.model, prompt_tokens=e.prompt_tokens,
                                completion_tokens=e.completion_tokens,
                                cost_usd=llm_cost(e.prompt_tokens, e.completion_tokens))
            return None, usage, str(e)
        p_tok = p_tok or estimate
        log.info("[%s] linkedin_interpret %d results -> %d leaders (%d+%d tok)", domain, len(results),
                 len(out.team), p_tok, c_tok)
        return out.team, UsageRecord(step="linkedin_interpret", model=cfg.model, prompt_tokens=p_tok,
                                     completion_tokens=c_tok, cost_usd=llm_cost(p_tok, c_tok)), None
    return interpret


async def linkedin_search(state: GraphState, runtime: Runtime[RunContext]) -> dict:
    """Tool: Tavily founder/profile search, read by the LLM (validated), fill-only merge."""
    client = runtime.context.search
    if client is None:
        return {"errors": ["linkedin_search skipped: TAVILY_API_KEY not set"]}
    cfg = state["config"]
    intel, prov, usages, notes = await enrich_linkedin(
        client, state.get("intel") or CompanyIntel(), state["domain"], cfg.search_max_members,
        interpret=make_interpreter(runtime, cfg, state["domain"]))
    return {"intel": intel, "provenance": prov, "usage": usages, "errors": notes}


async def finalize(state: GraphState, runtime: Runtime[RunContext]) -> dict:
    """Compute confidence = completeness * mean(layer multipliers used) - penalties;
    status success/partial/failed; build DomainResult."""
    result = build_result(state, confidence=compute_confidence(state))
    log.info("[%s] %s confidence=%.2f tokens=%d+%d llm_cost=%s search_cost=%s", result.domain, result.status,
             result.confidence, result.prompt_tokens, result.completion_tokens,
             format_cost(result.llm_cost_usd), format_cost(result.search_cost_usd))
    return {"result": result}


def _save_prompt(debug_dir: Optional[str], domain: str, level, messages: list[dict], estimate: int) -> None:
    """Exactly what the LLM sees, for inspection (debug/<domain>/prompt_L<n>.txt)."""
    if not debug_dir:
        return
    from pathlib import Path
    out = Path(debug_dir) / domain
    out.mkdir(parents=True, exist_ok=True)
    body = "\n\n".join(f"=== {m['role']} ===\n{m['content']}" for m in messages)
    (out / (f"prompt_L{level}.txt" if isinstance(level, int) else f"prompt_{level}.txt")).write_text(f"# ~{estimate} prompt tokens (tiktoken estimate)\n{body}",
                                               encoding="utf-8")


PAGE_PENALTY = {PageStatus.LOW_CONTENT: 0.05, PageStatus.BLOCKED: 0.05, PageStatus.TIMEOUT: 0.03,
                PageStatus.ERROR: 0.03}          # NOT_FOUND: guessed paths 404 by design, no penalty
VIA_MULT = {"regex": 1.0, "search": 0.8}


def compute_confidence(state: GraphState) -> float:
    """completeness (4 required fields) x mean multiplier of the sources used - page penalties,
    blended 85/15 with the LLM's self-reported confidence. Clamped to [0, 1]."""
    intel = state.get("intel") or CompanyIntel()
    filled = [f for f in REQUIRED if getattr(intel, f)]
    if not filled:
        return 0.0
    prov = state.get("provenance", [])
    mults = []
    for f in filled:
        src = next((p for p in prov if p.field == f or p.field.startswith(f + "[")), None)
        if src is None:
            mults.append(0.7)
        else:
            mults.append(VIA_MULT.get(src.via) or MULT.get(src.layer, 0.8))
    score = len(filled) / len(REQUIRED) * sum(mults) / len(mults)
    score -= min(0.3, sum(PAGE_PENALTY.get(p.status, 0) for p in state.get("pages", [])))
    if intel.llm_confidence is not None:
        score = 0.85 * score + 0.15 * intel.llm_confidence * len(filled) / len(REQUIRED)
    return round(max(0.0, min(1.0, score)), 2)


def dedupe_pages(pages: list[FetchedPage]) -> list[FetchedPage]:
    """Drop pages that redirected to an already-fetched URL (e.g. /team -> /pricing/)."""
    seen: set[str] = set()
    out = []
    for p in pages:
        key = url_key(p.final_url or p.url)
        if key in seen:
            log.info("dropping %s: redirected to already-fetched %s", p.url, p.final_url)
            continue
        seen.add(key)
        out.append(p)
    return out


# ───────────────────────── Result helpers (safe on every path) ─────────────────────────
def compute_missing(intel: CompanyIntel) -> list[str]:
    """Required fields that are still empty."""
    return [f for f in REQUIRED if not getattr(intel, f)]


def compute_status(intel: CompanyIntel) -> str:
    """success = all required fields, partial = some, failed = none."""
    missing = len(compute_missing(intel))
    if missing == 0:
        return "success"
    return "failed" if missing == len(REQUIRED) else "partial"


def build_result(state: GraphState, confidence: float, extra_errors: Optional[list[str]] = None) -> DomainResult:
    """Build a DomainResult from whatever the state holds. Never assumes a key exists."""
    intel = state.get("intel") or CompanyIntel()
    usage = state.get("usage", [])
    used = sorted({p.layer for p in state.get("provenance", [])})
    fetched = state.get("pages", [])
    pages = [{"url": p.url, "kind": p.kind, "source": p.source, "status": p.status.value,
              "http_status": p.http_status, "attempts": p.attempts, **({"error": p.error} if p.error else {})}
             for p in fetched]
    errors = list(state.get("errors", [])) + (extra_errors or [])
    if fetched and not any(p.status in OK_STATUSES for p in fetched):   # say WHY the domain failed
        first = fetched[0]
        errors.insert(0, f"no page could be fetched: {first.url} -> {first.status.value}"
                         f"{f' ({first.error})' if first.error else ''}")
    return DomainResult(
        domain=state.get("domain", "?"),
        status=compute_status(intel),
        data=intel,
        confidence=max(0.0, min(1.0, confidence)),
        provenance=state.get("provenance", []),
        pages=pages,
        sitemap=state.get("sitemap") or {},
        layers_used=used,
        usage=usage,
        prompt_tokens=sum(u.prompt_tokens for u in usage),
        completion_tokens=sum(u.completion_tokens for u in usage),
        search_credits=sum(u.search_credits for u in usage),
        llm_cost_usd=total_cost(u.cost_usd for u in usage if u.search_calls == 0),
        search_cost_usd=total_cost(u.cost_usd for u in usage if u.search_calls > 0),
        total_cost_usd=total_cost(u.cost_usd for u in usage),
        token_savings=state.get("savings") or TokenSavings(),
        errors=errors,
    )


# ───────────────────────── Node guard ─────────────────────────
def _guard(fn: NodeFn, fallback: Callable[[GraphState], dict]) -> NodeFn:
    """Wrap a node: on any exception return fallback(state) + an `errors` entry (append reducer)."""
    @functools.wraps(fn)
    async def wrapper(state: GraphState, runtime: Runtime[RunContext]) -> dict:
        try:
            return await fn(state, runtime)
        except Exception as e:
            msg = f"{fn.__name__}: {type(e).__name__}: {e}"
            update = fallback(state)
            if "result" in update:          # finalize fallback: error must land inside the result
                update["result"].errors.append(msg)
            else:
                update["errors"] = [msg]
            return update
    return wrapper


_FALLBACKS: dict[str, Callable[[GraphState], dict]] = {
    # discovery failed -> still try the bare homepage
    "discover_pages": lambda s: {"homepage": None, "page_urls": [f"https://{s.get('domain', '')}"]},
    "fetch_pages": lambda s: {"pages": []},
    "follow_links": lambda s: {},           # keep the pages we already have
    "build_layers": lambda s: {"layers": [], "layer_idx": 0},
    # ALWAYS advance, otherwise after_extract would loop on the same layer forever
    "extract_layer": lambda s: {"layer_idx": s.get("layer_idx", 0) + 1},
    "linkedin_search": lambda s: {},
    "finalize": lambda s: {"result": build_result(s, confidence=0.0)},
}


# ───────────────────────── Routers ─────────────────────────
def after_fetch(state: GraphState) -> str:
    ok = [p for p in state.get("pages", []) if p.status in OK_STATUSES]
    if not ok:
        return "finalize"                               # all pages failed -> fail soft
    cfg: ScrapeConfig = state["config"]
    kinds = {p.kind for p in ok}
    lacking = not {"team", "about", "contact"} <= kinds
    can_hop = cfg.second_hop and lacking and len(ok) < cfg.max_pages and kinds & {"about", "team"}
    return "follow_links" if can_hop else "build_layers"


def after_layers(state: GraphState) -> str:
    return "extract_layer" if state.get("layers") else "finalize"   # nothing to extract from


def after_extract(state: GraphState) -> str:
    missing = state.get("missing_fields", [])
    cfg: ScrapeConfig = state["config"]
    if missing and state.get("layer_idx", 0) < len(state.get("layers", [])):
        return "extract_layer"                          # escalate to next layer
    team = (state.get("intel") or CompanyIntel()).team
    # no founder/CEO known -> founder lookup; any member without a profile -> LinkedIn lookup
    needs_search = not has_top_leader(team) or any(not m.linkedin_url for m in team)
    if cfg.enable_linkedin_search and needs_search and not cfg.dry_run:
        return "linkedin_search"
    return "finalize"


# ───────────────────────── Build ─────────────────────────
def build_graph():
    """Compile the per-domain graph. Node functions are looked up at call time,
    so tests can monkeypatch `src.graph.<node>` before calling this."""
    g = StateGraph(GraphState, context_schema=RunContext)
    nodes: dict[str, NodeFn] = {
        "discover_pages": discover_pages, "fetch_pages": fetch_pages, "follow_links": follow_links,
        "build_layers": build_layers, "extract_layer": extract_layer,
        "linkedin_search": linkedin_search, "finalize": finalize,
    }
    for name, fn in nodes.items():
        g.add_node(name, _guard(fn, _FALLBACKS[name]))

    g.add_edge(START, "discover_pages")
    g.add_edge("discover_pages", "fetch_pages")
    g.add_conditional_edges("fetch_pages", after_fetch,
                            {"follow_links": "follow_links", "build_layers": "build_layers", "finalize": "finalize"})
    g.add_edge("follow_links", "build_layers")
    g.add_conditional_edges("build_layers", after_layers,
                            {"extract_layer": "extract_layer", "finalize": "finalize"})
    g.add_conditional_edges("extract_layer", after_extract,
                            {"extract_layer": "extract_layer",
                             "linkedin_search": "linkedin_search",
                             "finalize": "finalize"})
    g.add_edge("linkedin_search", "finalize")
    g.add_edge("finalize", END)
    return g.compile()


# ───────────────────────── Runner: one failure never kills the batch ─────────────────────────
def initial_state(domain: str, cfg: ScrapeConfig) -> GraphState:
    """Fresh state for one domain."""
    return {"domain": domain, "config": cfg, "layer_idx": 0, "homepage": None,
            "intel": CompanyIntel(), "provenance": [], "usage": [],
            "errors": [], "missing_fields": list(REQUIRED)}


async def run_domain(app, domain: str, cfg: ScrapeConfig, ctx: RunContext) -> DomainResult:
    """Run the graph for one domain; any escaped exception becomes a failed DomainResult."""
    try:
        out = await app.ainvoke(initial_state(domain, cfg), context=ctx)
        return out["result"]
    except Exception as e:  # last-resort guard (e.g. recursion limit)
        return DomainResult(domain=domain, status="failed", errors=[f"{type(e).__name__}: {e}"])


async def run_all(domains: list[str], cfg: ScrapeConfig, concurrency: int = 2,
                  ctx: Optional[RunContext] = None) -> list[DomainResult]:
    """Run all domains with bounded concurrency, sharing ONE browser.
    Pass `ctx` to inject a browser (or none, for tests); otherwise one is launched and closed here."""
    if ctx is not None:
        return await _run_with(domains, cfg, concurrency, ctx)
    ctx = RunContext()
    if not cfg.dry_run:
        try:
            ctx.llm = make_client(cfg)
        except Exception as e:     # missing key / unknown provider: crawl anyway, extraction records the error
            ctx.llm_error = f"{type(e).__name__}: {e}"
            log.error("LLM client not created: %s", ctx.llm_error)
        if cfg.enable_linkedin_search:
            ctx.search = make_tavily_client()
    async with launch_browser(headless=cfg.headless) as browser:
        ctx.browser = browser
        return await _run_with(domains, cfg, concurrency, ctx)


async def _run_with(domains: list[str], cfg: ScrapeConfig, concurrency: int,
                    ctx: RunContext) -> list[DomainResult]:
    app, sem = build_graph(), asyncio.Semaphore(concurrency)

    async def guarded(d: str) -> DomainResult:
        async with sem:
            return await run_domain(app, d, cfg, ctx)

    return list(await asyncio.gather(*(guarded(d) for d in domains)))
