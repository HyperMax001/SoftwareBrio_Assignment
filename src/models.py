"""Pydantic models + graph state for the lead-enrichment agent."""
from __future__ import annotations

import operator
from enum import Enum
from typing import Annotated, Literal, Optional, TypedDict, Union

from pydantic import BaseModel, Field, computed_field


# ───────────────────────── Config ─────────────────────────
class RetryPolicy(BaseModel):
    max_retries: int = 3
    retry_statuses: tuple[int, ...] = (408, 425, 429, 500, 502, 503, 504)
    retry_once_statuses: tuple[int, ...] = (403,)  # retry once w/ fresh context
    never_retry: tuple[int, ...] = (400, 401, 404)
    backoff_base: float = 1.5
    backoff_cap_s: float = 20.0


class RenderPolicy(BaseModel):
    waits_s: tuple[float, ...] = (1, 2, 4, 8)  # exponential
    max_total_wait_s: float = 15.0             # hard cap per page
    min_visible_chars: int = 800               # below this => "thin"
    scroll_fallback: bool = True               # scroll to end and back once


class ScrapeConfig(BaseModel):
    max_pages: int = 5                         # incl. homepage (second-hop pages count too)
    use_sitemap: bool = True                   # read sitemap.xml before the homepage
    sitemap_max_urls: int = 5000
    second_hop: bool = True                    # follow links found on fetched about/team pages
    hop_max_pages: int = 2
    page_concurrency: int = 3                  # parallel page fetches per domain
    headless: bool = True
    block_heavy_resources: bool = True         # abort images/media/fonts: faster, same text
    enable_linkedin_search: bool = True
    search_max_members: int = 5                # Tavily lookups per domain (1 credit each)
    retry: RetryPolicy = RetryPolicy()
    render: RenderPolicy = RenderPolicy()
    max_prompt_tokens: int = 6000              # hard guard in extractor
    token_safety_margin: float = 0.9           # tiktoken != Llama tokenizer: trim to 90% of budget
    model: str = "groq/openai/gpt-oss-120b"    # instructor provider string; env LLM_MODEL / --model
    llm_base_url: Optional[str] = None         # optional OpenAI-compatible endpoint (env LLM_BASE_URL)
    page_timeout_s: float = 30.0               # per navigation
    llm_max_retries: int = 2                   # instructor validation re-asks
    llm_api_retries: int = 3                   # rate limit / connection errors
    l1_budget: int = 800                       # token caps per layer
    l2_budget: int = 2500
    l2_page_cap: int = 1500
    l3_budget: int = 5000
    dry_run: bool = False                      # crawl + layers only, no LLM / search calls
    debug_dir: Optional[str] = "debug"         # saves each layer's text


# ───────────────────────── Fetching ─────────────────────────
class PageStatus(str, Enum):
    OK = "ok"
    LOW_CONTENT = "low_content"   # rendered but still thin after waits+scroll
    BLOCKED = "blocked"           # bot wall / captcha / persistent 403
    NOT_FOUND = "not_found"
    TIMEOUT = "timeout"
    ERROR = "error"


class FetchedPage(BaseModel):
    url: str
    kind: str = "other"           # home | about | team | contact | pricing | other
    source: str = "homepage"      # home | homepage | sitemap | guess | second_hop
    status: PageStatus
    http_status: Optional[int] = None
    final_url: Optional[str] = None   # after redirects (example.com -> www.example.com)
    html: str = ""                # raw; never sent to the LLM
    attempts: int = 1
    elapsed_s: float = 0.0
    error: Optional[str] = None


# ───────────────────────── Layers ─────────────────────────
class Candidates(BaseModel):
    """L0: deterministic facts pulled with regex from raw HTML."""
    emails: list[str] = []
    linkedin_urls: list[str] = []


class Snippet(BaseModel):
    category: Literal["overview", "icp", "contact", "team"]
    text: str                     # 1-2 lines, ~200 chars max
    source_url: str


class PotentialMatches(BaseModel):
    """L1 raw material: keyword-matched snippets, grouped by category."""
    snippets: list[Snippet] = []


class Layer(BaseModel):
    level: int                    # 1..3 (0 = candidates, always attached)
    name: Literal["snippets", "main_content", "broad_body"]
    text: str
    tokens: int
    confidence_mult: float        # 0.75 / 1.0 / 0.85 (tune in config)


# ───────────────────────── LLM output schema ─────────────────────────
class TeamMember(BaseModel):
    name: str
    role: Optional[str] = None
    linkedin_url: Optional[str] = None


class CompanyIntel(BaseModel):
    """What the LLM fills. Everything optional so layers can fill-only-missing."""
    overview: Optional[str] = Field(None, description="Exactly 2 sentences: what the company does")
    icp: Optional[str] = Field(None, description="Who the product is built for")
    contact_emails: list[str] = Field(default_factory=list, description="Only emails present in the provided text")
    team: list[TeamMember] = Field(default_factory=list)
    llm_confidence: Optional[float] = Field(None, ge=0.0, le=1.0)


class FieldProvenance(BaseModel):
    field: str                    # e.g. "overview", "team[0].role"
    layer: int                    # which layer filled it
    via: Literal["llm", "regex", "search", "search+llm"] = "llm"
    detail: Optional[str] = None  # e.g. matched slug, search query


# ───────────────────────── Cost ─────────────────────────
class UsageRecord(BaseModel):
    step: str                     # "extract_L1", "linkedin_search", ...
    model: Optional[str] = None   # LLM model or search provider
    prompt_tokens: int = 0        # real numbers from the API response, not tiktoken estimates
    completion_tokens: int = 0
    search_calls: int = 0         # Tavily: no tokens, billed in credits
    search_credits: int = 0
    cost_usd: Union[float, str] = 0.0   # USD from manual .env prices, or "cost not set in env (...)"


class TokenSavings(BaseModel):
    raw_html_tokens: int = 0
    sent_tokens: int = 0

    @computed_field  # serialized into output.json
    @property
    def reduction_pct(self) -> float:
        if not self.raw_html_tokens:
            return 0.0
        return round(100 * (1 - self.sent_tokens / self.raw_html_tokens), 1)


# ───────────────────────── Final output ─────────────────────────
class DomainResult(BaseModel):
    domain: str
    status: Literal["success", "partial", "failed"]
    data: CompanyIntel = CompanyIntel()
    confidence: float = 0.0
    provenance: list[FieldProvenance] = []
    pages: list[dict] = []        # [{url, kind, source, status, http_status, attempts}]
    sitemap: dict = {}            # {"files": [...], "urls": n}
    layers_used: list[int] = []
    usage: list[UsageRecord] = []
    prompt_tokens: int = 0        # totals over all steps (real API usage)
    completion_tokens: int = 0
    search_credits: int = 0
    llm_cost_usd: Union[float, str] = 0.0      # LLM steps only (LLM_PRICE_IN/OUT)
    search_cost_usd: Union[float, str] = 0.0   # Tavily only (TAVILY_USD_PER_CREDIT)
    total_cost_usd: Union[float, str] = 0.0    # both; "cost not set in env (...)" if either part is unpriced
    token_savings: TokenSavings = TokenSavings()
    errors: list[str] = []


# ───────────────────────── Graph state ─────────────────────────
class GraphState(TypedDict, total=False):
    """Per-domain graph state. Fields annotated with operator.add are APPEND-ONLY:
    nodes return only the new items, LangGraph concatenates them."""
    # inputs
    domain: str
    config: ScrapeConfig
    # fetch
    homepage: Optional[FetchedPage]   # fetched once by discover_pages, reused by fetch_pages
    page_urls: list[str]
    page_kinds: dict[str, str]        # url -> about | team | contact | pricing | other
    page_sources: dict[str, str]      # url -> homepage | sitemap | guess | second_hop
    visited: list[str]                # url_key() of every page requested or landed on: never fetched twice
    sitemap: dict                     # {"files": [...], "urls": n}
    pages: list[FetchedPage]
    # layers
    candidates: Candidates
    matches: PotentialMatches
    layers: list[Layer]           # built once, ordered L1 -> L3
    layer_idx: int                # next layer to try
    # extraction
    intel: CompanyIntel           # merged, fill-only
    provenance: Annotated[list[FieldProvenance], operator.add]
    missing_fields: list[str]
    # bookkeeping
    usage: Annotated[list[UsageRecord], operator.add]
    savings: TokenSavings
    errors: Annotated[list[str], operator.add]
    result: DomainResult
