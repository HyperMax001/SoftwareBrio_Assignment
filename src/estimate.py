"""Pre-run cost estimate (`--estimate`): crawl + build layers for real (free), call no LLM and no search API.

Prompt tokens per layer are MEASURED from the actual prompts a real run would send (tiktoken).
What is not knowable before calling the LLM is given as a range:

  min  = L1 only answers everything; no search needed (founder already on the site)
  max  = escalates through every layer, + founder query + one profile query per member, + the search-interpret
         call at its prompt cap
Completion tokens can't be measured beforehand: `completion_per_call` per LLM call is assumed.
Cost uses the manual .env prices (see cost.py); unset -> "not set".
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .cost import Cost, format_cost, llm_cost, search_cost, total_cost
from .extract import SCHEMA_OVERHEAD_TOKENS, SEARCH_RESULT_TOKENS, SEARCH_SYSTEM_PROMPT
from .layers import count_tokens
from .models import DomainResult, ScrapeConfig

DEFAULT_COMPLETION_PER_CALL = 600     # gpt-oss-120b used ~150-800 per call in real runs (reasoning included)
RESULTS_PER_QUERY = 5                 # search.py asks Tavily for max_results=5
_STEP_RE = re.compile(r"^extract_L(\d+) \(dry-run estimate\)$")


@dataclass
class Bound:
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    search_credits: int = 0
    llm_cost: Cost = 0.0
    search_cost: Cost = 0.0

    @property
    def cost(self) -> Cost:
        return total_cost([self.llm_cost, self.search_cost])


@dataclass
class DomainEstimate:
    domain: str
    status: str
    pages_ok: int
    pages_total: int
    layer_tokens: dict[int, int] = field(default_factory=dict)
    low: Bound = field(default_factory=Bound)
    high: Bound = field(default_factory=Bound)


def interpret_prompt_cap(cfg: ScrapeConfig) -> int:
    """Largest prompt the search-interpret call can send: all results at full length, within the token cap."""
    queries = 1 + cfg.search_max_members
    full = (count_tokens(SEARCH_SYSTEM_PROMPT) + SCHEMA_OVERHEAD_TOKENS + 200
            + queries * RESULTS_PER_QUERY * (SEARCH_RESULT_TOKENS + 40))
    return min(full, int(cfg.max_prompt_tokens * cfg.token_safety_margin))


def _bound(calls: int, prompt: int, completion_per_call: int, credits: int) -> Bound:
    completion = calls * completion_per_call
    return Bound(calls, prompt, completion, credits,
                 llm_cost(prompt, completion) if calls else 0.0,
                 search_cost(credits)[1] if credits else 0.0)


def estimate_domain(r: DomainResult, cfg: ScrapeConfig,
                    completion_per_call: int = DEFAULT_COMPLETION_PER_CALL) -> DomainEstimate:
    """Turn a dry-run DomainResult (measured per-layer prompt tokens) into a min-max estimate."""
    layers = {int(m.group(1)): u.prompt_tokens for u in r.usage if (m := _STEP_RE.match(u.step))}
    est = DomainEstimate(domain=r.domain, status=r.status, layer_tokens=dict(sorted(layers.items())),
                         pages_ok=sum(p["status"] in ("ok", "low_content") for p in r.pages),
                         pages_total=len(r.pages))
    if not layers:                     # crawl failed / nothing to send: a real run makes no paid calls either
        return est
    first = layers[min(layers)]
    est.low = _bound(1, first, completion_per_call, 0)
    calls, prompt, credits = len(layers), sum(layers.values()), 0
    if cfg.enable_linkedin_search:
        credits = 1 + cfg.search_max_members
        calls += 1
        prompt += interpret_prompt_cap(cfg)
    est.high = _bound(calls, prompt, completion_per_call, credits)
    return est


def _rng(lo, hi, fmt=lambda v: f"{v:,}") -> str:
    a, b = fmt(lo), fmt(hi)
    return a if a == b else f"{a} - {b}"


def estimate_table(ests: list[DomainEstimate], cfg: ScrapeConfig, completion_per_call: int,
                   search_key_set: bool) -> str:
    head = (f"{'domain':<24}{'pages':>7}  {'prompt tok by layer':<26}{'LLM calls':>10}{'LLM in':>18}"
            f"{'LLM out':>16}{'credits':>9}{'LLM $':>22}{'search $':>20}")
    lines = [head, "-" * len(head)]
    for e in ests:
        by_layer = " ".join(f"L{k}:{v:,}" for k, v in e.layer_tokens.items()) or f"- ({e.status})"
        lines.append(f"{e.domain:<24}{e.pages_ok:>3}/{e.pages_total:<3}  {by_layer:<26}"
                     f"{_rng(e.low.llm_calls, e.high.llm_calls):>10}"
                     f"{_rng(e.low.prompt_tokens, e.high.prompt_tokens):>18}"
                     f"{_rng(e.low.completion_tokens, e.high.completion_tokens):>16}"
                     f"{_rng(e.low.search_credits, e.high.search_credits):>9}"
                     f"{_rng(e.low.llm_cost, e.high.llm_cost, format_cost):>22}"
                     f"{_rng(e.low.search_cost, e.high.search_cost, format_cost):>20}")
    lines.append("-" * len(head))
    lo_llm, hi_llm = total_cost(e.low.llm_cost for e in ests), total_cost(e.high.llm_cost for e in ests)
    lo_s, hi_s = total_cost(e.low.search_cost for e in ests), total_cost(e.high.search_cost for e in ests)
    lo_cost, hi_cost = total_cost([lo_llm, lo_s]), total_cost([hi_llm, hi_s])
    s = lambda attr, side: sum(getattr(getattr(e, side), attr) for e in ests)   # noqa: E731
    lines.append(f"{'TOTAL':<24}{'':>7}  {'':<26}{_rng(s('llm_calls', 'low'), s('llm_calls', 'high')):>10}"
                 f"{_rng(s('prompt_tokens', 'low'), s('prompt_tokens', 'high')):>18}"
                 f"{_rng(s('completion_tokens', 'low'), s('completion_tokens', 'high')):>16}"
                 f"{_rng(s('search_credits', 'low'), s('search_credits', 'high')):>9}"
                 f"{_rng(lo_llm, hi_llm, format_cost):>22}{_rng(lo_s, hi_s, format_cost):>20}")
    lines.append(f"{'TOTAL COST $':<24}{_rng(lo_cost, hi_cost, format_cost):>{len(head) - 24}}")
    notes = [
        "ESTIMATE ONLY - no LLM or search API was called; output.json was not written.",
        f"model: {cfg.model}. Prompt tokens are measured (tiktoken) from the real prompts; "
        f"LLM out assumes {completion_per_call} tokens per call (--est-completion).",
        "min = L1 answers everything, no search. max = every layer + founder/profile searches "
        f"(1 + {cfg.search_max_members} credits) + the search-interpret call at its prompt cap.",
        "Not included: validation re-asks and retries after errors (rare; each repeats one call).",
    ]
    if not cfg.enable_linkedin_search:
        notes.append("search disabled (--no-linkedin-search): 0 credits.")
    elif not search_key_set:
        notes.append("TAVILY_API_KEY is not set: a real run would skip search, so the max overstates it.")
    for cost in (lo_cost, hi_cost):
        if isinstance(cost, str):
            notes.append(f"cost: {cost} - set prices in .env to see USD.")
            break
    return "\n".join(lines + [""] + notes)
