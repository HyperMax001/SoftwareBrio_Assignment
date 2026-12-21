"""Cost from MANUAL prices only. There is no built-in price table.

Tokens and search credits are always tracked. A USD cost is computed only when the user
sets prices in .env (for the model and search depth they actually use):

    LLM_PRICE_IN=0.33            # USD per 1M prompt tokens
    LLM_PRICE_OUT=0.71           # USD per 1M completion tokens
    TAVILY_USD_PER_CREDIT=0.008  # USD per Tavily credit

Otherwise the cost field holds the text COST_NOT_SET (plus which variables are missing).
"""
from __future__ import annotations

import logging
import os
from typing import Iterable, Optional, Union

log = logging.getLogger(__name__)

COST_NOT_SET = "cost not set in env"
LLM_PRICE_VARS = ("LLM_PRICE_IN", "LLM_PRICE_OUT")
SEARCH_PRICE_VAR = "TAVILY_USD_PER_CREDIT"
TAVILY_CREDITS = {"basic": 1, "advanced": 2}   # Tavily's billing rule (credits, not prices)

Cost = Union[float, str]                        # USD, or the "not set" text

_warned: set[str] = set()


def _env_float(name: str) -> Optional[float]:
    """Parse a price variable; unset or invalid -> None (invalid warns once)."""
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
        if value < 0:
            raise ValueError
        return value
    except ValueError:
        if name not in _warned:
            _warned.add(name)
            log.warning("%s=%r is not a non-negative number; cost will be reported as not set", name, raw)
        return None


def not_set(*names: str) -> str:
    return f"{COST_NOT_SET} ({', '.join(names)})"


def llm_cost(prompt_tokens: int, completion_tokens: int) -> Cost:
    """USD for one LLM call from LLM_PRICE_IN/OUT, else the not-set text."""
    p_in, p_out = _env_float("LLM_PRICE_IN"), _env_float("LLM_PRICE_OUT")
    if p_in is None or p_out is None:      # half a price would undercount: report only what's missing
        return not_set(*(name for name, v in zip(LLM_PRICE_VARS, (p_in, p_out)) if v is None))
    return round((prompt_tokens * p_in + completion_tokens * p_out) / 1_000_000, 6)


def search_cost(calls: int, depth: str = "basic") -> tuple[int, Cost]:
    """(credits, USD or not-set text) for `calls` Tavily searches."""
    credits = calls * TAVILY_CREDITS.get(depth, 1)
    price = _env_float(SEARCH_PRICE_VAR)
    return credits, (not_set(SEARCH_PRICE_VAR) if price is None else round(credits * price, 6))


def total_cost(costs: Iterable[Cost]) -> Cost:
    """Sum of known costs; if any part is not set, the not-set text naming every missing variable."""
    costs = list(costs)
    missing = [c for c in costs if isinstance(c, str)]
    if not missing:
        return round(sum(c for c in costs if not isinstance(c, str)), 6)
    names = sorted({n.strip() for m in missing for n in m.partition("(")[2].rstrip(")").split(",") if n.strip()})
    return not_set(*names)


def format_cost(cost: Cost) -> str:
    """For the summary table."""
    return "not set" if isinstance(cost, str) else f"{cost:.5f}"
