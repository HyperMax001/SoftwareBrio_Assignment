"""Tavily search: founders when no founder/CEO is known, and LinkedIn profiles for members lacking one.

1. Search: "<company> founder CEO" (only if no founder/CEO known) + one query per member without a URL.
2. Interpret: all results go to the LLM in ONE call (with the company and the known team) to decide who
   currently leads THIS company and what their clean job title is.
3. Validate: a URL is kept only if it is a linkedin.com/in/ URL present in the results; a NEW person is kept
   only if their name appears in the results. Known members are gap-filled, never overwritten.
4. Fallback: no LLM / LLM failure -> deterministic parsing of the same results (parse_person & co).
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import unicodedata
from typing import Any, Awaitable, Callable, Optional

from .cost import search_cost
from .layers import LINKEDIN_RE, ROLE_RE, normalize_linkedin
from .models import CompanyIntel, FieldProvenance, TeamMember, UsageRecord

log = logging.getLogger(__name__)
SEARCH_DEPTH = "basic"
TITLE_SPLIT_RE = re.compile(r"\s+[-–—|]\s+")
TOP_LEADER_RE = re.compile(r"\b(co-?founder|founder|ceo|chief executive)\b", re.I)


def has_top_leader(team: list[TeamMember]) -> bool:
    """Key leadership must include a founder or CEO; a team of only e.g. legal contacts is not enough."""
    return any(m.role and TOP_LEADER_RE.search(m.role) for m in team)


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


def company_terms(domain: str) -> list[str]:
    """'example.ai' -> ['example'] ; used to check that a result is about this company."""
    stem = domain.split(".")[0].lower()
    return [stem]


def name_matches(name: str, text: str) -> bool:
    """First and last name tokens both appear in text (accent/case-insensitive)."""
    toks = [t for t in re.findall(r"[a-z]+", _fold(name)) if len(t) > 1]
    folded = _fold(text)
    return len(toks) >= 2 and toks[0] in folded and toks[-1] in folded


def _profile_url(result: dict) -> Optional[str]:
    m = LINKEDIN_RE.search(result.get("url") or "")
    return normalize_linkedin(m.group(1), m.group(2)) if m and m.group(1).lower() == "in" else None


def best_profile(results: list[dict], name: str, terms: list[str]) -> Optional[str]:
    """First /in/ result whose title names the person and whose title/content mentions the company."""
    for r in results:
        url = _profile_url(r)
        blob = f"{r.get('title', '')} {r.get('content', '')}"
        if url and name_matches(name, r.get("title", "")) and any(t in _fold(blob) for t in terms):
            return url
    return None


CONTENT_NAME_RE = re.compile(r"^\s*#\s*([^#\n]{3,60}?)\s*(?=##|Headline:|\n|$)")
CONTENT_ROLE_RES = (re.compile(r"Headline:\s*([^#\n]{3,120}?)(?:\.\s|\s+Current role:|\s*##|\n|$)"),
                    re.compile(r"Experience\s*-\s*([^()#\n]{3,120}?)\s*\("),
                    re.compile(r"Current role:\s*([^.#\n]{3,100})"))
LEADERSHIP_RE = re.compile(r"##\s*Leadership\s*(.*?)(?:##|$)", re.S | re.I)


def _valid_name(name: str) -> bool:
    return bool(re.fullmatch(r"[^\d@|#:/]{3,60}", name)) and 2 <= len(name.split()) <= 4


def parse_person(result: dict, terms: list[str]) -> Optional[TeamMember]:
    """A LinkedIn PROFILE result -> TeamMember, only if it shows a leadership role AT this company.

    Handles both result shapes: title 'Name - Co-founder & CTO - Vapi | LinkedIn', and
    title = bare URL with content '# Name Headline: CEO @ supabase.com' / '## Experience - Founder, CEO at Vapi ('."""
    url = _profile_url(result)
    if not url:
        return None
    title = re.sub(r"\s*\|\s*LinkedIn.*$", "", result.get("title", ""), flags=re.I).strip()
    content = result.get("content", "")
    if title and not title.lower().startswith("http"):
        parts = TITLE_SPLIT_RE.split(title)
        name, roles = parts[0].strip(), parts[1:]
    else:
        m = CONTENT_NAME_RE.match(content)
        name, roles = (m.group(1).strip() if m else ""), []
    roles += [m.group(1).strip() for rx in CONTENT_ROLE_RES for m in [rx.search(content)] if m]
    # must name THIS company in its title/headline (guards against namesakes) and hold a leadership role
    if not _valid_name(name) or not any(t in _fold(" ".join(roles)) for t in terms):
        return None
    role = next((r for r in roles if ROLE_RE.search(r)), None)
    if role is None:
        return None
    return TeamMember(name=name, role=role[:80].strip(" .,-"), linkedin_url=url)


def parse_company_leadership(result: dict, terms: list[str]) -> list[TeamMember]:
    """The company's own LinkedIn page lists '## Leadership - Name, Role - Name, Role ...'. No URLs there."""
    m = LINKEDIN_RE.search(result.get("url") or "")
    if not m or m.group(1).lower() != "company" or not any(t in m.group(2).lower() for t in terms):
        return []
    block = LEADERSHIP_RE.search(result.get("content", ""))
    out: list[TeamMember] = []
    for item in re.split(r"\s+-\s+|\n-\s*", block.group(1) if block else ""):
        name, _, role = item.strip(" -").partition(", ")
        if _valid_name(name) and ROLE_RE.search(role or "") or (role and "chief" in role.lower() and _valid_name(name)):
            out.append(TeamMember(name=name.strip(), role=role.strip()[:80]))
    return out


async def _search(client: Any, query: str) -> list[dict]:
    resp = await client.search(query, search_depth=SEARCH_DEPTH, max_results=5, include_domains=["linkedin.com"])
    return resp.get("results", []) if isinstance(resp, dict) else []


def make_tavily_client() -> Optional[Any]:
    key = os.getenv("TAVILY_API_KEY")
    if not key:
        return None
    from tavily import AsyncTavilyClient
    return AsyncTavilyClient(api_key=key)


# interpret(known_team, results) -> (leaders or None on failure, usage record or None, error note or None)
Interpret = Callable[[list[TeamMember], list[dict]], Awaitable[tuple[Optional[list[Any]], Optional[UsageRecord],
                                                                       Optional[str]]]]


def unique_results(batches: list[tuple[str, list[dict]]]) -> list[dict]:
    """All results once (by URL), each tagged with the query that found it."""
    seen: set[str] = set()
    out: list[dict] = []
    for query, results in batches:
        for r in results:
            url = (r.get("url") or "").rstrip("/").lower()
            if url and url not in seen:
                seen.add(url)
                out.append({**r, "_query": query})
    return out


def validate_leaders(raw: list[Any], results: list[dict], known: list[TeamMember]) -> list[tuple[TeamMember, str]]:
    """LLM output -> (TeamMember, query) pairs that are grounded in the results."""
    from .extract import clean_text
    profiles = {u: r["_query"] for r in results if (u := _profile_url(r))}
    blob = " ".join(f"{r.get('title', '')} {r.get('content', '')} {r.get('url', '')}" for r in results)
    out: list[tuple[TeamMember, str]] = []
    for item in raw:
        name = clean_text(getattr(item, "name", "") or "")
        if not _valid_name(name):
            continue
        is_known = any(name_matches(m.name, name) for m in known)
        if not is_known and not name_matches(name, blob):
            continue                                     # not in the results: hallucinated
        url = None
        m = LINKEDIN_RE.search(getattr(item, "linkedin_url", None) or "")
        if m and m.group(1).lower() == "in":
            candidate = normalize_linkedin(m.group(1), m.group(2))
            url = candidate if candidate in profiles else None
        role = clean_text(item.role)[:80] if getattr(item, "role", None) else None
        query = profiles.get(url) if url else next(iter(profiles.values()), results[0]["_query"] if results else "")
        out.append((TeamMember(name=name, role=role, linkedin_url=url), query or ""))
    return out


def parse_deterministic(batches: list[tuple[str, list[dict]]], terms: list[str],
                        known: list[TeamMember]) -> list[tuple[TeamMember, str]]:
    """Fallback without an LLM: company-page Leadership list, profile titles/headlines, name-matched URLs."""
    found: list[tuple[TeamMember, str]] = []
    for query, results in batches:
        for r in results:
            found += [(p, query) for p in parse_company_leadership(r, terms)]
        for r in results:
            person = parse_person(r, terms)
            if not person:
                continue
            match = next((f for f, _ in found if name_matches(f.name, person.name)), None)
            if match and not match.linkedin_url:
                match.linkedin_url = person.linkedin_url
            elif not match:
                found.append((person, query))
    for m in known:                                      # per-member queries: URL by name match
        if m.linkedin_url:
            continue
        for query, results in batches:
            url = best_profile(results, m.name, terms)
            if url:
                found.append((TeamMember(name=m.name, linkedin_url=url), query))
                break
    return found


def merge_leaders(merged: CompanyIntel, people: list[tuple[TeamMember, str]], max_members: int,
                  via: str) -> list[FieldProvenance]:
    """Fill-only: known members get missing role/URL; new people are appended up to max_members."""
    prov: list[FieldProvenance] = []
    base = len(merged.team)
    for person, query in people:
        idx = next((i for i, m in enumerate(merged.team) if name_matches(m.name, person.name)), None)
        if idx is None:
            if len(merged.team) - base >= max_members:
                continue
            merged.team.append(TeamMember(name=person.name))
            idx = len(merged.team) - 1
            prov.append(FieldProvenance(field=f"team[{idx}]", layer=0, via=via, detail=query))
        member = merged.team[idx]
        if not member.role and person.role:
            member.role = person.role
            if idx < base:
                prov.append(FieldProvenance(field=f"team[{idx}].role", layer=0, via=via, detail=query))
        if not member.linkedin_url and person.linkedin_url:
            member.linkedin_url = person.linkedin_url
            prov.append(FieldProvenance(field=f"team[{idx}].linkedin_url", layer=0, via=via, detail=query))
    return prov


async def enrich_linkedin(client: Any, intel: CompanyIntel, domain: str, max_members: int,
                          interpret: Optional[Interpret] = None,
                          ) -> tuple[CompanyIntel, list[FieldProvenance], list[UsageRecord], list[str]]:
    """Search, interpret (LLM, validated) or parse (fallback), then fill-only merge. Never raises."""
    merged = intel.model_copy(deep=True)
    terms, notes, calls = company_terms(domain), [], 0
    batches: list[tuple[str, list[dict]]] = []

    queries = []
    if not has_top_leader(merged.team):
        queries.append(f"{terms[0]} founder CEO")
    queries += [f'"{m.name}" {terms[0]} LinkedIn' for m in merged.team if not m.linkedin_url][:max_members]
    outcomes = await asyncio.gather(*(_search(client, q) for q in queries), return_exceptions=True)
    calls += len(queries)
    for q, res in zip(queries, outcomes):
        if isinstance(res, BaseException):
            notes.append(f"search failed for {q!r}: {type(res).__name__}: {res}")
        else:
            batches.append((q, res))

    credits, cost = search_cost(calls, SEARCH_DEPTH)
    usages = [UsageRecord(step="linkedin_search", model="tavily", search_calls=calls,
                          search_credits=credits, cost_usd=cost)]
    results = unique_results(batches)
    if not results:
        return merged, [], usages, notes

    people: Optional[list[tuple[TeamMember, str]]] = None
    if interpret is not None:
        raw, usage, error = await interpret(merged.team, results)
        if usage:
            usages.append(usage)
        if error:
            notes.append(f"search interpretation failed, using deterministic parsing: {error}")
        if raw is not None:
            people, via = validate_leaders(raw, results, merged.team), "search+llm"
    if people is None:
        people, via = parse_deterministic(batches, terms, merged.team), "search"
    prov = merge_leaders(merged, people, max_members, via)
    return merged, prov, usages, notes
