"""Prompt guard, fill-only merge, LinkedIn verification, LLM error handling (mocked client)."""
from types import SimpleNamespace

import pytest

from src.extract import (LLMCallFailed, PromptTooLarge, TeamMemberOut, build_messages, call_llm, first_n_sentences,
                         link_by_slug, merge_fill_only, missing_llm_fields, response_model_for)
from src.layers import count_tokens
from src.models import Candidates, CompanyIntel, Layer, ScrapeConfig, TeamMember

CANDS = Candidates(emails=["hi@acme.dev"], linkedin_urls=["https://www.linkedin.com/in/ada-lovelace-123",
                                                          "https://www.linkedin.com/company/acme"])


def _layer(text: str, level: int = 2) -> Layer:
    return Layer(level=level, name="main_content", text=text, tokens=count_tokens(text), confidence_mult=1.0)


def test_prompt_trimmed_under_budget_and_no_html():
    cfg = ScrapeConfig(max_prompt_tokens=1500)
    msgs, est = build_messages("acme.dev", ["overview"], _layer("word " * 20000), CANDS, cfg)
    assert est <= cfg.max_prompt_tokens
    user = msgs[1]["content"]
    assert "Return only these fields: overview" in user
    assert "https://www.linkedin.com/in/ada-lovelace-123" in user
    assert "/company/acme" not in user                           # only person URLs are offered


def test_prompt_guard_raises_when_overhead_alone_too_big():
    with pytest.raises(PromptTooLarge):
        build_messages("acme.dev", ["overview"], _layer("x"), CANDS, ScrapeConfig(max_prompt_tokens=100))


def test_response_model_only_missing_fields():
    fields = set(response_model_for(["icp"]).model_fields)
    assert fields == {"icp", "llm_confidence"}


def test_merge_is_fill_only_with_provenance():
    intel = CompanyIntel(overview="Existing one. Existing two.")
    out = SimpleNamespace(overview="New. Other.", icp="Developers", team=[], llm_confidence=0.8)
    merged, prov, _ = merge_fill_only(intel, out, level=2, candidates=CANDS, domain="acme.dev")
    assert merged.overview == "Existing one. Existing two."      # never overwritten
    assert merged.icp == "Developers"
    assert [(p.field, p.layer) for p in prov] == [("icp", 2)]


def test_merge_rejects_unverified_linkedin_and_slug_links():
    out = SimpleNamespace(overview=None, icp=None, llm_confidence=None, team=[
        TeamMemberOut(name="Grace Hopper", role="CEO", linkedin_url="https://linkedin.com/in/made-up"),
        TeamMemberOut(name="Ada Lovelace", role="CTO", linkedin_url=None),
        TeamMemberOut(name="Ada Lovelace", role="dup", linkedin_url=None)])
    merged, prov, notes = merge_fill_only(CompanyIntel(), out, 1, CANDS, "acme.dev")
    assert [m.name for m in merged.team] == ["Grace Hopper", "Ada Lovelace"]   # deduped
    assert merged.team[0].linkedin_url is None and "made-up" in notes[0]       # hallucination dropped
    assert merged.team[1].linkedin_url == "https://www.linkedin.com/in/ada-lovelace-123"  # slug match
    assert any(p.field == "team[1].linkedin_url" and p.via == "regex" for p in prov)


def test_link_by_slug_needs_first_and_last_name():
    team = [TeamMember(name="Ada"), TeamMember(name="Ada Byron")]
    assert link_by_slug(team, CANDS) == []


def test_first_n_sentences():
    assert first_n_sentences("One thing. Two things. Three things.") == "One thing. Two things."
    assert first_n_sentences("Just one sentence.") == "Just one sentence."


def test_missing_llm_fields_ignores_emails():
    assert missing_llm_fields(CompanyIntel(contact_emails=[])) == ["overview", "icp", "team"]


class _Client:
    """Fake instructor client: raises the queued errors, then returns a result."""
    def __init__(self, errors, result=None):
        self.errors, self.result, self.calls = list(errors), result, 0

    async def create_with_completion(self, **kwargs):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return self.result, SimpleNamespace(usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20))


class _APIError(Exception):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.status_code = status


def _wrapped(status):
    """Mimic Instructor: provider error as __cause__ of its retry exception."""
    outer = Exception("Max retries exceeded")
    outer.__cause__ = _APIError(status)
    outer.total_usage = SimpleNamespace(prompt_tokens=0, completion_tokens=0)
    return outer


async def test_call_llm_retries_rate_limit_then_succeeds(monkeypatch):
    monkeypatch.setattr("src.extract.asyncio.sleep", _no_sleep)
    model = response_model_for(["icp"])(icp="Developers")
    client = _Client([_wrapped(429)], model)
    out, p, c = await call_llm(client, ScrapeConfig(), [], type(model))
    assert out.icp == "Developers" and (p, c) == (100, 20) and client.calls == 2


async def test_call_llm_auth_error_is_fatal_no_retry():
    client = _Client([_wrapped(401)])
    with pytest.raises(LLMCallFailed) as ei:
        await call_llm(client, ScrapeConfig(), [], response_model_for(["icp"]))
    assert ei.value.fatal and client.calls == 1


async def test_call_llm_validation_failure_keeps_usage():
    err = Exception("validation")
    err.total_usage = SimpleNamespace(prompt_tokens=300, completion_tokens=50)
    with pytest.raises(LLMCallFailed) as ei:
        await call_llm(_Client([err]), ScrapeConfig(), [], response_model_for(["icp"]))
    assert not ei.value.fatal and (ei.value.prompt_tokens, ei.value.completion_tokens) == (300, 50)


async def _no_sleep(_):
    return None


async def test_call_llm_tool_use_failed_400_is_retried_not_fatal(monkeypatch):
    """Groq 400 'model did not call a tool' is a one-off output glitch: retry, never disable the LLM."""
    monkeypatch.setattr("src.extract.asyncio.sleep", _no_sleep)
    glitch = _wrapped(400)
    glitch.__cause__ = _APIError(400)
    glitch.__cause__.args = ("Error code: 400 - {'error': {'message': 'Tool choice is required, but model did not "
                             "call a tool', 'code': 'tool_use_failed'}}",)
    model = response_model_for(["icp"])(icp="Developers")
    client = _Client([glitch], model)
    out, _, _ = await call_llm(client, ScrapeConfig(), [], type(model))
    assert out.icp == "Developers" and client.calls == 2


async def test_call_llm_plain_400_is_still_fatal():
    client = _Client([_wrapped(400)])
    with pytest.raises(LLMCallFailed) as ei:
        await call_llm(client, ScrapeConfig(), [], response_model_for(["icp"]))
    assert ei.value.fatal and client.calls == 1
