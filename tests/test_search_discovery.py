"""Tavily result parsing (no network), URL discovery ranking, cost math, confidence."""
from src.cost import COST_NOT_SET, llm_cost, search_cost, total_cost
from src.discovery import Pick, classify_url, extract_links, normalize_domain, select_pages
from src.graph import compute_confidence
from src.models import CompanyIntel, FetchedPage, FieldProvenance, PageStatus, TeamMember
from src.models import UsageRecord
from src.search import best_profile, enrich_linkedin, name_matches, parse_company_leadership, parse_person


# ───────── search ─────────
def test_name_matches_accents_and_case():
    assert name_matches("José Valim", "Jose VALIM - Founder - Dashbit | LinkedIn")
    assert not name_matches("Ada Lovelace", "Ada Smith - CTO")


def test_best_profile_requires_person_url_name_and_company():
    results = [
        {"url": "https://www.linkedin.com/company/vapi-ai", "title": "Vapi | LinkedIn", "content": ""},
        {"url": "https://www.linkedin.com/in/someone", "title": "Jordan Dearsley - Other Co", "content": "acme"},
        {"url": "https://uk.linkedin.com/in/jordan-d/?x=1", "title": "Jordan Dearsley - CEO", "content": "Vapi"},
    ]
    assert best_profile(results, "Jordan Dearsley", ["vapi"]) == "https://www.linkedin.com/in/jordan-d"


def test_parse_person_from_title():
    r = {"url": "https://www.linkedin.com/in/nikhil", "title": "Nikhil Gupta - Co-founder & CTO - Vapi | LinkedIn",
         "content": "Building voice AI"}
    m = parse_person(r, ["vapi"])
    assert m == TeamMember(name="Nikhil Gupta", role="Co-founder & CTO", linkedin_url="https://www.linkedin.com/in/nikhil")
    assert parse_person({**r, "title": "Nikhil Gupta - Engineer - Vapi"}, ["vapi"]) is None   # not a leader
    assert parse_person(r, ["postman"]) is None                                            # other company


class _Tavily:
    def __init__(self, responses):
        self.responses, self.queries = responses, []

    async def search(self, query, **kw):
        self.queries.append(query)
        return {"results": self.responses.get(query, [])}


async def test_enrich_founder_discovery_then_fill_only():
    client = _Tavily({"vapi founder CEO": [
        {"url": "https://www.linkedin.com/in/jordan", "title": "Jordan Dearsley - Co-Founder & CEO - Vapi | LinkedIn",
         "content": ""}]})
    intel, prov, usage, notes = await enrich_linkedin(client, CompanyIntel(), "vapi.ai", max_members=5)
    assert intel.team[0].name == "Jordan Dearsley" and intel.team[0].linkedin_url.endswith("/in/jordan")
    assert {p.via for p in prov} == {"search"}
    assert usage[0].search_calls == 1 and usage[0].search_credits == 1 and usage[0].prompt_tokens == 0


async def test_enrich_never_overwrites_existing_urls():
    team = [TeamMember(name="Ada Lovelace", role="Founder", linkedin_url="https://www.linkedin.com/in/keep")]
    client = _Tavily({})
    intel, _, usage, _ = await enrich_linkedin(client, CompanyIntel(team=team), "acme.dev", 5)
    assert intel.team[0].linkedin_url.endswith("/keep") and usage[0].search_calls == 0 and client.queries == []


# ───────── discovery ─────────
def test_normalize_domain():
    assert normalize_domain("https://www.Supabase.com/pricing") == "supabase.com"
    assert normalize_domain("vapi.ai") == "vapi.ai"


def test_classify_url_last_segment_wins():
    assert classify_url("https://x.com/company/careers")[0] == "careers"
    assert classify_url("https://x.com/company/about-postman")[0] == "about"
    assert classify_url("https://x.com/solutions/partner-api-management")[0] == "other"
    assert classify_url("https://x.com/")[0] == "home"


def test_extract_links_filters_and_select_pages_diversifies():
    html = """<a href="/about">About</a><a href="/about#team">x</a><a href="mailto:a@b.c">m</a>
      <a href="/contact-us">Contact</a><a href="/contact/sales">Sales</a><a href="/pricing?ref=nav">Pricing</a>
      <a href="https://docs.x.com/guide">Docs</a><a href="/blog/post">Blog</a><a href="/brochure.pdf">pdf</a>
      <a href="/de/about">de</a><a href="https://other.com/team">ext</a>"""
    links = extract_links(html, "https://x.com/", "x.com")
    assert set(links) == {"x.com/about", "x.com/contact-us", "x.com/contact/sales", "x.com/pricing"}
    picks = select_pages(links, max_pages=5, base_url="https://x.com/")
    kinds = [p.kind for p in picks]
    assert len(picks) == 4 and kinds.count("contact") == 1                # diversity before runners-up
    assert Pick("https://x.com/team", "team", "guess") in picks          # guessed path for missing kind


# ───────── cost + confidence ─────────
def test_cost_only_from_manual_env_prices(monkeypatch):
    for var in ("LLM_PRICE_IN", "LLM_PRICE_OUT", "TAVILY_USD_PER_CREDIT"):
        monkeypatch.delenv(var, raising=False)
    assert llm_cost(1000, 1000) == f"{COST_NOT_SET} (LLM_PRICE_IN, LLM_PRICE_OUT)"
    assert search_cost(3) == (3, f"{COST_NOT_SET} (TAVILY_USD_PER_CREDIT)")      # credits still counted
    monkeypatch.setenv("LLM_PRICE_IN", "0.33")
    monkeypatch.setenv("LLM_PRICE_OUT", "0.71")
    monkeypatch.setenv("TAVILY_USD_PER_CREDIT", "0.008")
    assert llm_cost(1_000_000, 1_000_000) == 1.04
    assert search_cost(3) == (3, 0.024)
    monkeypatch.setenv("LLM_PRICE_IN", "abc")                                     # invalid -> not set
    assert llm_cost(1, 1) == f"{COST_NOT_SET} (LLM_PRICE_IN)"
    monkeypatch.setenv("LLM_PRICE_IN", "0.33")
    monkeypatch.delenv("LLM_PRICE_OUT")                                           # only one price set
    assert llm_cost(1, 1) == f"{COST_NOT_SET} (LLM_PRICE_OUT)"


def test_total_cost_names_every_missing_variable():
    assert total_cost([0.5, 0.25]) == 0.75
    assert total_cost([0.5, f"{COST_NOT_SET} (TAVILY_USD_PER_CREDIT)",
                       f"{COST_NOT_SET} (LLM_PRICE_IN, LLM_PRICE_OUT)"]) == \
        f"{COST_NOT_SET} (LLM_PRICE_IN, LLM_PRICE_OUT, TAVILY_USD_PER_CREDIT)"


def _state(intel, prov, pages=()):
    return {"intel": intel, "provenance": prov, "pages": list(pages)}


def test_confidence_complete_vs_partial_and_penalties():
    full = CompanyIntel(overview="a", icp="b", contact_emails=["x@y.z"], team=[TeamMember(name="n m")])
    prov = [FieldProvenance(field="overview", layer=2), FieldProvenance(field="icp", layer=2),
            FieldProvenance(field="contact_emails", layer=0, via="regex"), FieldProvenance(field="team[0]", layer=2)]
    assert compute_confidence(_state(full, prov)) == 1.0
    half = CompanyIntel(overview="a", contact_emails=["x@y.z"])
    assert compute_confidence(_state(half, prov[:1] + prov[2:3])) == 0.5
    blocked = [FetchedPage(url="u", status=PageStatus.BLOCKED)] * 2
    assert compute_confidence(_state(full, prov, blocked)) == 0.9
    assert compute_confidence(_state(CompanyIntel(), [])) == 0.0


# ───────── real Tavily result shapes (captured 2026-12) ─────────
PROFILE_HEADLINE = {"url": "https://www.linkedin.com/in/paulcopplestone", "title": "https://www.linkedin.com/in/paulcopplestone",
                    "content": "# Paul Copplestone Headline: CEO @ supabase.com. Go to supabase.com/careers for employment. Current role: CEO"}
PROFILE_EXPERIENCE = {"url": "https://www.linkedin.com/in/jordandearsley", "title": "https://www.linkedin.com/in/jordandearsley",
                      "content": "# Jordan D ## Experience - Founder, CEO at Vapi (Aug 2023 to present) - Founder, CEO at Superpowered"}
COMPANY_PAGE = {"url": "https://www.linkedin.com/company/supabase", "title": "https://www.linkedin.com/company/supabase",
                "content": "# Supabase ## Leadership - Paul Copplestone, CEO & Co-Founder - Scott Buxton, Chief Financial Officer"
                           " - Some Engineer, Software Engineer ## About"}
POST = {"url": "https://www.linkedin.com/posts/x_activity-1", "title": "Supabase founded by Paul Copplestone", "content": ""}


def test_parse_person_from_profile_content_shapes():
    assert parse_person(PROFILE_HEADLINE, ["supabase"]) == TeamMember(
        name="Paul Copplestone", role="CEO @ supabase.com", linkedin_url="https://www.linkedin.com/in/paulcopplestone")
    m = parse_person(PROFILE_EXPERIENCE, ["vapi"])
    assert m.name == "Jordan D" and m.role == "Founder, CEO at Vapi"
    assert parse_person(PROFILE_EXPERIENCE, ["supabase"]) is None       # leads another company
    assert parse_person(POST, ["supabase"]) is None                      # posts are not profiles


def test_parse_company_leadership_list():
    people = parse_company_leadership(COMPANY_PAGE, ["supabase"])
    assert [(p.name, p.role) for p in people] == [("Paul Copplestone", "CEO & Co-Founder"),
                                                  ("Scott Buxton", "Chief Financial Officer")]
    assert parse_company_leadership(COMPANY_PAGE, ["vapi"]) == []         # someone else's page


async def test_founder_discovery_fallback_merges_company_page_and_profiles():
    """No LLM -> deterministic parsing of the same results, single search round."""
    client = _Tavily({"supabase founder CEO": [POST, COMPANY_PAGE, PROFILE_HEADLINE]})
    intel, prov, usage, _ = await enrich_linkedin(client, CompanyIntel(), "supabase.com", max_members=5)
    assert [m.name for m in intel.team] == ["Paul Copplestone", "Scott Buxton"]
    assert intel.team[0].linkedin_url == "https://www.linkedin.com/in/paulcopplestone"   # merged from profile
    assert client.queries == ["supabase founder CEO"] and usage[0].search_calls == 1
    assert {p.via for p in prov} == {"search"}


# ───────── LLM interpretation of search results ─────────
class _Out:                                   # what the LLM returns per person (TeamMemberOut-like)
    def __init__(self, name, role=None, linkedin_url=None):
        self.name, self.role, self.linkedin_url = name, role, linkedin_url


def _interpreter(people, seen):
    async def interpret(known, results):
        seen.append((known, results))
        return people, UsageRecord(step="linkedin_interpret", prompt_tokens=900, completion_tokens=120), None
    return interpret


async def test_llm_interpretation_is_used_and_validated():
    client = _Tavily({"supabase founder CEO": [POST, COMPANY_PAGE, PROFILE_HEADLINE]})
    seen: list = []
    llm_people = [
        _Out("Paul Copplestone", "CEO & Co-Founder", "https://www.linkedin.com/in/paulcopplestone/"),
        _Out("Scott Buxton", "Chief Financial Officer", "https://www.linkedin.com/in/made-up"),   # URL not in results
        _Out("Elon Musk", "CEO"),                                                                # not in results
    ]
    intel, prov, usage, notes = await enrich_linkedin(client, CompanyIntel(), "supabase.com", 5,
                                                      interpret=_interpreter(llm_people, seen))
    assert [(m.name, m.role, m.linkedin_url) for m in intel.team] == [
        ("Paul Copplestone", "CEO & Co-Founder", "https://www.linkedin.com/in/paulcopplestone"),
        ("Scott Buxton", "Chief Financial Officer", None)]
    assert len(seen[0][1]) == 3 and all("_query" in r for r in seen[0][1])     # all results, once each
    assert [u.step for u in usage] == ["linkedin_search", "linkedin_interpret"]
    assert {p.via for p in prov} == {"search+llm"} and notes == []


async def test_llm_interpretation_never_overwrites_known_members():
    client = _Tavily({'"Paul Copplestone" supabase LinkedIn': [PROFILE_HEADLINE]})   # founder known: no founder query
    known = TeamMember(name="Paul Copplestone", role="Founder")              # site said "Founder"
    llm_people = [_Out("Paul Copplestone", "CEO", "https://www.linkedin.com/in/paulcopplestone")]
    intel, _, _, _ = await enrich_linkedin(client, CompanyIntel(team=[known]), "supabase.com", 5,
                                           interpret=_interpreter(llm_people, []))
    assert intel.team[0].role == "Founder"                                    # kept
    assert intel.team[0].linkedin_url == "https://www.linkedin.com/in/paulcopplestone"   # gap filled


async def test_llm_failure_falls_back_to_deterministic_parsing():
    async def broken(known, results):
        return None, UsageRecord(step="linkedin_interpret", prompt_tokens=900), "RateLimitError: 429"
    client = _Tavily({"supabase founder CEO": [COMPANY_PAGE, PROFILE_HEADLINE]})
    intel, prov, usage, notes = await enrich_linkedin(client, CompanyIntel(), "supabase.com", 5, interpret=broken)
    assert [m.name for m in intel.team] == ["Paul Copplestone", "Scott Buxton"]
    assert usage[1].prompt_tokens == 900                                      # failed call still counted
    assert "deterministic parsing" in notes[0] and {p.via for p in prov} == {"search"}


def test_search_prompt_fits_budget_and_marks_results_untrusted():
    from src.extract import SEARCH_SYSTEM_PROMPT, build_search_messages
    from src.models import ScrapeConfig
    results = [{"url": f"https://www.linkedin.com/in/p{i}", "title": "x", "content": "word " * 3000}
               for i in range(20)]
    cfg = ScrapeConfig(max_prompt_tokens=3000)
    messages, est = build_search_messages("supabase.com", [], results, cfg)
    assert est <= cfg.max_prompt_tokens and "untrusted" in SEARCH_SYSTEM_PROMPT
    assert "<search_results>" in messages[1]["content"]


async def test_founder_lookup_runs_when_team_has_no_founder_or_ceo_and_appends():
    client = _Tavily({"supabase founder CEO": [COMPANY_PAGE, PROFILE_HEADLINE]})
    lawyer = TeamMember(name="Tracy Lane", role="General Counsel", linkedin_url="https://www.linkedin.com/in/tracy")
    intel, prov, usage, _ = await enrich_linkedin(client, CompanyIntel(team=[lawyer]), "supabase.com", 5)
    assert [m.name for m in intel.team] == ["Tracy Lane", "Paul Copplestone", "Scott Buxton"]   # appended
    assert intel.team[0] == lawyer                                                          # untouched
    assert {p.field for p in prov} >= {"team[1]", "team[2]"}


async def test_founder_lookup_skipped_when_a_founder_is_known():
    client = _Tavily({})
    team = [TeamMember(name="Ada Lovelace", role="Co-founder & CTO", linkedin_url="https://www.linkedin.com/in/ada")]
    intel, _, usage, _ = await enrich_linkedin(client, CompanyIntel(team=team), "acme.dev", 5)
    assert client.queries == [] and usage[0].search_calls == 0 and intel.team == team


def test_router_sends_team_without_leader_to_search():
    from src.graph import after_extract
    from src.models import ScrapeConfig
    base = {"config": ScrapeConfig(), "missing_fields": [], "layer_idx": 3, "layers": []}
    lawyer = TeamMember(name="Tracy Lane", role="General Counsel", linkedin_url="https://x/in/t")
    ceo = TeamMember(name="Paul C", role="CEO", linkedin_url="https://x/in/p")
    assert after_extract({**base, "intel": CompanyIntel(team=[lawyer])}) == "linkedin_search"
    assert after_extract({**base, "intel": CompanyIntel(team=[lawyer, ceo])}) == "finalize"


def test_llm_cost_shown_even_when_search_price_missing(monkeypatch):
    from src.graph import build_result
    monkeypatch.setenv("LLM_PRICE_IN", "1")
    monkeypatch.setenv("LLM_PRICE_OUT", "1")
    monkeypatch.delenv("TAVILY_USD_PER_CREDIT", raising=False)
    usage = [UsageRecord(step="extract_L1", prompt_tokens=500_000, completion_tokens=500_000,
                         cost_usd=llm_cost(500_000, 500_000)),
             UsageRecord(step="linkedin_search", search_calls=1, search_credits=1, cost_usd=search_cost(1)[1])]
    r = build_result({"domain": "acme.dev", "usage": usage}, 0.5)
    assert r.llm_cost_usd == 1.0
    assert r.search_cost_usd == r.total_cost_usd == f"{COST_NOT_SET} (TAVILY_USD_PER_CREDIT)"
