"""Layer builder on a saved HTML fixture: L0 regex, L1 snippets/team cards, caps, cleanup."""
from pathlib import Path

import pytest

from src.layers import (build_all_layers, count_tokens, extract_candidates, fair_share, is_junk_email,
                        truncate_to_tokens)
from src.models import FetchedPage, PageStatus, ScrapeConfig

HTML = (Path(__file__).parent / "fixtures" / "about.html").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def build():
    page = FetchedPage(url="https://acme.dev/about", final_url="https://acme.dev/about", kind="about",
                       status=PageStatus.OK, html=HTML)
    return build_all_layers([page], "acme.dev", ScrapeConfig(debug_dir=None))


def test_l0_emails_filtered_and_company_first(build):
    emails = build.candidates.emails
    assert {"contact@acme.dev", "hello@acme.dev", "sales@acme.dev", "support@acme.dev"} <= set(emails)
    assert "press@othercorp.com" in emails                         # kept, but after own-domain ones
    assert emails.index("press@othercorp.com") > emails.index("contact@acme.dev")
    for junk in ("noreply@acme.dev", "you@example.com", "logo@2x.png"):
        assert junk not in emails
    assert not any("sentry" in e or e.startswith("u003e") for e in emails)   # DSN + JS-escape artefacts


@pytest.mark.parametrize("email,junk", [
    ("logo@2x.png", True), ("no-reply@x.com", True), ("abcdef0123456789@o1.ingest.sentry.io", True),
    ("user@domain.com", True), ("support@supabase.com", False), ("info-jp@postman.com", False),
])
def test_is_junk_email(email, junk):
    assert is_junk_email(email) is junk


def test_l0_linkedin_normalized(build):
    assert "https://www.linkedin.com/in/ada-lovelace-123" in build.candidates.linkedin_urls
    assert "https://www.linkedin.com/company/acme" in build.candidates.linkedin_urls


def test_team_cards_keep_name_next_to_role(build):
    lines = "\n".join(build.team_lines)
    assert "Ada Lovelace | Co-founder & CTO | https://www.linkedin.com/in/ada-lovelace-123" in lines
    assert "Alan Turing | VP Engineering" in lines
    assert "Grace Hopper | CEO" in lines                            # from JSON-LD


def test_investors_testimonials_hidden_excluded(build):
    everything = "\n".join(build.team_lines + [s.text for s in build.matches.snippets])
    assert "Linus Torvalds" not in everything                       # under "Our investors"
    assert "Jane Customer" not in everything                        # testimonial
    assert "Secret hidden" not in everything                        # [hidden]


def test_l1_snippets_categories(build):
    cats = {s.category for s in build.matches.snippets}
    assert {"overview", "icp", "team"} <= cats
    texts = [s.text for s in build.matches.snippets]
    assert any("API platform for developers" in t for t in texts)  # meta description (home + about pages)
    assert not any("cookies" in t.lower() for t in texts)          # consent banner removed before scanning


def test_l2_clean_no_chrome(build):
    l2 = next(l for l in build.layers if l.level == 2).text
    assert "## [about] https://acme.dev/about" in l2
    assert "All rights reserved" not in l2 and "Accept all" not in l2 and "<" not in l2
    assert "Home" not in l2.split("\n")                              # nav removed


def test_layer_budgets(build):
    cfg = ScrapeConfig()
    caps = {1: cfg.l1_budget, 2: cfg.l2_budget, 3: cfg.l3_budget}
    for layer in build.layers:
        assert layer.tokens <= caps[layer.level]
        assert layer.tokens == count_tokens(layer.text)
    assert build.savings.raw_html_tokens > max(l.tokens for l in build.layers)


def test_truncate_to_tokens_respects_budget():
    text = "\n".join(f"line number {i} with some words" for i in range(500))
    out = truncate_to_tokens(text, 100)
    assert count_tokens(out) <= 100 and out.startswith("line number 0")
    assert count_tokens(truncate_to_tokens("x" * 5000, 50)) <= 50   # single huge line


def test_fair_share_water_filling():
    assert fair_share([100, 5000, 5000], 2100) == [100, 1000, 1000]
    assert sum(fair_share([3000, 3000], 2500)) <= 2500


def test_extract_candidates_mailto_and_entities():
    c = extract_candidates(['<a href="mailto:hi&#64;acme.dev">x</a> sales%40acme.dev'], "acme.dev")
    assert c.emails[:2] == ["hi@acme.dev", "sales@acme.dev"]


def test_testimonial_attribution_removed_from_l2_l3(build):
    for layer in build.layers:
        if layer.level >= 2:
            assert "Jane Customer" not in layer.text and "Globex" not in layer.text
            assert "Linus Torvalds" not in layer.text                 # investor card
    l2 = next(l for l in build.layers if l.level == 2).text
    assert "Alan Turing" in l2                                         # real team stays
