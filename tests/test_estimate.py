"""--estimate: min-max from measured dry-run prompts; no API calls; nothing written to --out."""
from src.estimate import estimate_domain, estimate_table, interpret_prompt_cap
from src.models import DomainResult, ScrapeConfig, UsageRecord

PAGES = [{"status": "ok"}, {"status": "ok"}, {"status": "not_found"}]


def _dry(*layer_tokens):
    usage = [UsageRecord(step=f"extract_L{i} (dry-run estimate)", prompt_tokens=t)
             for i, t in enumerate(layer_tokens, 1)]
    return DomainResult(domain="acme.dev", status="partial", pages=PAGES, usage=usage)


def _no_prices(monkeypatch):
    for v in ("LLM_PRICE_IN", "LLM_PRICE_OUT", "TAVILY_USD_PER_CREDIT"):
        monkeypatch.delenv(v, raising=False)


def test_min_is_l1_only_max_is_all_layers_plus_search(monkeypatch):
    _no_prices(monkeypatch)
    cfg = ScrapeConfig()
    e = estimate_domain(_dry(700, 2800, 5000), cfg, completion_per_call=500)
    assert e.layer_tokens == {1: 700, 2: 2800, 3: 5000} and (e.pages_ok, e.pages_total) == (2, 3)
    assert (e.low.llm_calls, e.low.prompt_tokens, e.low.completion_tokens, e.low.search_credits) == (1, 700, 500, 0)
    assert e.high.llm_calls == 4 and e.high.search_credits == 1 + cfg.search_max_members
    assert e.high.prompt_tokens == 8500 + interpret_prompt_cap(cfg) and e.high.completion_tokens == 2000
    assert interpret_prompt_cap(cfg) <= cfg.max_prompt_tokens


def test_cost_from_env_prices(monkeypatch):
    monkeypatch.setenv("LLM_PRICE_IN", "1")
    monkeypatch.setenv("LLM_PRICE_OUT", "2")
    monkeypatch.setenv("TAVILY_USD_PER_CREDIT", "0.01")
    e = estimate_domain(_dry(1_000_000), ScrapeConfig(enable_linkedin_search=False), completion_per_call=500_000)
    assert e.low.cost == e.high.cost == 2.0 and e.high.search_credits == 0


def test_cost_not_set_text_and_failed_crawl(monkeypatch):
    _no_prices(monkeypatch)
    e = estimate_domain(_dry(700), ScrapeConfig())
    assert isinstance(e.high.cost, str) and "TAVILY_USD_PER_CREDIT" in e.high.cost
    monkeypatch.setenv("LLM_PRICE_IN", "1")
    monkeypatch.setenv("LLM_PRICE_OUT", "1")
    e2 = estimate_domain(_dry(700), ScrapeConfig())
    assert isinstance(e2.high.llm_cost, float) and isinstance(e2.high.search_cost, str)   # LLM part still shown
    failed = estimate_domain(DomainResult(domain="down.dev", status="failed"), ScrapeConfig())
    assert failed.high.llm_calls == 0 and failed.high.cost == 0.0      # no layers -> no paid calls
    table = estimate_table([e, failed], ScrapeConfig(), 600, search_key_set=True)
    assert "ESTIMATE ONLY" in table and "not set" in table and "down.dev" in table


def test_cli_estimate_prints_and_writes_nothing(tmp_path, monkeypatch, capsys):
    import src.main as main
    seen = {}

    async def fake_run_all(domains, cfg, concurrency):
        seen["dry_run"] = cfg.dry_run
        return [_dry(700, 2800)]
    monkeypatch.setattr(main, "run_all", fake_run_all)
    out = tmp_path / "output.json"
    assert main.main(["acme.dev", "--estimate", "--out", str(out)]) == 0
    assert seen["dry_run"] is True and not out.exists()
    assert "ESTIMATE ONLY" in capsys.readouterr().out
