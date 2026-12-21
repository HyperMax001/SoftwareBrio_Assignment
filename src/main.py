"""CLI. Domains come only from the command line:

    python -m src.main example.com another.io
    python -m src.main --domains example.com another.io
    python -m src.main --domains-file domains.txt
    python -m src.main example.com another.io --estimate     # cost estimate only, no API calls
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from .cost import format_cost, total_cost
from .discovery import normalize_domain
from .estimate import DEFAULT_COMPLETION_PER_CALL, estimate_domain, estimate_table
from .graph import run_all
from .models import DomainResult, RetryPolicy, ScrapeConfig

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI flags; every ScrapeConfig knob that matters is exposed."""
    d = ScrapeConfig()
    ap = argparse.ArgumentParser(prog="python -m src.main", description="Autonomous lead enrichment agent")
    ap.add_argument("targets", nargs="*", metavar="DOMAIN", help="company domains or URLs")
    ap.add_argument("--domains", nargs="+", default=[], metavar="DOMAIN", help="same as positional DOMAINs")
    ap.add_argument("--domains-file", help="text file: one domain per line, '#' comments allowed")
    ap.add_argument("--out", default="output.json")
    ap.add_argument("--model", default=os.getenv("LLM_MODEL", d.model), help="instructor 'provider/model' string")
    ap.add_argument("--base-url", default=os.getenv("LLM_BASE_URL") or None, help="OpenAI-compatible endpoint")
    ap.add_argument("--linkedin-search", action=argparse.BooleanOptionalAction, default=d.enable_linkedin_search)
    ap.add_argument("--max-retries", type=int, default=d.retry.max_retries)
    ap.add_argument("--max-pages", type=int, default=d.max_pages)
    ap.add_argument("--sitemap", action=argparse.BooleanOptionalAction, default=d.use_sitemap,
                    help="read sitemap.xml before the homepage")
    ap.add_argument("--second-hop", action=argparse.BooleanOptionalAction, default=d.second_hop,
                    help="follow links from fetched about/team pages")
    ap.add_argument("--concurrency", type=int, default=2, help="domains in parallel")
    ap.add_argument("--page-concurrency", type=int, default=d.page_concurrency, help="pages in parallel per domain")
    ap.add_argument("--max-prompt-tokens", type=int, default=d.max_prompt_tokens)
    ap.add_argument("--page-timeout", type=float, default=d.page_timeout_s, help="seconds per navigation")
    ap.add_argument("--debug-dir", default=d.debug_dir, help="'' to disable layer/prompt dumps")
    ap.add_argument("--headful", action="store_true", help="show the browser")
    ap.add_argument("--dry-run", action="store_true", help="crawl + build layers only; no LLM/search calls")
    ap.add_argument("--estimate", action="store_true",
                    help="print a min-max token/credit/cost estimate and exit: crawls (free), calls no LLM or "
                         "search API, does not write --out")
    ap.add_argument("--est-completion", type=int, default=DEFAULT_COMPLETION_PER_CALL, metavar="N",
                    help="assumed completion tokens per LLM call for --estimate")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    try:
        args.domain_list = load_domains(args)
    except OSError as e:
        ap.error(f"cannot read --domains-file: {e}")
    if not args.domain_list:
        ap.error("no domains given: pass them as arguments, with --domains, or with --domains-file")
    return args


def load_domains(args: argparse.Namespace) -> list[str]:
    """Normalized, deduped domain list from positional args, --domains and --domains-file
    (commas also split, so 'a.com,b.com' works)."""
    raw = list(args.targets) + list(args.domains)
    if args.domains_file:
        raw += [l.split("#", 1)[0] for l in Path(args.domains_file).read_text(encoding="utf-8").splitlines()]
    items = (part.strip() for item in raw for part in item.split(","))
    return list(dict.fromkeys(normalize_domain(x) for x in items if x))


def config_from_args(args: argparse.Namespace) -> ScrapeConfig:
    return ScrapeConfig(
        max_pages=args.max_pages, page_concurrency=args.page_concurrency, headless=not args.headful,
        use_sitemap=args.sitemap, second_hop=args.second_hop,
        enable_linkedin_search=args.linkedin_search, retry=RetryPolicy(max_retries=args.max_retries),
        max_prompt_tokens=args.max_prompt_tokens, model=args.model, llm_base_url=args.base_url,
        page_timeout_s=args.page_timeout, debug_dir=args.debug_dir or None,
        dry_run=args.dry_run or args.estimate)


def summary_table(results: list[DomainResult]) -> str:
    """Per-domain status, confidence, layers, token reduction, LLM tokens, search credits and cost."""
    w = max([28] + [len(r.domain) + 2 for r in results])
    head = (f"{'domain':<{w}}{'status':<9}{'conf':>5}  {'layers':<9}{'pages ok':>9}  {'tokens raw -> sent':<26}"
            f"{'LLM in':>8}{'LLM out':>8}{'credits':>8}{'LLM $':>10}{'search $':>10}{'total $':>10}")
    lines = [head, "-" * len(head)]
    for r in results:
        ok = sum(p["status"] in ("ok", "low_content") for p in r.pages)
        s = r.token_savings
        layers = ",".join(f"L{l}" for l in r.layers_used) or "-"
        savings = f"{s.raw_html_tokens:,} -> {s.sent_tokens:,} ({-s.reduction_pct:+.1f}%)" if s.raw_html_tokens else "-"
        lines.append(f"{r.domain:<{w}}{r.status:<9}{r.confidence:>5.2f}  {layers:<9}{ok:>4}/{len(r.pages):<4}  "
                     f"{savings:<26}{r.prompt_tokens:>8}{r.completion_tokens:>8}{r.search_credits:>8}"
                     f"{format_cost(r.llm_cost_usd):>10}{format_cost(r.search_cost_usd):>10}"
                     f"{format_cost(r.total_cost_usd):>10}")
    lines.append("-" * len(head))
    run_llm = total_cost(r.llm_cost_usd for r in results)
    run_search = total_cost(r.search_cost_usd for r in results)
    run_cost = total_cost([run_llm, run_search])
    lines.append(f"{'TOTAL':<{w}}{'':<9}{'':>5}  {'':<9}{'':>9}  {'':<26}"
                 f"{sum(r.prompt_tokens for r in results):>8}{sum(r.completion_tokens for r in results):>8}"
                 f"{sum(r.search_credits for r in results):>8}{format_cost(run_llm):>10}"
                 f"{format_cost(run_search):>10}{format_cost(run_cost):>10}")
    if isinstance(run_cost, str):
        lines.append(f"cost: {run_cost} - total needs every price; LLM and search costs are shown separately")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Entry point. Exit code 0 even if some domains fail (failures are data in output.json)."""
    load_dotenv()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpcore", "instructor", "openai", "groq", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    cfg, domains = config_from_args(args), args.domain_list
    logging.info("domains=%s model=%s dry_run=%s estimate=%s", domains, cfg.model, cfg.dry_run, args.estimate)
    start = time.monotonic()
    results = asyncio.run(run_all(domains, cfg, concurrency=args.concurrency))
    if args.estimate:                  # CLI only: nothing written to --out
        ests = [estimate_domain(r, cfg, args.est_completion) for r in results]
        print("\n" + estimate_table(ests, cfg, args.est_completion, bool(os.getenv("TAVILY_API_KEY"))))
        print(f"\nestimated {len(results)} domains in {time.monotonic() - start:.1f}s")
        return 0
    Path(args.out).write_text(json.dumps([r.model_dump(mode="json") for r in results], indent=2, ensure_ascii=False),
                              encoding="utf-8")
    print("\n" + summary_table(results))
    print(f"\nwrote {args.out} ({len(results)} domains) in {time.monotonic() - start:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
