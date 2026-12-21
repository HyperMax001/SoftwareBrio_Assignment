# Autonomous Lead Enrichment Agent

Give it company domains. It crawls each site with a headless browser, shrinks the pages into small
token-capped context layers, and uses an LLM with strict Pydantic outputs to return, per domain:

- **Company overview** (2 sentences) · **Target audience / ICP** · **Public contact emails**
- **Key leadership** (name, role, LinkedIn URL) · **Data confidence score** (0.0–1.0)
- plus per-field provenance, page statuses, token savings, token usage and cost.

```
python -m src.main <domain> [<domain> ...]
```

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium
cp .env.example .env        # then fill in keys
```

`.env`:

| Variable | Required | Purpose |
|---|---|---|
| `LLM_MODEL` | no (default `groq/openai/gpt-oss-120b`) | Instructor provider string `provider/model` |
| `GROQ_API_KEY` | for Groq | key for the default model ([console.groq.com](https://console.groq.com)) |
| `TAVILY_API_KEY` | optional | LinkedIn / founder search. Without it the step is skipped with a note |
| `LLM_BASE_URL`, `LLM_API_KEY` | optional | any OpenAI-compatible endpoint (Together, OpenRouter, Gemini-compat, vLLM) |
| `LLM_PRICE_IN`, `LLM_PRICE_OUT` | optional | USD per 1M prompt / completion tokens **of the model you use**. Unset: cost reads "cost not set in env" |
| `TAVILY_USD_PER_CREDIT` | optional | USD per Tavily credit. Unset: search cost reads "cost not set in env" |

**Using a different LLM** takes one line, because the client is built from the provider prefix:

```bash
LLM_MODEL=openai/gpt-4o-mini            # + OPENAI_API_KEY
LLM_MODEL=anthropic/<model-id>          # + ANTHROPIC_API_KEY (pip install anthropic)
# any OpenAI-compatible server: the part after the first "/" is sent as the model name
LLM_BASE_URL=http://localhost:11434/v1  LLM_MODEL=ollama/qwen2.5:7b          # local Ollama, no key
LLM_BASE_URL=https://api.together.xyz/v1 LLM_MODEL=together/meta-llama/Llama-3.3-70B-Instruct-Turbo  # + LLM_API_KEY
```

## Run

```bash
python -m src.main postman.com supabase.com vapi.ai              # the assignment's test domains
python -m src.main --domains stripe.com https://www.linear.app/   # URLs are normalized to domains
python -m src.main --domains-file domains.txt                     # one per line, '#' comments allowed
python -m src.main acme.com,globex.com --dry-run                  # commas work; dry-run: no keys, no LLM calls
python -m src.main acme.com globex.com --estimate                 # cost estimate in the terminal only (see below)
python -m src.visualize                              # docs/graph.png|.mmd|.html
pytest                                            # 102 offline tests, ~2s
```

| Flag | Default | |
|---|---|---|
| `DOMAIN ...` / `--domains` / `--domains-file` | **required** | domains or URLs, normalized and deduped; no built-in list |
| `--model`, `--base-url` | env | LLM selection |
| `--linkedin-search / --no-linkedin-search` | on | Tavily step |
| `--max-pages` | 5 | pages per domain, homepage and second-hop pages included |
| `--sitemap / --no-sitemap` | on | read `sitemap.xml` before the homepage |
| `--second-hop / --no-second-hop` | on | follow links found on fetched about/team pages |
| `--max-retries` | 3 | page fetch retries |
| `--concurrency` / `--page-concurrency` | 2 / 3 | domains in parallel / pages in parallel per domain |
| `--max-prompt-tokens` | 6000 | hard cap per LLM call |
| `--page-timeout` | 30 | seconds per navigation |
| `--debug-dir` | `debug` | dumps every layer and the exact prompts; `''` disables |
| `--estimate` | off | print a min-max token/credit/cost estimate and exit. No LLM or search calls, `--out` not written |
| `--est-completion N` | 600 | completion tokens assumed per LLM call in `--estimate` |
| `--dry-run`, `--headful`, `-v` | | |

The run prints a summary table and writes `output.json`, a list of `DomainResult` (see `src/models.py`).

## Architecture

![graph](docs/graph.png)

```
src/
  main.py        CLI, summary table, output.json
  graph.py       LangGraph StateGraph: nodes, routers, node guard, confidence, runner
  browser.py     one shared Chromium per run (RunContext passed via LangGraph runtime context)
  sitemap.py     robots.txt -> sitemap.xml (index-aware, gzip, bounded), plain HTTP
  discovery.py   sitemap + homepage links -> ranked subpages; guessed paths; second-hop planner
  fetch.py       Playwright fetch with retry policy, bot-wall detection; never raises
  render.py      wait-until-content (exponential waits, scroll fallback)
  layers.py      raw HTML -> L0..L3 (regex, snippets, team cards, markdown), token budgets
  extract.py     Instructor structured extraction, prompt guard, fill-only merge
  estimate.py    --estimate: min-max cost from measured prompts, no API calls
  search.py      Tavily founder/profile search, read by the LLM, validated (regex fallback)
  cost.py        cost from manual .env prices (no built-in table)
  visualize.py   graph rendering
```

**Why a deterministic graph instead of a free ReAct agent?** The task is the same for every domain:
discover, fetch, compress, extract, fill gaps. A fixed `StateGraph` whose conditional edges are plain
Python routers gives predictable cost (at most 3 LLM calls per domain), no runaway loops, and runs that can be
reproduced and unit-tested with mocked nodes. The agentic part is the **escalation loop**: the agent
calls the LLM on the cheapest layer first and moves to a bigger layer only for fields that are still
missing. It then decides whether an external search is needed.

## Page discovery

A site can have thousands of pages; we fetch at most `--max-pages` (5). Choosing them:

1. **`sitemap.xml` first** (plain HTTP, milliseconds). `robots.txt` → sitemap. For a sitemap index, only
   marketing-looking children are opened (`www`, `pages`), never `docs`/`blog`/`api-network` dumps. Reading is capped at
   4 files, 8 MB and 5,000 URLs. On the test domains: postman.com 544 pages, supabase.com 899, vapi.ai 577.
2. **Homepage links** (with anchor text) are merged with the sitemap URLs.
3. **Ranking:** the last path segment must be a whole page-type slug (`about-postman`, `contact-us`, `leadership`).
   Product and blog slugs that merely *contain* a keyword (`sales-team-agent`, `contact-center`) are ignored.
   Anchor text and parent folders are weaker signals. The best page per type (team > about > contact > pricing) is
   picked first, then runners-up.
4. **Guessed paths** (`/about`, `/team`, `/contact`) are used only for types still missing, and are **vetoed when a
   complete sitemap says the page doesn't exist**. On vapi.ai this saves two wasted 404s.
5. **Second hop** (graph node `follow_links`): if no team page was found, the links *on* the fetched about/team pages
   are ranked and the best leadership-type page is fetched. One slot is kept free for it.

**Never fetching a page twice.** Every URL is compared through one function, `url_key()`:
lowercase host without `www.`, path without trailing slash, no scheme, query or fragment.
- **Before fetching:** links are stored in a dict keyed by `url_key`, so duplicates can't exist. The picker skips
  anything already in the state's `visited` set.
- **After fetching:** both the requested URL and the URL it redirected to are added to `visited`.
  `dedupe_pages()` drops a page that redirected onto an already-fetched one (postman.com/team → /pricing/).
- **Second hop:** it only considers links whose key is not in `visited`, so it can't re-fetch earlier pages.

**Resilience lives in the graph, not in each tool.** Every node is wrapped by a guard. An exception becomes
an `errors[]` entry plus a fallback update. For example, the extraction fallback always moves to the next layer,
so the loop always ends. One domain failing never touches the others, and a bogus domain returns
`status: failed` in about 1 second.

## Token optimization: the layer system

Raw HTML is **never** sent to the LLM. `build_layers` reads the DOM once, before destructive cleanup
(footers hold emails and LinkedIn links), and produces:

| Layer | Content | Budget | Confidence mult |
|---|---|---|---|
| **L0** candidates | regex emails (incl. `mailto:`, JSON-escaped, entity-encoded) + LinkedIn URLs, junk filtered | tiny | 1.0 |
| **L1** snippets | meta/JSON-LD description, keyword-matched blocks (overview/icp/contact/team), `Name \| Role \| LinkedIn` team cards | 800 | 0.75 |
| **L2** main content | `<main>` as compact markdown; nav/header/footer/cookie/hidden/legal removed, lines deduped across pages | 2,500 (1,500/page) | 1.0 |
| **L3** broad body | whole cleaned body, about > team > contact > home > pricing | 5,000 | 0.85 |

Measured on the test domains (tiktoken `o200k_base`):

| Domain | Raw HTML (pages fetched) | L1 | L2 | L3 |
|---|---|---|---|---|
| postman.com | 640,829 tokens (4) | 544 | 2,294 | 4,882 |
| supabase.com | 423,699 tokens (4) | 241 | 2,354 | 4,837 |
| vapi.ai | 372,660 tokens (3) | 231 | 1,076 | 1,446 |

Even the worst case, all three layers sent, is a **97.8–98.7% reduction**. Most domains stop after L1 or L2.

Details that keep the context clean:
- **Team cards:** a card layout splits name and role into separate divs. We climb to the smallest ancestor that
  holds exactly one person and emit `Name | Role | linkedin`.
- **Investors, testimonials and hidden text:** cards under "Investors / Backed by / Customers" headings or next
  to quotations are dropped. On supabase.com this removes ~20 investor founders that an LLM would otherwise list as team.
- **Fair budgets:** pages share the L2 budget by water-filling, so small pages keep everything and big pages split the rest.
- **L3 is skipped** when it would add less than 15% over L2.
- **Prompt guard:** layers are trimmed to `max_prompt_tokens × 0.9`, minus overhead. tiktoken differs slightly from
  Llama's tokenizer, hence the margin. `PromptTooLarge` is raised if the estimate still exceeds the cap.
- **Inspection:** `debug/<domain>/` holds `L0.json`, `L1–L3.txt` and `prompt_L*.txt`, exactly what the LLM saw.

## LLM and structured output

- **Instructor + Pydantic.** The response model is built per call with **only the still-missing fields**.
- **Fill-only merge.** A later layer never overwrites an earlier answer, and every field records provenance
  (`overview ← L1`, `team[0].linkedin_url ← regex`).
- **No hallucinated contacts:**
  - Emails come only from regex. The LLM is never asked for them.
  - The LLM may only pick LinkedIn URLs from the L0 list. Anything else is dropped and logged.
  - Unlinked members are also matched to L0 URLs by name slug, deterministically.
- **The prompt treats page text as untrusted data,** which guards against prompt injection. Overviews are trimmed to 2 sentences.

### LinkedIn / founder search (Tavily + LLM)

Runs after extraction when **no founder/CEO is known** or a member **lacks a LinkedIn URL**:

1. **Search** (one round, in parallel): `"<company> founder CEO"` if no founder/CEO is known, plus
   `"<name>" <company> LinkedIn` per member without a URL. Only linkedin.com results are requested.
2. **Interpret:** all results (deduped, each trimmed to ~250 tokens, total within `max_prompt_tokens`) go to the
   LLM in **one** structured call, together with the company domain and the team already found. The model decides
   who *currently* leads *this* company and writes a clean job title. It excludes namesakes at other companies,
   former staff, investors, and look-alike roles such as "Founder Advocate", and strips credentials ("Ph.D.").
   The prompt is saved to `debug/<domain>/prompt_search.txt`.
3. **Validate (code, not trust):**
   - A LinkedIn URL is kept only if it is a `linkedin.com/in/` URL that appeared in the results.
   - A **new** person is kept only if their name appears in the results.
   - Members found on the website are only gap-filled (missing role or URL), never renamed or overwritten.
4. **Fallback:** with no LLM, or if the call fails, the same results are parsed deterministically from profile
   titles, headlines and the company page's Leadership list. The failure is noted in `errors`.

Provenance marks these fields `via: "search+llm"` (or `"search"` for the fallback). Usage records `linkedin_search`
(credits) and `linkedin_interpret` (tokens) separately.

## Error handling and retries

| Situation | Behaviour |
|---|---|
| 408, 425, 429, 5xx, network timeout | exponential backoff with jitter (cap 20s), `Retry-After` honored, up to `--max-retries` |
| 403 or bot-wall page (Cloudflare, captcha, "verify you are human") | one retry with a fresh browser context and a different UA, then `blocked` |
| 400, 401, 404 | no retry (`not_found` for guessed paths, no confidence penalty) |
| DNS, TLS or connection refused | no retry; `www.` variant tried once for the homepage |
| JS-heavy page | wait until ≥800 visible chars (measured before waiting, then 1/2/4/8s, capped at 15s); scroll fallback; else `low_content` |
| Redirect to an already-fetched page | deduplicated (postman.com/team → /pricing/) |
| LLM 429/5xx/timeout | backoff retries. Instructor wraps provider errors, so the real error is unwrapped from the cause chain |
| LLM schema mismatch | Instructor re-asks (2×). Tokens from every attempt are counted |
| LLM 401/403/404 (bad key or model) | recorded once, escalation stops, the rest of the run skips the LLM |
| LLM 400 `tool_use_failed` (model skipped the structured output once) | retried like a 429, never disables the LLM |
| Missing Tavily key | step skipped with a note in `errors` |

## Cost tracking

**Usage is always tracked; prices are manual only.** There is no built-in price table, because provider
prices change; Groq raised gpt-oss prices on 2026-12-01, for example.

Each `DomainResult` has a `usage[]` list with one record per step:
- **LLM steps:** real `prompt_tokens` / `completion_tokens` from the API response, validation re-asks included.
- **Tavily:** has no tokens, so it's tracked as `search_calls` and `search_credits` (basic search = 1 credit).

Per-domain totals: `prompt_tokens`, `completion_tokens`, `search_credits`, `llm_cost_usd`, `search_cost_usd`,
`total_cost_usd`. LLM and search cost are kept separate, so a missing Tavily price never hides the LLM cost.

**Cost:**
- `cost_usd` is a USD number **only if** you set prices in `.env` (`LLM_PRICE_IN` / `LLM_PRICE_OUT` per 1M tokens,
  `TAVILY_USD_PER_CREDIT`).
- Otherwise it is the text `"cost not set in env (LLM_PRICE_IN, LLM_PRICE_OUT)"`, naming the missing variables.
- If any part of a total is unpriced, the total is that text too: it is never a misleading partial sum.

`token_savings` compares raw HTML tokens with the tokens actually sent.

## Estimating cost before a run (`--estimate`)

`python -m src.main a.com b.io --estimate` crawls and builds the layers for real. Crawling is free and needs no keys.
It then prints a per-domain **min – max** estimate and exits **without calling the LLM or Tavily and without
writing `output.json`**:

| | min | max |
|---|---|---|
| LLM calls | 1 (L1 answers everything) | every layer built + 1 search-interpret call |
| LLM in | the measured L1 prompt | measured L1+L2+L3 prompts + the interpret prompt at its token cap |
| LLM out | `--est-completion` × calls (default 600: gpt-oss used ~150–800 per call in real runs) | same |
| Search credits | 0 (founder already on the site) | 1 founder query + `search_max_members` profile queries |
| Cost | from `.env` prices, LLM and search shown separately; "not set" if a price is missing | same |

Prompt tokens are **measured** with tiktoken from the exact prompts a real run would send. Only the escalation
path, the search need and the completion length are ranges. Validation re-asks and retries are not included.

## Confidence score

`completeness (filled / 4 required fields) × mean source multiplier`, where the multipliers are
regex 1.0, L2 1.0, L3 0.85, L1 0.75 and search 0.8. Then subtract page penalties, capped at 0.3:
- blocked or low-content page: −0.05 each
- timeout or error: −0.03 each

The result is blended 85/15 with the LLM's self-reported confidence. Status is `success` when all 4 fields are filled,
`partial` when some are, and `failed` when none are.

## Known limitations

- **Discovery depth:** discovery reads the sitemap, homepage links and one hop from about pages; it is not a full crawler.
  A sitemap behind bot protection is skipped silently.
- **Bot protection:** bot walls are detected and reported, not bypassed. No proxies or CAPTCHA solving.
- **Founders not on the site:** Supabase and Vapi don't list them, so they come from Tavily search results read by the LLM.
  People found this way get a LinkedIn URL only if their own profile was among the results (e.g. Supabase's CFO has none).
  Those are web search results, so they're labelled `via: "search"` and weighted lower (0.8).
- **`contact_emails`:** contains every non-junk address on the company's own domain, including legal@ and
  privacy@. Third-party addresses are kept in `L0.json` only.
- **Token counts:** tiktoken counts are estimates for non-OpenAI models. Billing uses the provider's reported usage.
