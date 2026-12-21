"""Turn raw HTML into small, ordered context layers. Raw HTML never leaves this module.

Order matters: L0 (regex) and L1 (keyword snippets, team cards) are read from the DOM
BEFORE nav/header/footer are destroyed, because footers hold emails and LinkedIn links.

    L0 Candidates   regex emails + LinkedIn URLs from raw HTML (+ JSON-LD)   always attached
    L1 snippets     meta description, keyword-matched blocks, "Name | Role" team lines  ~800 tok
    L2 main_content <main> (else body) as compact markdown, boilerplate dropped        ~2.5k tok
    L3 broad_body   whole cleaned body, about > team > contact > home > pricing        ~5k tok
"""
from __future__ import annotations

import html as htmllib
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

import tiktoken
from markdownify import markdownify
from selectolax.lexbor import LexborHTMLParser, LexborNode

from .models import Candidates, FetchedPage, Layer, PageStatus, PotentialMatches, ScrapeConfig, Snippet, TokenSavings

# ───────────────────────── tokens ─────────────────────────
@lru_cache(maxsize=1)
def _encoder() -> tiktoken.Encoding:
    return tiktoken.get_encoding("o200k_base")


def count_tokens(text: str) -> int:
    """tiktoken count (approximate for non-OpenAI models; used for budgets and savings)."""
    return len(_encoder().encode(text, disallowed_special=()))


def truncate_to_tokens(text: str, budget: int) -> str:
    """Keep whole lines while they fit; hard-cut a single oversized line. Result <= budget tokens."""
    if budget <= 0:
        return ""
    if count_tokens(text) <= budget:
        return text
    out, used = [], 0
    for line in text.splitlines():
        t = count_tokens(line) + 1
        if used + t > budget:
            if not out:  # first line alone is too big
                out.append(_encoder().decode(_encoder().encode(line, disallowed_special=())[:budget - 1]))
            break
        out.append(line)
        used += t
    return "\n".join(out)


# ───────────────────────── L0: regex candidates ─────────────────────────
EMAIL_RE = re.compile(r"(?<![\w.+-])[a-z0-9][a-z0-9._%+-]{0,63}@[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9-]+)*\.[a-z]{2,24}\b", re.I)
LINKEDIN_RE = re.compile(r"https?://(?:[a-z]{2,3}\.)?linkedin\.com/(in|company)/([A-Za-z0-9\-_%.]+)", re.I)
JUNK_EMAIL_DOMAINS = ("sentry", "wixpress", "example.", "domain.com", "email.com", "yourcompany", "yourdomain",
                      "company.com", "test.com", "mysite", "sentry-next", "ingest.")
JUNK_EMAIL_EXT = re.compile(r"\.(png|jpe?g|gif|svg|webp|avif|ico|css|js|mjs|woff2?|ttf|mp4|webm)$", re.I)
JUNK_LOCAL = re.compile(r"^(no-?reply|do-?not-?reply|donotreply|mailer-daemon|postmaster|user|username|"
                        r"name|firstname|first\.last|john\.?doe|jane\.?doe|you|your\.?email|email)$", re.I)


_JS_ESCAPE_RE = re.compile(r"\\u([0-9a-fA-F]{4})")   # "\u003e" inside inline JSON/JS


def is_junk_email(email: str) -> bool:
    """Filter assets (logo@2x.png), placeholders, tracking DSNs and no-reply addresses."""
    local, _, dom = email.lower().partition("@")
    return (bool(JUNK_EMAIL_EXT.search(dom)) or any(j in dom for j in JUNK_EMAIL_DOMAINS)
            or bool(JUNK_LOCAL.match(local)) or len(local) > 40
            or bool(re.fullmatch(r"[0-9a-f]{12,}", local)) or bool(re.search(r"\d+x$", local)))


def normalize_linkedin(kind: str, slug: str) -> str:
    """Canonical form https://www.linkedin.com/in/<slug> (no query, no trailing slash)."""
    return f"https://www.linkedin.com/{kind.lower()}/{slug.strip('/.').split('?')[0]}"


def extract_candidates(raw_htmls: Iterable[str], domain: str) -> Candidates:
    """L0: emails and LinkedIn URLs from raw HTML (incl. mailto:, JSON-LD, footers). Deduped;
    emails on the company's own domain first."""
    emails: dict[str, None] = {}
    links: dict[str, None] = {}
    for raw in raw_htmls:
        text = _JS_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)), htmllib.unescape(raw)).replace("%40", "@")
        for m in EMAIL_RE.finditer(text):
            e = m.group(0).lower().rstrip(".")
            if not is_junk_email(e):
                emails.setdefault(e)
        for m in LINKEDIN_RE.finditer(text):
            links.setdefault(normalize_linkedin(m.group(1), m.group(2)))
    own = [e for e in emails if is_company_email(e, domain)]
    return Candidates(emails=own + [e for e in emails if e not in own][:10], linkedin_urls=list(links)[:40])


def is_company_email(email: str, domain: str) -> bool:
    dom = email.rsplit("@", 1)[-1]
    return dom == domain or dom.endswith("." + domain)


# ───────────────────────── DOM cleanup ─────────────────────────
INVISIBLE_TAGS = ("script", "style", "noscript", "svg", "canvas", "iframe", "template", "link", "meta",
                  "source", "picture", "img", "video", "audio", "input", "select", "textarea", "button", "form")
HIDDEN_SEL = ('[hidden]', '[aria-hidden="true"]', '[style*="display:none" i]', '[style*="display: none" i]',
              '[style*="visibility:hidden" i]')
CONSENT_SEL = ('[id*="cookie" i]', '[class*="cookie" i]', '[id*="consent" i]', '[class*="consent" i]',
               '[id*="onetrust" i]', '[class*="gdpr" i]', '[role="dialog"]', '[aria-modal="true"]',
               '[class*="modal" i]', '[class*="popup" i]')
CHROME_SEL = ("nav", "footer", "aside", '[role="navigation"]', '[role="contentinfo"]', '[role="banner"]')


def _remove(tree: LexborHTMLParser, selectors: Iterable[str]) -> None:
    for sel in selectors:
        for node in tree.css(sel):
            node.decompose()


def _remove_chrome(tree: LexborHTMLParser) -> None:
    """Destructive: nav/footer/aside, and <header> only if it is site chrome (holds a nav)."""
    _remove(tree, CHROME_SEL)
    for h in tree.css("header"):
        if h.css_first("nav, ul") is not None:
            h.decompose()


def _text(node: LexborNode, sep: str = " ") -> str:
    return re.sub(r"\s+", " ", node.text(separator=sep, strip=True)).strip()


# ───────────────────────── L1: snippets + team cards ─────────────────────────
KEYWORDS: dict[str, re.Pattern[str]] = {
    "overview": re.compile(r"\b(we are|we're|our mission|platform for|we build|we help|is an? )", re.I),
    "icp": re.compile(r"\b(built for|designed for|made for|for developers|for teams|for enterprises?|enterprise|"
                      r"for startups|for businesses|trusted by|used by)\b", re.I),
    "contact": re.compile(r"(\bcontact\b|support@|sales@|\bemail us\b|\breach (out|us)\b|\bget in touch\b)", re.I),
    "team": re.compile(r"\b(founder|co-?founder|ceo|cto|coo|cfo|cpo|cmo|cro|ciso|chief(?: [\w&]+){1,4} officer|"
                       r"head of|vp|svp|evp|vice president|president|leadership|general manager|managing director)\b", re.I),
}
ROLE_RE = KEYWORDS["team"]
LEAF_SEL = "p, li, h1, h2, h3, h4, h5, h6, dd, dt, td, blockquote, figcaption, div, span"
BLOCK_TAGS = {"p", "li", "div", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "table", "section", "article"}
CARD_SEL = ('[class*="team" i]', '[class*="member" i]', '[class*="person" i]', '[class*="founder" i]',
            '[class*="leader" i]', '[class*="profile" i]', '[class*="card" i]', '[class*="bio" i]')
KIND_PRIORITY = {"overview": ("home", "about"), "icp": ("home", "pricing", "about"),
                 "contact": ("contact", "home", "about"), "team": ("team", "about", "home")}
PER_CATEGORY = 8
SNIPPET_CHARS = 200


def _cap(text: str, n: int = SNIPPET_CHARS) -> str:
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "…"


def meta_snippets(tree: LexborHTMLParser, url: str) -> list[Snippet]:
    """<meta description>/og:description and JSON-LD Organization description: the site's own summary."""
    out: list[Snippet] = []
    for sel in ('meta[name="description"]', 'meta[property="og:description"]'):
        node = tree.css_first(sel)
        content = (node.attributes.get("content") or "").strip() if node else ""
        if len(content) > 30:
            out.append(Snippet(category="overview", text=_cap(content, 300), source_url=url))
    for org in _jsonld_orgs(tree):
        if isinstance(org.get("description"), str) and len(org["description"]) > 30:
            out.append(Snippet(category="overview", text=_cap(org["description"], 300), source_url=url))
    return out


def jsonld_team_lines(tree: LexborHTMLParser) -> list[str]:
    """founder/employee Person entries from JSON-LD -> 'Name | Role'."""
    lines = []
    for org in _jsonld_orgs(tree):
        for key in ("founder", "founders", "employee", "employees"):
            people = org.get(key) or []
            for p in people if isinstance(people, list) else [people]:
                if isinstance(p, dict) and isinstance(p.get("name"), str):
                    role = p.get("jobTitle") or ("Founder" if key.startswith("founder") else "")
                    lines.append(" | ".join(x for x in (p["name"], role) if x))
    return lines


def _jsonld_orgs(tree: LexborHTMLParser) -> list[dict]:
    orgs: list[dict] = []
    for node in tree.css('script[type="application/ld+json"]'):
        try:
            data = json.loads(node.text())
        except (json.JSONDecodeError, TypeError):
            continue
        stack = data if isinstance(data, list) else [data]
        while stack:
            item = stack.pop()
            if isinstance(item, dict):
                stack.extend(item.get("@graph", []) if isinstance(item.get("@graph"), list) else [])
                t = item.get("@type")
                if any(x in str(t) for x in ("Organization", "Corporation")):
                    orgs.append(item)
    return orgs


LINK_WORDS = {"linkedin", "twitter", "x", "github", "website", "read more", "bio", "view profile"}
PERSON_HEAD_SEL = "h2, h3, h4, h5, strong"


def _holds_many_people(node: LexborNode) -> bool:
    return (len(node.css('a[href*="linkedin.com/in/"]')) > 1 or len(node.css(PERSON_HEAD_SEL)) > 1
            or len(ROLE_RE.findall(_text(node))) > 2)


def _card(node: LexborNode, max_chars: int = 220) -> tuple[LexborNode, str]:
    """Climb to the largest ancestor (<=4 levels) that is still ONE card (small, one person),
    so a role keeps its name. Returns (card node, 'seg | seg | ...')."""
    best, cur = node, node
    for _ in range(4):
        cur = cur.parent
        if cur is None or cur.tag in ("body", "html", "main"):
            break
        if len(_text(cur)) > max_chars or _holds_many_people(cur):
            break
        best = cur
    segs = [s.strip() for s in best.text(separator="\n", strip=True).splitlines()]
    segs = list(dict.fromkeys(s for s in segs if s and s.lower() not in LINK_WORDS))
    return best, " | ".join(segs[:6])


def _card_text(node: LexborNode) -> str:
    return _card(node)[1]


NOT_TEAM_SECTION_RE = re.compile(r"\b(investors?|backed|backers|angels?|advisors?|customers?|testimonials?|"
                                 r"partners?|what .* say|loved by|case stud)", re.I)


def section_heading(node: LexborNode, levels: int = 6) -> str:
    """Nearest heading above `node`: the first h1-h4 inside an ancestor that is not inside the node itself."""
    own = _text(node)
    cur = node
    for _ in range(levels):
        cur = cur.parent
        if cur is None or cur.tag in ("body", "html"):
            break
        for h in cur.css("h1, h2, h3, h4"):
            t = _text(h)
            if t and t not in own:
                return t[:80]
    return ""


QUOTE_RE = re.compile(r'["\u201c][^"\u201d]{60,}["\u201d]')
QUOTE_CLASS_RE = re.compile(r"testimonial|quote|review|customer|logo", re.I)


def in_testimonial(node: LexborNode, levels: int = 4) -> bool:
    """A role next to a long quotation is a customer testimonial, not the company's team."""
    cur: Optional[LexborNode] = node
    for _ in range(levels + 1):            # the card itself, then its ancestors
        if cur is None or cur.tag in ("body", "html", "main"):
            return False
        attrs = f"{cur.attributes.get('class') or ''} {cur.attributes.get('id') or ''}"
        if QUOTE_CLASS_RE.search(attrs) or cur.css_first("blockquote, q") is not None \
                or QUOTE_RE.search(cur.text(separator=" ")):
            return True
        cur = cur.parent
    return False


def team_line(node: LexborNode, text: str) -> Optional[str]:
    """Tag a team line with its section; None if it sits under investors/customers/testimonials."""
    if in_testimonial(node):
        return None
    sec = section_heading(node)
    if sec and NOT_TEAM_SECTION_RE.search(sec):
        return None
    return f"{text} (section: {sec})" if sec and not ROLE_RE.search(sec) and not TEAM_HEADING_RE.match("# " + sec) \
        else text


def strip_non_team_people(tree: LexborHTMLParser) -> int:
    """Remove name/role cards that belong to testimonials or investor/customer sections, so L2/L3
    can't hand a quoted customer ("Jason Mitura, VP of Software Development" at Ring) to the LLM as team.
    The quotes themselves stay: only the person attribution goes. Returns cards removed."""
    cards: list[LexborNode] = []
    for node in tree.css(LEAF_SEL):
        if node.tag in ("div", "span") and any(c.tag in BLOCK_TAGS for c in node.iter()):
            continue
        text = _text(node)
        if not (3 <= len(text) <= 120) or not ROLE_RE.search(text):
            continue
        card, card_text = _card(node)
        if team_line(card, card_text) is None:
            cards.append(card)
    removed = 0
    for card in cards:                      # skip cards nested in an already-removed card
        if any(_is_ancestor(other, card) for other in cards if other is not card):
            continue
        card.decompose()
        removed += 1
    return removed


def _is_ancestor(a: LexborNode, b: LexborNode) -> bool:
    cur = b.parent
    while cur is not None:
        if cur.mem_id == a.mem_id:
            return True
        cur = cur.parent
    return False


def team_card_lines(tree: LexborHTMLParser) -> list[str]:
    """Card layouts split name/role/LinkedIn into sibling divs. Emit 'Name | Role | linkedin' lines."""
    lines: list[str] = []
    for a in tree.css('a[href*="linkedin.com/in/"]'):
        m = LINKEDIN_RE.search(a.attributes.get("href") or "")
        node, card = _card(a)
        if m and card and (ROLE_RE.search(card) or len(card.split(" | ")) >= 2):
            line = team_line(node, f"{card} | {normalize_linkedin(m.group(1), m.group(2))}")
            if line:
                lines.append(line)
    for el in tree.css(", ".join(CARD_SEL)):
        text = el.text(separator="\n", strip=True)
        if not text or len(text) > 220 or not ROLE_RE.search(text):
            continue
        segs = list(dict.fromkeys(s.strip() for s in text.splitlines() if s.strip() and s.strip().lower() not in LINK_WORDS))
        if not 2 <= len(segs) <= 6 or _holds_many_people(el):
            continue
        li = el.css_first('a[href*="linkedin.com/in/"]')
        m = LINKEDIN_RE.search(li.attributes.get("href") or "") if li else None
        line = team_line(el, " | ".join(segs) + (f" | {normalize_linkedin(m.group(1), m.group(2))}" if m else ""))
        if line:
            lines.append(line)
    return _dedupe_contained(lines)[:25]


def _dedupe_contained(lines: list[str]) -> list[str]:
    """Drop exact dupes and lines fully contained in a longer kept line."""
    out: list[str] = []
    for line in sorted(dict.fromkeys(lines), key=len, reverse=True):
        key = line.lower()
        if not any(key in o.lower() for o in out):
            out.append(line)
    order = {l: i for i, l in enumerate(lines)}
    return sorted(out, key=lambda l: order[l])


def keyword_snippets(tree: LexborHTMLParser, url: str) -> list[Snippet]:
    """Scan leaf-ish text blocks for category keywords (consent/hidden already removed)."""
    out: list[Snippet] = []
    for node in tree.css(LEAF_SEL):
        if node.tag in ("div", "span") and any(c.tag in BLOCK_TAGS for c in node.iter()):
            continue          # not a leaf (note: node.css() would also match the node itself)
        text = _text(node)
        if len(text) < 12 or len(text) > 600:
            continue
        for cat, rx in KEYWORDS.items():
            if not rx.search(text):
                continue
            if cat == "team":
                card_node, card_text = _card(node)
                text_out = team_line(card_node, card_text)
                if text_out is None:
                    continue
            elif cat == "contact" and len(text) < 25:
                continue          # bare nav item "Contact"
            else:
                text_out = text
            out.append(Snippet(category=cat, text=_cap(text_out), source_url=url))
    h1 = tree.css_first("h1")
    if h1 and len(_text(h1)) > 10:
        out.insert(0, Snippet(category="overview", text=_cap(_text(h1)), source_url=url))
    return out


def select_snippets(per_page: list[tuple[str, list[Snippet]]], budget: int) -> PotentialMatches:
    """Prioritise by page kind per category, dedupe (also near-contained), cap per category, fit budget."""
    chosen: list[Snippet] = []
    per_cat_budget = budget // len(KEYWORDS)
    for cat, kinds in KIND_PRIORITY.items():
        ranked = sorted(((k, s) for k, snips in per_page for s in snips if s.category == cat),
                        key=lambda ks: kinds.index(ks[0]) if ks[0] in kinds else len(kinds))
        seen: list[str] = []
        used = 0
        for _, s in ranked:
            key = re.sub(r"\W+", " ", s.text.lower()).strip()
            if any(key in o or o in key for o in seen):
                continue
            t = count_tokens(s.text) + 3
            if len(seen) >= PER_CATEGORY or used + t > per_cat_budget:
                break
            seen.append(key)
            used += t
            chosen.append(s)
    return PotentialMatches(snippets=chosen)


def render_l1(matches: PotentialMatches, kinds: dict[str, str]) -> str:
    """Compact text for the prompt: '### category' + '- [page kind] snippet'."""
    parts = []
    for cat in KEYWORDS:
        snips = [s for s in matches.snippets if s.category == cat]
        if snips:
            parts.append(f"### {cat}\n" + "\n".join(f"- [{kinds.get(s.source_url, 'page')}] {s.text}" for s in snips))
    return "\n".join(parts)


# ───────────────────────── L2 / L3: markdown ─────────────────────────
LEGAL_RE = re.compile(r"(©|\(c\)\s*\d{4}|all rights reserved|privacy policy|terms of (service|use)|cookie (policy|settings|preferences))", re.I)
LEGAL_HEADING_RE = re.compile(r"^#+\s*(privacy|terms|legal|cookie)", re.I)
TEAM_HEADING_RE = re.compile(r"^#+.*\b(team|leadership|founders?|people|leaders|management|board)\b", re.I)


def to_markdown(node: LexborNode) -> str:
    """Headings + lists kept, links -> text, images dropped."""
    md = markdownify(node.html or "", heading_style="ATX", bullets="-", strip=["a", "img"])
    return md


def clean_markdown(md: str, seen: set[str], drop_short: bool) -> list[str]:
    """Collapse whitespace, dedupe lines across pages (repeated CTAs/nav), drop legal sections and
    menu-like short lines (kept inside team sections, headings, and lines with roles/emails)."""
    out: list[str] = []
    in_team = in_legal = False
    for raw in md.splitlines():
        line = re.sub(r"\s+", " ", raw.replace(" ", " ")).strip(" |")
        line = re.sub(r"^[*+]\s+", "- ", line)
        if not line or re.fullmatch(r"[-#*_>\s|]+", line):
            continue
        heading = line.startswith("#")
        if heading:
            in_team, in_legal = bool(TEAM_HEADING_RE.match(line)), bool(LEGAL_HEADING_RE.match(line))
        if in_legal or (not heading and LEGAL_RE.search(line) and len(line) < 200):
            continue
        key = re.sub(r"\W+", " ", line.lower()).strip()
        if not key or key in seen:
            continue
        words = len(key.split())
        if drop_short and not heading and not in_team and words <= 3 and not ROLE_RE.search(line) and "@" not in line:
            continue
        seen.add(key)
        out.append(line)
    # drop headings left without content (next line is another heading or end)
    return [l for i, l in enumerate(out) if not (l.startswith("#") and (i + 1 == len(out) or out[i + 1].startswith("#")))]


def fair_share(sizes: list[int], budget: int) -> list[int]:
    """Water-filling: small pages keep everything, big ones split what is left equally."""
    alloc = [0] * len(sizes)
    remaining, left = budget, len(sizes)
    for i in sorted(range(len(sizes)), key=lambda i: sizes[i]):
        share = remaining // left if left else 0
        alloc[i] = min(sizes[i], share)
        remaining -= alloc[i]
        left -= 1
    return alloc


def pack_pages(sections: list[tuple[str, str, str]], budget: int, page_cap: int) -> str:
    """sections = [(kind, url, text)] in priority order -> '## [kind] url' blocks within budget."""
    sizes = [min(count_tokens(t), page_cap) for _, _, t in sections]
    alloc = fair_share(sizes, budget)
    blocks = []
    for (kind, url, text), a in zip(sections, alloc):
        body = truncate_to_tokens(text, a - 12)
        if body.strip():
            blocks.append(f"## [{kind}] {url}\n{body}")
    return "\n\n".join(blocks)


# ───────────────────────── build ─────────────────────────
L2_ORDER = ("home", "about", "team", "contact", "pricing", "other")
L3_ORDER = ("about", "team", "contact", "home", "pricing", "other")
MULT = {1: 0.75, 2: 1.0, 3: 0.85}


@dataclass
class LayerBuild:
    candidates: Candidates
    matches: PotentialMatches
    layers: list[Layer]
    savings: TokenSavings
    team_lines: list[str] = field(default_factory=list)
    debug: dict[str, str] = field(default_factory=dict)


def _page_url(p: FetchedPage) -> str:
    return p.final_url or p.url


def build_all_layers(pages: list[FetchedPage], domain: str, cfg: ScrapeConfig) -> LayerBuild:
    """Pure function (CPU only): pages -> L0..L3 + token savings. Run it in a thread."""
    good = [p for p in pages if p.status in (PageStatus.OK, PageStatus.LOW_CONTENT) and p.html]
    candidates = extract_candidates((p.html for p in good), domain)
    kinds = {_page_url(p): p.kind for p in good}

    per_page_snips: list[tuple[str, list[Snippet]]] = []
    team_lines: list[str] = []
    l2_src: list[tuple[str, str, str]] = []
    l3_src: list[tuple[str, str, str]] = []
    seen2: set[str] = set()
    seen3: set[str] = set()
    for p in sorted(good, key=lambda p: L2_ORDER.index(p.kind) if p.kind in L2_ORDER else 9):
        url = _page_url(p)
        tree = LexborHTMLParser(p.html)
        snips = meta_snippets(tree, url) if p.kind in ("home", "about") else []
        page_team = jsonld_team_lines(tree)
        _remove(tree, INVISIBLE_TAGS)
        _remove(tree, HIDDEN_SEL + CONSENT_SEL)
        page_team += team_card_lines(tree)                       # before chrome removal
        snips += keyword_snippets(tree, url)
        per_page_snips.append((p.kind, snips))
        team_lines += page_team
        strip_non_team_people(tree)                              # testimonials/investors out of L2/L3
        _remove_chrome(tree)                                     # destructive from here on
        body = tree.body
        if body is None:
            continue
        main = tree.css_first('main, [role="main"]')
        main = main if main is not None and len(_text(main)) > 300 else body
        team_block = ("### Team (structured)\n" + "\n".join(page_team) + "\n") if page_team else ""
        body_md = to_markdown(body)
        main_md = body_md if main is body else to_markdown(main)      # markdownify is the slow part
        l2_src.append((p.kind, url, team_block + "\n".join(clean_markdown(main_md, seen2, True))))
        l3_src.append((p.kind, url, team_block + "\n".join(clean_markdown(body_md, seen3, False))))

    team_lines = _dedupe_contained(team_lines)[:25]
    matches = select_snippets(per_page_snips, cfg.l1_budget - min(300, count_tokens("\n".join(team_lines))))
    l1_text = render_l1(matches, kinds)
    if team_lines:
        l1_text += "\n### team (structured cards)\n" + "\n".join(f"- {t}" for t in team_lines)
    l1_text = truncate_to_tokens(l1_text, cfg.l1_budget)
    l2_text = pack_pages(l2_src, cfg.l2_budget, cfg.l2_page_cap)
    l3_order = sorted(l3_src, key=lambda s: L3_ORDER.index(s[0]) if s[0] in L3_ORDER else 9)
    l3_text = pack_pages(l3_order, cfg.l3_budget, cfg.l3_budget)

    layers: list[Layer] = []
    for level, name, text in ((1, "snippets", l1_text), (2, "main_content", l2_text), (3, "broad_body", l3_text)):
        tokens = count_tokens(text)
        if not text.strip():
            continue
        if layers and tokens < layers[-1].tokens * 1.15 and level == 3:
            continue              # L3 adds <15% over L2: another LLM call would learn nothing new
        layers.append(Layer(level=level, name=name, text=text, tokens=tokens, confidence_mult=MULT[level]))

    savings = TokenSavings(raw_html_tokens=sum(count_tokens(p.html) for p in good))
    debug = {"L0.json": candidates.model_dump_json(indent=2), "L1.txt": l1_text, "L2.txt": l2_text, "L3.txt": l3_text}
    return LayerBuild(candidates, matches, layers, savings, team_lines, debug)


def save_debug(build: LayerBuild, debug_dir: Optional[str], domain: str) -> None:
    """Write each layer to debug/<domain>/ for manual inspection."""
    if not debug_dir:
        return
    out = Path(debug_dir) / domain
    out.mkdir(parents=True, exist_ok=True)
    for name, text in build.debug.items():
        (out / name).write_text(text, encoding="utf-8")
