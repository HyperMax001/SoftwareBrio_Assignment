"""Render the LangGraph state graph to Mermaid / HTML / PNG for docs and the Loom.

Usage:
    python -m src.visualize                    # writes docs/graph.mmd + docs/graph.html + docs/graph.png
    python -m src.visualize --formats mmd html # offline only (no network)

Only the graph *topology* (node names + edges) is rendered; nodes are never executed,
so this works even while node bodies are stubs.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

from .graph import build_graph

_FORMATS = ("mmd", "html", "png")  # no ASCII: grandalf cannot lay out the extract_layer self-loop

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Lead Enrichment Agent - LangGraph</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 2rem; background: #fafafa; color: #222; }}
  h1 {{ font-size: 1.2rem; }}
  .mermaid {{ background: #fff; padding: 1rem; border: 1px solid #ddd; border-radius: 8px; }}
</style>
</head>
<body>
<h1>Lead Enrichment Agent &mdash; LangGraph state graph</h1>
<pre class="mermaid">
{mermaid}
</pre>
<script type="module">
  import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs";
  mermaid.initialize({{ startOnLoad: true, theme: "default" }});
</script>
</body>
</html>
"""


def get_mermaid() -> str:
    """Return the compiled graph as Mermaid source (conditional edges are dashed)."""
    return build_graph().get_graph().draw_mermaid()


def _write_png(path: Path) -> None:
    """Render PNG via LangGraph's default renderer (mermaid.ink web API: sends only the graph topology)."""
    png = build_graph().get_graph().draw_mermaid_png()
    path.write_bytes(png)


def render_graph(out_dir: str | Path = "docs", formats: Iterable[str] = ("mmd", "html", "png")) -> dict[str, Path]:
    """Write the graph in each requested format to `out_dir`.

    Never raises for a single failing format (e.g. PNG while offline):
    the failure is printed and the other formats are still written.
    Returns {format: written_path} for the formats that succeeded.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mermaid = get_mermaid()
    written: dict[str, Path] = {}

    for fmt in formats:
        if fmt not in _FORMATS:
            print(f"[visualize] unknown format '{fmt}', skipping (choose from {_FORMATS})")
            continue
        path = out / f"graph.{fmt}"
        try:
            if fmt == "mmd":
                path.write_text(mermaid, encoding="utf-8")
            elif fmt == "html":
                path.write_text(_HTML_TEMPLATE.format(mermaid=mermaid), encoding="utf-8")
            elif fmt == "png":
                _write_png(path)
            written[fmt] = path
        except Exception as e:  # one format failing must not stop the others
            print(f"[visualize] {fmt} failed: {type(e).__name__}: {e}")
    return written


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description="Render the agent's LangGraph to files.")
    ap.add_argument("--out-dir", default="docs")
    ap.add_argument("--formats", nargs="+", default=["mmd", "html", "png"], choices=_FORMATS)
    args = ap.parse_args()
    for fmt, path in render_graph(args.out_dir, args.formats).items():
        print(f"[visualize] {fmt:5s} -> {path}")


if __name__ == "__main__":
    main()
