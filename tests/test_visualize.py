"""The rendered graph must contain every node and the escalation self-loop."""
from src.visualize import get_mermaid, render_graph


def test_mermaid_has_all_nodes_and_loop():
    m = get_mermaid()
    for node in ("discover_pages", "fetch_pages", "build_layers", "extract_layer",
                 "linkedin_search", "finalize"):
        assert node in m
    assert "extract_layer -.-> extract_layer" in m
    assert "build_layers -.-> finalize" in m      # no-layers guard edge


def test_render_offline_formats(tmp_path):
    written = render_graph(tmp_path, ["mmd", "html"])
    assert set(written) == {"mmd", "html"}
    assert "mermaid" in (tmp_path / "graph.html").read_text(encoding="utf-8")
