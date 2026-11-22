"""Graphify view of KnowPal's knowledge graph (not of the source code).

Graphify (graphifyy) turns a ``graph.json`` in NetworkX node-link format into an interactive vis-network page
(``graph.html``) and a report (``GRAPH_REPORT.md``) with its ``cluster-only`` command, which is the documented
way to re-render an existing graph without extracting anything. This module is the adapter:

    KnowPal repository -> GovernedGraph.export (the same object the Cytoscape explorer reads)
        -> Graphify node-link graph.json -> `graphify cluster-only --no-label` -> graph.html, GRAPH_REPORT.md

Mapping:
- a concept is a node with ``file_type`` "concept"; its id is the canonical concept ID made safe for
  Graphify's id rule (lowercase word characters only: ``concept:9f6b...`` -> ``kp_concept_9f6b...``); the
  original ID is kept as ``knowpal_id``. Aliases, type, governance status, evidence quotes, claims and page
  references are node attributes (Graphify keeps them in graph.json; its viewer shows label, type, source and
  neighbours);
- ``source_file`` is the provenance its viewer shows: "<document> p. 3, 5; <document> p. 1";
- each document is a node (``file_type`` "document") linked to its concepts by ``mentioned_in`` edges whose
  ``source_location`` lists the pages;
- a relationship is an edge with its KnowPal type as ``relation``: EXTRACTED (confidence 1.0) when a model or
  person quoted it, INFERRED (0.75, Graphify's "reasonable inference") for co-occurrence edges.

Edge text: Graphify's renderer labels every edge with its relation and has no option to turn that off, so
the build appends a small script to the generated graph.html (after Graphify's own code) that sets the edge
font size to 0 and clears the edge hover text. graph.json keeps every relation unchanged.

Nothing is written to the database. Output goes to ``output/graphify/<project>/<source>/<document or all>/``.
Graphify runs without an LLM: API keys are removed from its environment and community labels stay generic.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import OUTPUT_DIR

GRAPHIFY_ROOT = OUTPUT_DIR / "graphify"
RENDER_VERSION = 2          # 2: no edge text. A view rendered by an older version is reported as out of date.
_LLM_KEYS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "DEEPSEEK_API_KEY",
             "MOONSHOT_API_KEY", "KIMI_API_KEY", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")
_CO_OCCURRENCE = {"cooccurrence", "gliner"}


class GraphifyUnavailable(RuntimeError):
    """The graphify package is not installed in this environment."""


def graphify_id(knowpal_id: str) -> str:
    """Graphify ids are lowercase word characters; canonical IDs map one to one (hashes are lowercase hex)."""
    return "kp_" + re.sub(r"[^0-9a-z_]", "_", knowpal_id.lower())


def _safe(value: str) -> str:
    return re.sub(r"[^0-9a-zA-Z_.-]", "_", value)[:80] or "all"


def output_dir(project_id: str, source: str, document_id: str | None) -> Path:
    return GRAPHIFY_ROOT / _safe(project_id) / _safe(source) / _safe(document_id or "all")


def _pages(pages: dict[str, list[int]], titles: dict[str, str], limit: int = 4) -> str:
    parts = [f"{titles.get(doc, doc[:12])} p. {', '.join(map(str, numbers[:8]))}" for doc, numbers in pages.items()]
    return "; ".join(parts[:limit]) + (f"; +{len(parts) - limit} more" if len(parts) > limit else "")


def to_node_link(export: dict[str, Any], titles: dict[str, str]) -> dict[str, Any]:
    """KnowPal export -> Graphify node-link graph (undirected, like Graphify's own graphs)."""
    nodes, links = [], []
    for concept in export["concepts"]:
        nodes.append({
            "id": graphify_id(concept["id"]), "label": concept["label"], "file_type": "concept",
            "source_file": _pages(concept["pages"], titles), "source_location": None,
            "knowpal_id": concept["id"], "concept_type": concept["type"], "status": concept["status"],
            "standing": concept["standing"], "aliases": concept["aliases"], "description": concept["description"],
            "documents": [{"id": doc, "title": titles.get(doc, doc), "pages": pages}
                          for doc, pages in concept["pages"].items()],
            "evidence": concept["evidence"], "claims": concept["claims"], "uncertainty": concept["uncertainty"],
            "project_id": export["project_id"], "graph_source": export["source"],
        })
    documents = sorted({doc for concept in export["concepts"] for doc in concept["pages"]})
    for doc in documents:
        nodes.append({"id": graphify_id(f"document:{doc}"), "label": titles.get(doc, doc), "file_type": "document",
                      "source_file": titles.get(doc, doc), "source_location": None, "knowpal_id": doc,
                      "project_id": export["project_id"], "graph_source": export["source"]})
    for relationship in export["relationships"]:
        inferred = (relationship.get("method") or "") in _CO_OCCURRENCE
        first = (relationship.get("evidence") or [{}])[0]
        links.append({
            "source": graphify_id(relationship["source"]), "target": graphify_id(relationship["target"]),
            "relation": relationship["relation"], "confidence": "INFERRED" if inferred else "EXTRACTED",
            "confidence_score": 0.75 if inferred else 1.0, "weight": max(1.0, relationship["weight"]),
            "source_file": titles.get(first.get("document_id"), first.get("document_id") or ""),
            "source_location": f"p. {first['page_number']}" if first.get("page_number") else None,
            "knowpal_id": relationship["id"], "status": relationship["status"], "evidence": relationship["evidence"],
            "_src": graphify_id(relationship["source"]), "_tgt": graphify_id(relationship["target"]),
        })
    for concept in export["concepts"]:
        for doc, pages in concept["pages"].items():
            links.append({"source": graphify_id(concept["id"]), "target": graphify_id(f"document:{doc}"),
                          "relation": "mentioned_in", "confidence": "EXTRACTED", "confidence_score": 1.0,
                          "weight": 1.0, "source_file": titles.get(doc, doc),
                          "source_location": "p. " + ", ".join(map(str, pages)) if pages else None})
    return {"directed": False, "multigraph": False,
            "graph": {"name": f"KnowPal knowledge graph ({export['project_id']}, {export['source']})"},
            "nodes": nodes, "links": links, "hyperedges": []}


EDGE_TEXT_OFF = """
<script>
/* KnowPal: no text on edges (the relationship type stays in graph.json and in KnowPal's concept panel). */
(function () {
  if (typeof network === "undefined" || typeof edgesDS === "undefined") return;
  network.setOptions({ edges: { font: { size: 0 } } });
  edgesDS.update(edgesDS.get().map(function (edge) { return { id: edge.id, label: "", title: "" }; }));
})();
</script>
"""


def hide_edge_text(html: str) -> str:
    """Append EDGE_TEXT_OFF once, before the last </body> (idempotent)."""
    if "KnowPal: no text on edges" in html:
        return html
    position = html.rfind("</body>")
    if position < 0:
        raise RuntimeError("graph.html has no </body>: unexpected Graphify output")
    return html[:position] + EDGE_TEXT_OFF + html[position:]


def fingerprint(graph: dict[str, Any]) -> str:
    """Changes when a concept, alias, status or relationship changes (not when only the time of export does)."""
    digest = hashlib.sha256()
    for node in sorted(graph["nodes"], key=lambda n: n["id"]):
        digest.update(json.dumps([node["id"], node["label"], node.get("status"), node.get("aliases")],
                                 sort_keys=True, default=str).encode())
    for link in sorted(graph["links"], key=lambda l: (l["source"], l["target"], l["relation"])):
        digest.update(json.dumps([link["source"], link["target"], link["relation"], link.get("status")]).encode())
    return digest.hexdigest()


def build(graph: dict[str, Any], folder: Path, timeout: int = 600) -> dict[str, Any]:
    """Write graph.json and let Graphify render it. Returns the build record (also saved as knowpal_view.json)."""
    try:
        import graphify  # noqa: F401
    except ImportError as exc:
        raise GraphifyUnavailable("graphify is not installed (pip install graphifyy)") from exc
    out = folder / "graphify-out"
    out.mkdir(parents=True, exist_ok=True)
    (out / "graph.json").write_text(json.dumps(graph, ensure_ascii=False, default=str), encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if key not in _LLM_KEYS}
    env["PYTHONIOENCODING"] = "utf-8"
    started = time.perf_counter()
    result = subprocess.run([sys.executable, "-m", "graphify", "cluster-only", str(folder), "--no-label"],
                            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
                            timeout=timeout, cwd=str(folder))
    if result.returncode != 0 or not (out / "graph.html").is_file():
        raise RuntimeError(f"graphify cluster-only failed ({result.returncode}): "
                           f"{(result.stderr or result.stdout)[-600:]}")
    page = out / "graph.html"
    page.write_text(hide_edge_text(page.read_text(encoding="utf-8")), encoding="utf-8")
    rendered = json.loads((out / "graph.json").read_text(encoding="utf-8"))
    record = {"built_at": datetime.now(timezone.utc).isoformat(), "seconds": round(time.perf_counter() - started, 1),
              "fingerprint": fingerprint(graph), "nodes": len(rendered["nodes"]),
              "links": len(rendered.get("links", [])), "concepts": sum(1 for n in graph["nodes"]
                                                                       if n["file_type"] == "concept"),
              "communities": len({n.get("community") for n in rendered["nodes"]}),
              "graphify_output": result.stdout.strip().splitlines()[-1:] if result.stdout else [],
              "edge_text": "hidden", "render_version": RENDER_VERSION}
    (out / "knowpal_view.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    return record


def read_record(folder: Path) -> dict[str, Any] | None:
    path = folder / "graphify-out" / "knowpal_view.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
