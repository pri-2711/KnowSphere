"""Graphify view of the knowledge graph: the adapter, a real `graphify cluster-only` run, shared data with the
Cytoscape explorer, project isolation and the API. The corpus is the SIMULATED governed NASA corpus (scripted
extraction model); Graphify itself runs for real (no LLM: API keys are removed from its environment)."""

from __future__ import annotations

import json
import re

import pytest
from conftest import FakeEmbedder
from fastapi.testclient import TestClient
from governed_fixture import CONFIG, FULL, PAGES, ScriptedText
from kg_fakes import insert_corpus

from src.api.app import create_app
from src.knowledge_repository.kg_store import CONCEPTS, RELATIONSHIPS
from src.orchestration import graphify_view
from src.orchestration.kg_pipeline import KGPipeline
from src.orchestration.services import KnowledgeApplication, NotFound

pytest.importorskip("graphify")


@pytest.fixture
def app(store, metadata, tmp_path, monkeypatch):
    monkeypatch.setattr(graphify_view, "GRAPHIFY_ROOT", tmp_path / "graphify")
    insert_corpus(store, PAGES)
    KGPipeline(store, CONFIG, ScriptedText(), FakeEmbedder()).run(["doc-m", "doc-n"])
    return KnowledgeApplication(store, metadata, lambda: None)


def _graph(app, document_id=None):
    export = app.graph_export("default", "concept_first", document_id)
    titles = {"doc-m": "Doc M", "doc-n": "Doc N"}
    return export, graphify_view.to_node_link(export, titles)


def test_adapter_keeps_canonical_ids_aliases_provenance_and_relationship_types(app, store) -> None:
    export, graph = _graph(app)
    concepts = [n for n in graph["nodes"] if n["file_type"] == "concept"]
    assert all(re.fullmatch(r"[a-z0-9_]+", n["id"]) for n in graph["nodes"])       # Graphify's id rule
    nasa = [n for n in concepts if n["label"] == "NASA"]
    assert len(nasa) == 1 and not [n for n in concepts if n["label"] == FULL]       # one canonical node
    stored = store.database[CONCEPTS].find_one({"canonical_name": "NASA"})
    assert nasa[0]["knowpal_id"] == stored["_id"] and nasa[0]["id"] == graphify_view.graphify_id(stored["_id"])
    assert nasa[0]["aliases"] == [FULL] and nasa[0]["status"] == stored["knowledge_status"]
    assert [d["pages"] for d in nasa[0]["documents"]] == [[1], [1]]
    assert nasa[0]["source_file"] == "Doc M p. 1; Doc N p. 1"
    assert {q["quote"] for q in nasa[0]["evidence"]} == {
        "The National Aeronautics and Space Administration (NASA) funds research",
        "NASA requires two independent oxygen sources"}
    relations = [l for l in graph["links"] if l["relation"] != "mentioned_in"]
    assert sorted(l["relation"] for l in relations) == ["defines", "related_to"]
    assert {l["knowpal_id"] for l in relations} == {r["_id"] for r in store.database[RELATIONSHIPS].find()}
    assert all(l["confidence"] == "EXTRACTED" and l["evidence"] for l in relations)  # quoted by the model
    mentions = [l for l in graph["links"] if l["relation"] == "mentioned_in"]
    assert len(mentions) == 4 and {l["source_location"] for l in mentions} == {"p. 1"}   # concept to document, pages
    assert graphify_view.fingerprint(graph) == graphify_view.fingerprint(_graph(app)[1])   # deterministic


def test_graphify_renders_the_same_graph_the_cytoscape_explorer_shows(app, store) -> None:
    before = {name: store.database[name].count_documents({}) for name in store.database.list_collection_names()}
    record = app.graphify_build("default", "concept_first")
    assert record["concepts"] == 3 and record["nodes"] == 5                         # 3 concepts + 2 documents
    folder = graphify_view.output_dir("default", "concept_first", None) / "graphify-out"
    assert (folder / "graph.html").is_file() and (folder / "GRAPH_REPORT.md").is_file()
    rendered = json.loads((folder / "graph.json").read_text(encoding="utf-8"))
    graphify_ids = {n["knowpal_id"] for n in rendered["nodes"] if n.get("file_type") == "concept"}
    cytoscape_ids = {n["id"] for n in app.graph_view("default", "concept_first", limit=1000)["nodes"]}
    assert graphify_ids == cytoscape_ids                                           # one graph, two views
    assert all("community" in n for n in rendered["nodes"])                         # clustered by Graphify itself
    html = (folder / "graph.html").read_text(encoding="utf-8")
    assert "NASA" in html and "Oxygen source" in html and FULL not in re.findall(r'"label": "([^"]+)"', html)
    assert html.count("KnowPal: no text on edges") == 1 and html.rfind("KnowPal: no text") > html.rfind("new vis.Network")
    assert graphify_view.hide_edge_text(html) == html                                  # applied once only
    assert sorted(l["relation"] for l in rendered["links"] if l["relation"] != "mentioned_in") == [
        "defines", "related_to"]                                                       # relations kept in the data
    after = {name: store.database[name].count_documents({}) for name in store.database.list_collection_names()}
    assert after == before                                                          # no record written
    assert app.graphify_status("default", "concept_first")["stale"] is False
    oxygen = store.database[CONCEPTS].find_one({"canonical_name": "Oxygen source"})["_id"]
    app.adjudicate("default", oxygen, "ana", "reject", "not a concept")              # the knowledge changes
    assert app.graphify_status("default", "concept_first")["stale"] is True


def test_document_filter_and_project_isolation(app, store) -> None:
    export, graph = _graph(app, "doc-m")
    assert {n["label"] for n in graph["nodes"] if n["file_type"] == "concept"} == {"NASA", "Oxygen source"}
    assert app.graphify_build("default", "concept_first", "doc-m")["concepts"] == 2
    other = app.create_project("Other")["id"]
    assert app.graphify_status(other, "concept_first")["built"] is False
    with pytest.raises(NotFound):
        app.graphify_file(other, "graph.html", "concept_first")                     # nothing of another project
    with pytest.raises(NotFound):
        app.graphify_status(other, "concept_first", "doc-m")                         # its document is not theirs
    with pytest.raises(ValueError):
        app.graphify_build(other, "concept_first")                                   # an empty graph is not rendered


def test_api_builds_and_serves_the_graphify_view(app, store, metadata) -> None:
    with TestClient(create_app(store=store, metadata=metadata, pipeline_factory=lambda: None,
                               watch_folder=None)) as client:
        assert client.get("/api/graphify/status", params={"source": "concept_first"}).json()["built"] is False
        assert client.get("/api/graphify/graph.html", params={"source": "concept_first"}).status_code == 404
        built = client.post("/api/graphify/build", params={"source": "concept_first"}).json()
        assert built["concepts"] == 3
        page = client.get("/api/graphify/graph.html", params={"source": "concept_first"})
        assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
        assert "vis-network" in page.text and "NASA" in page.text
        assert client.get("/api/graphify/GRAPH_REPORT.md", params={"source": "concept_first"}).status_code == 200
        assert client.get("/api/graphify/secrets.txt").status_code == 404
        export = client.get("/api/knowledge/graph/export", params={"source": "concept_first"}).json()
        assert [c["label"] for c in export["concepts"] if c["label"] == "NASA"] == ["NASA"]
        assert export["concepts"][0]["evidence"] and export["relationships"][0]["evidence"]


def test_a_view_rendered_by_an_older_version_is_reported_out_of_date(app) -> None:
    app.graphify_build("default", "concept_first")
    assert app.graphify_status("default", "concept_first")["stale"] is False
    path = graphify_view.output_dir("default", "concept_first", None) / "graphify-out" / "knowpal_view.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record.pop("render_version")                                 # as written before edge text was hidden
    path.write_text(json.dumps(record), encoding="utf-8")
    assert app.graphify_status("default", "concept_first")["stale"] is True
