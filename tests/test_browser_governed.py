"""Browser regression test: the real app in headless Chrome (CDP), real mouse clicks on governed nodes.

Skipped when Chrome or Edge is not installed. The app runs in this process on a mongomock database
with the SIMULATED governed NASA corpus (scripted model) and a second project.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import mongomock
import pytest
from conftest import FakeEmbedder
from governed_fixture import CONFIG, FULL, PAGES, ScriptedText
from kg_fakes import insert_corpus

from src.api.app import create_app
from src.knowledge_repository.kg_store import CONCEPTS
from src.knowledge_repository.metadata import MetadataStore
from src.knowledge_repository.mongodb_store import MongoKnowledgeStore
from src.knowledge_repository.projects import ProjectStore
from src.orchestration.kg_pipeline import KGPipeline

BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            shutil.which("google-chrome") or "", shutil.which("chromium") or ""]
BROWSER = next((path for path in BROWSERS if path and Path(path).is_file()), None)
pytestmark = pytest.mark.skipif(BROWSER is None, reason="no Chrome or Edge for the browser test")


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    import uvicorn
    from src.orchestration import graphify_view
    real_root = graphify_view.GRAPHIFY_ROOT
    graphify_view.GRAPHIFY_ROOT = tmp_path_factory.mktemp("graphify")     # never touch the real output folder
    store = MongoKnowledgeStore(mongomock.MongoClient()["browser"], Path.cwd())
    metadata = MetadataStore(tmp_path_factory.mktemp("meta") / "metadata.json")
    insert_corpus(store, PAGES)
    KGPipeline(store, CONFIG, ScriptedText(), FakeEmbedder()).run(["doc-m", "doc-n"])
    other = ProjectStore(store.database).create("Other")["_id"]
    app = create_app(store=store, metadata=metadata, pipeline_factory=lambda: None, watch_folder=None)
    port = _free_port()
    instance = uvicorn.Server(uvicorn.Config(app, port=port, log_level="warning"))
    threading.Thread(target=instance.run, daemon=True).start()
    for _ in range(100):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1)
            break
        except Exception:
            time.sleep(0.1)
    yield f"http://127.0.0.1:{port}/", store, other
    instance.should_exit = True
    graphify_view.GRAPHIFY_ROOT = real_root


class Page:
    """Minimal CDP client: evaluate JavaScript, send real mouse clicks, record requests and exceptions."""

    def __init__(self, ws):
        self.ws, self.counter, self.pending, self.events = ws, 0, {}, []

    async def reader(self):
        async for raw in self.ws:
            message = json.loads(raw)
            if message.get("id") in self.pending:
                self.pending.pop(message["id"]).set_result(message)
            else:
                self.events.append(message)

    async def send(self, method, **params):
        self.counter += 1
        future = asyncio.get_running_loop().create_future()
        self.pending[self.counter] = future
        await self.ws.send(json.dumps({"id": self.counter, "method": method, "params": params}))
        return await asyncio.wait_for(future, 30)

    async def js(self, body):
        result = await self.send("Runtime.evaluate", expression=f"(async () => {{ {body} }})()", awaitPromise=True,
                                 returnByValue=True)
        return result["result"]["result"].get("value")

    async def click(self, x, y):
        for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
            await self.send("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="left", clickCount=1)

    def requests(self, part):
        return [e["params"]["request"]["url"] for e in self.events
                if e.get("method") == "Network.requestWillBeSent" and part in e["params"]["request"]["url"]]

    def exceptions(self):
        return [e for e in self.events if e.get("method") == "Runtime.exceptionThrown"]


async def _session(url, scenario):
    import websockets
    port = _free_port()
    profile = tempfile.mkdtemp(prefix="km-browser-test-")
    browser = subprocess.Popen([BROWSER, "--headless=new", f"--remote-debugging-port={port}",
                                f"--user-data-dir={profile}", "--no-first-run", "--window-size=1400,1000",
                                "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                targets = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=1))
                target = next(t for t in targets if t["type"] == "page")
                break
            except Exception:
                time.sleep(0.1)
        async with websockets.connect(target["webSocketDebuggerUrl"], max_size=50_000_000) as ws:
            page = Page(ws)
            task = asyncio.create_task(page.reader())
            for domain in ("Runtime", "Network", "Page"):
                await page.send(f"{domain}.enable")
            await page.send("Page.navigate", url=url + "#map")
            await asyncio.sleep(3)
            result = await scenario(page)
            task.cancel()
            return result
    finally:
        browser.kill()
        shutil.rmtree(profile, ignore_errors=True)


WAIT = "await new Promise(r => setTimeout(r, {}));"


def test_clicking_a_governed_node_shows_its_canonical_record_and_never_a_stale_one(server) -> None:
    url, store, other = server
    canonical = store.database[CONCEPTS].find_one({"canonical_name": "NASA"})["_id"]

    async def scenario(page):
        await page.js("const f = document.querySelector('#filter-source'); f.value = 'concept_first'; "
                      "f.dispatchEvent(new Event('change')); " + WAIT.format(3000))
        labels = await page.js("return cy.nodes().map(n => n.data('label'));")
        where = await page.js("const n = cy.nodes().filter(x => x.data('label') === 'NASA'); "
                              "const p = n.renderedPosition(); const r = document.querySelector('#cy')"
                              ".getBoundingClientRect(); return [r.left + p.x, r.top + p.y];")
        await page.click(*where)
        await asyncio.sleep(2.5)
        panel = await page.js("return document.querySelector('#panel').innerText;")
        selected = await page.js("return cy.$(':selected').map(n => n.id());")
        # A concept request still in flight when the project changes must not fill the new project's panel.
        stale = await page.js(f"selectNode({json.dumps(canonical)}); "
                              f"const s = document.querySelector('#project-select'); s.value = {json.dumps(other)}; "
                              "s.dispatchEvent(new Event('change')); " + WAIT.format(2500) +
                              "return document.querySelector('#panel').innerText;")
        extracted = await page.js("const g = document.querySelector('#filter-source'); g.value = 'gliner'; "
                                  "g.dispatchEvent(new Event('change')); " + WAIT.format(2000) +
                                  "return document.querySelector('#graph-info').innerText;")
        return labels, panel, selected, stale, extracted, page.requests("/api/knowledge/concepts/"), page.exceptions()

    labels, panel, selected, stale, extracted, requests, exceptions = asyncio.run(_session(url, scenario))
    assert labels.count("NASA") == 1 and FULL not in labels                    # one canonical node
    assert selected == [canonical]                                             # identified by ID, not label
    assert any(canonical.replace(":", "%3A") in r and "source=concept_first" in r for r in requests)
    for expected in ("NASA", FULL, "entity", "abbreviation defined in the text", f"{FULL} (NASA)",
                     "Oxygen source", "defines", "related_to", "p. 1", "NASA requires two independent oxygen sources"):
        assert expected in panel, expected                                     # rendered from the API response
    assert "NASA" not in stale and "Click a concept" in stale                  # no stale concept after switching
    assert "no concepts yet" in extracted                                      # the other graph keeps its behaviour
    assert exceptions == []


async def _double_click(page, x, y):
    for count in (1, 2):
        await page.send("Input.dispatchMouseEvent", type="mousePressed", x=x, y=y, button="left", clickCount=count)
        await page.send("Input.dispatchMouseEvent", type="mouseReleased", x=x, y=y, button="left", clickCount=count)


def test_explorer_expands_progressively_searches_and_labels_relationships(server) -> None:
    url, store, _ = server
    canonical = store.database[CONCEPTS].find_one({"canonical_name": "NASA"})["_id"]
    position = ("const n = cy.nodes().filter(x => x.data('label') === 'NASA'); const p = n.renderedPosition(); "
                "const r = document.querySelector('#cy').getBoundingClientRect(); return [r.left + p.x, r.top + p.y];")

    async def scenario(page):
        await page.js("const f = document.querySelector('#filter-source'); f.value = 'concept_first'; "
                      "f.dispatchEvent(new Event('change')); " + WAIT.format(3000))
        start = await page.js("return [cy.nodes().length, document.querySelector('#graph-info').innerText, "
                              "document.querySelector('#type-legend').innerText];")
        # Start from NASA alone (as after a search), then let the user's double-click bring in the neighbours.
        await page.js("cy.remove(cy.nodes().filter(x => x.data('label') !== 'NASA')); cy.fit(); " + WAIT.format(300))
        await _double_click(page, *(await page.js(position)))
        await asyncio.sleep(2.5)
        expanded = await page.js("return [cy.nodes().map(n => n.data('label')).sort(), cy.edges().map(e => "
                                 "e.data('label')).sort(), document.querySelector('#graph-note').innerText];")
        await page.click(*(await page.js(position)))
        await asyncio.sleep(2.5)
        selected = await page.js("return [cy.$(':selected').map(n => n.id()), cy.edges('.emphasised-selected').length, "
                                 "cy.edges().map(e => e.style('label')).filter(Boolean).length, "
                                 "!!document.querySelector('#panel [data-expand=\"2\"]'), "
                                 "document.querySelector('#panel .governance').innerText];")
        # Search jumps to a concept that is not on the map: it is added with its neighbours and selected.
        await page.js("cy.remove(cy.nodes().filter(x => x.data('label') === 'Life support system'));")
        await page.js("const i = document.querySelector('#concept-search'); i.value = 'Life support'; "
                      "i.dispatchEvent(new Event('input')); " + WAIT.format(1500) +
                      "document.querySelector('#suggestions li[data-index]').click(); " + WAIT.format(2500))
        searched = await page.js("return [cy.$(':selected').map(n => n.data('label')), "
                                 "document.querySelector('#panel h2').innerText];")
        error = await page.js("const real = window.fetch; window.fetch = () => Promise.reject(new Error('offline')); "
                              "await Explorer.load(); window.fetch = real; "
                              "return [document.querySelector('#graph-state').hidden, "
                              "document.querySelector('#graph-state').innerText];")
        return start, expanded, selected, searched, error, page.exceptions()

    start, expanded, selected, searched, error, exceptions = asyncio.run(_session(url, scenario))
    assert start[0] == 3 and "Showing 3 of 3 concepts" in start[1]
    assert "needs review / candidate" in start[2] and "entity" in start[2]          # type and status legend
    assert expanded[0] == ["Life support system", "NASA", "Oxygen source"]            # added by the double-click
    assert expanded[1] == ["defines", "related to"] and "Added 2 concepts" in expanded[2]
    assert selected[0] == [canonical] and selected[1] == 2 and selected[3]              # emphasised edges, expand action
    assert selected[2] == 0                                                             # no text on any edge
    assert "Status" in selected[4] and "evidence_trace" in selected[4]                 # governance checks shown
    assert searched == [["Life support system"], "Life support system"]
    assert error == [False, "Could not load the graph: offline"]                      # an error, not endless loading
    assert exceptions == []


def test_switching_between_cytoscape_and_graphify_keeps_project_and_shows_the_same_graph(server) -> None:
    pytest.importorskip("graphify")
    url, store, other = server
    canonical = store.database[CONCEPTS].find_one({"canonical_name": "NASA"})["_id"]

    async def scenario(page):
        await page.js("const f = document.querySelector('#filter-source'); f.value = 'concept_first'; "
                      "f.dispatchEvent(new Event('change')); " + WAIT.format(3000))
        await page.js(f"selectNode({json.dumps(canonical)}); " + WAIT.format(2000))
        cytoscape = await page.js("return cy.nodes().map(n => n.id()).sort();")
        await page.js("const v = document.querySelector('#viz-mode'); v.value = 'graphify'; "
                      "v.dispatchEvent(new Event('change')); " + WAIT.format(2000))
        before_build = await page.js("return [document.querySelector('#graphify-pane').hidden, "
                                     "document.querySelector('.map-area').hidden, "
                                     "document.querySelector('#graphify-state').innerText];")
        await page.js("document.querySelector('[data-graphify-build]').click(); " + WAIT.format(15000))
        frame = await page.js(
            "const w = document.querySelector('#graphify-frame').contentWindow; "
            "const raw = w.eval('RAW_NODES'); "
            "return [raw.filter(n => n.file_type === 'concept').map(n => n.label).sort(), "
            "!!w.vis, w.vis ? w.eval('nodesDS.length') : null, "
            "w.vis ? w.eval('[network.body.edges[Object.keys(network.body.edges)[0]].options.font.size, "
            "edgesDS.get().filter(e => e.label || e.title).length, edgesDS.length]') : null, "
            "document.querySelector('#graphify-info').innerText, document.querySelector('#graphify-state').innerText];")
        # A rebuild (same data) must reload the frame: the page shown is the newly rendered one.
        rebuilt = await page.js("const before = document.querySelector('#graphify-frame').getAttribute('src'); "
                                "await GraphifyView.build(); " + WAIT.format(12000) +
                                "return before !== document.querySelector('#graphify-frame').getAttribute('src');")
        await page.js("const v = document.querySelector('#viz-mode'); v.value = 'cytoscape'; "
                      "v.dispatchEvent(new Event('change')); " + WAIT.format(1500))
        back = await page.js("return [document.querySelector('#project-select').value, "
                             "cy.nodes().map(n => n.id()).sort(), cy.$(':selected').map(n => n.id()), "
                             "document.querySelector('#panel h2').innerText, document.querySelector('.map-area').hidden];")
        await page.js("const v = document.querySelector('#viz-mode'); v.value = 'graphify'; "
                      "v.dispatchEvent(new Event('change')); "
                      f"const s = document.querySelector('#project-select'); s.value = {json.dumps(other)}; "
                      "s.dispatchEvent(new Event('change')); " + WAIT.format(2500))
        isolated = await page.js("return [document.querySelector('#graphify-state').innerText, "
                                 "document.querySelector('#graphify-frame').hidden];")
        return cytoscape, before_build, frame, back, isolated, rebuilt, page.exceptions()

    cytoscape, before_build, frame, back, isolated, rebuilt, exceptions = asyncio.run(_session(url, scenario))
    assert rebuilt is True                                                             # a rebuild reloads the view
    assert before_build[0] is False and before_build[1] is True and "not been rendered" in before_build[2]
    labels, vis_loaded, drawn, edge_text, info, state = frame
    print("Graphify page drew its graph with vis-network:", vis_loaded, drawn)
    assert labels == ["Life support system", "NASA", "Oxygen source"]                # same canonical concepts
    if vis_loaded:                                                                     # unpkg.com reachable
        assert drawn == 5 and "3 concepts" in info
        assert edge_text[0] == 0 and edge_text[1] == 0 and edge_text[2] == 6            # edges kept, no text
    else:
        assert "could not load its graph library" in state
    assert back[0] == "default" and back[1] == cytoscape and back[2] == [canonical]    # nothing lost by switching
    assert back[3] == "NASA" and back[4] is False
    assert "governed graph of this project is empty" in isolated[0] and isolated[1] is True   # truthful state
    assert exceptions == []


def test_redesigned_map_inspects_relationships_filters_collapses_and_explains_its_symbols(server) -> None:
    url, _, _ = server

    async def scenario(page):
        await page.js("const f = document.querySelector('#filter-source'); f.value = 'concept_first'; "
                      "f.dispatchEvent(new Event('change')); " + WAIT.format(3000))
        legend = await page.js("return document.querySelector('#legend-panel').innerText "
                               "|| document.querySelector('#legend-panel').textContent;")
        drawn = await page.js("return [cy.nodes().map(n => [n.data('label'), n.style('shape')]), "
                              "document.querySelector('#graph-layout').textContent];")
        # Clicking a line inspects the relationship and its evidence, and only that line gets a label.
        edge = await page.js("const e = cy.edges().filter(x => x.data('relation') === 'defines')[0]; e.emit('tap'); "
                             + WAIT.format(1500) + "return [e.style('label'), "
                             "cy.edges().filter(x => x.style('label')).length, "
                             "document.querySelector('#panel').innerText];")
        # The relationship filter hides other types on the map without a request.
        before = len(page.requests("/api/knowledge/graph/view"))
        filtered = await page.js("const s = document.querySelector('#filter-relation'); s.value = 'defines'; "
                                 "s.dispatchEvent(new Event('change')); " + WAIT.format(300) +
                                 "const r = [[...s.options].map(o => o.value), cy.edges(':visible').length, "
                                 "cy.edges().length, document.querySelector('#graph-filters').textContent]; "
                                 "s.value = ''; s.dispatchEvent(new Event('change')); return r;")
        after = len(page.requests("/api/knowledge/graph/view"))
        # Expand from NASA alone, then collapse: the map is back to what it was.
        folded = await page.js("cy.remove(cy.nodes().filter(x => x.data('label') !== 'NASA')); "
                               "const id = cy.nodes()[0].id(); await Explorer.expand([id], 1); "
                               "const grown = cy.nodes().length; const removed = Explorer.collapse(id); "
                               "return [grown, removed, cy.nodes().map(n => n.data('label'))];")
        layouts = await page.js("const out = []; for (const name of ['hierarchy', 'circle', 'cluster', 'force']) { "
                                "const s = document.querySelector('#filter-layout'); s.value = name; "
                                "s.dispatchEvent(new Event('change')); " + WAIT.format(800) +
                                "out.push(document.querySelector('#graph-layout').textContent); } return out;")
        return legend, drawn, edge, filtered, before == after, folded, layouts, page.exceptions()

    legend, drawn, edge, filtered, no_request, folded, layouts, exceptions = asyncio.run(_session(url, scenario))
    for expected in ("Concept types", "verified", "needs review / candidate", "reviewer decision", "defines",
                     "related to", "dashed line", "thicker line"):
        assert expected in legend, expected
    assert all(shape in ("ellipse", "round-rectangle", "pentagon", "diamond", "hexagon", "triangle", "tag")
               for _, shape in drawn[0]) and "layout" in drawn[1]
    assert edge[0] == "defines" and edge[1] == 1                                   # only the selected line
    panel = edge[2].lower()                                                        # headings are upper-cased by CSS
    assert "relationship" in panel and "defines" in panel and "evidence" in panel and "p. 1" in panel
    assert filtered[0][0] == "" and "defines" in filtered[0] and filtered[1] < filtered[2]
    assert "relationship: defines" in filtered[3] and no_request                    # filtered on the map only
    assert folded[0] == 3 and folded[1] == 2 and folded[2] == ["NASA"]
    assert [text.split(" layout")[0] for text in layouts] == ["Hierarchical", "Circular", "Cluster-based", "Force-directed"]
    assert exceptions == []
