// Graphify View: KnowPal's knowledge graph rendered by Graphify (graph.html from `graphify cluster-only`).
// The page is built on the server from the same governed export the Cytoscape explorer reads
// (GET /api/knowledge/graph/export -> output/graphify/<project>/<source>/<document>/graphify-out/graph.html)
// and shown here in a frame. Project, graph source and document filter are the map's own controls.
// Loaded before app.js; uses its helpers (api, scoped, $, graphSource, escapeHtml) only when called.
"use strict";

const GraphifyView = (() => {
  let request = 0;

  const params = () => {
    const query = new URLSearchParams({ source: graphSource() });
    const documentId = $("#filter-document").value;
    if (documentId) query.set("document_id", documentId);
    return query;
  };

  function message(kind, html) {
    const box = $("#graphify-state");
    box.hidden = !html;
    box.className = `graphify-state ${kind}`;
    box.innerHTML = html || "";
  }

  function frame(url) {
    const iframe = $("#graphify-frame");
    iframe.hidden = !url;
    if (!url) { iframe.onload = null; iframe.removeAttribute("src"); return; }
    iframe.onload = () => {
      if (iframe.hidden || iframe.getAttribute("src") !== url) return;   // a later view replaced this one
      // Graphify's page loads vis-network from unpkg.com; without it the frame stays blank.
      let drawn = false;
      try { drawn = !!(iframe.contentWindow && iframe.contentWindow.vis); } catch (e) { drawn = false; }
      if (!drawn) message("error", "Graphify's page could not load its graph library (vis-network from unpkg.com). "
                                   + "It needs an internet connection; the Cytoscape Explorer works offline.");
    };
    if (iframe.getAttribute("src") !== url) iframe.setAttribute("src", url);
  }

  async function refresh() {
    const ticket = ++request;
    const project = currentProject;
    message("loading", "Checking the Graphify view…");
    let status;
    try {
      status = await api(`/api/graphify/status?${params()}`);
    } catch (e) {
      if (ticket !== request) return;
      frame(null);
      message("error", e.message === "Not Found"
        ? "The server does not have the Graphify endpoints (/api/graphify/status answered 404): it is running an "
          + "older version of KnowPal. Restart it (uvicorn src.api.app:app --port 8000) and reload this page."
        : `Could not check the Graphify view: ${escapeHtml(e.message)}`);
      return;
    }
    if (ticket !== request || project !== currentProject) return;
    const info = $("#graphify-info");
    if (!status.built) {
      frame(null);
      info.textContent = "";
      message("empty", status.concepts_now
        ? `This graph (${status.concepts_now} concepts) has not been rendered with Graphify yet.
           <button type="button" class="primary small" data-graphify-build>Build Graphify view</button>`
        : graphSource() === "concept_first"
          ? "The governed graph of this project is empty: no concept-first extraction has run yet "
            + "(python -m src.api.kg_cli --all). Choose \"Extracted mentions\" to see the GLiNER graph."
          : "This graph has no concepts yet, so there is nothing for Graphify to show.");
      return;
    }
    info.innerHTML = `Graphify view of ${status.concepts} concepts, ${status.nodes - status.concepts} documents and
      ${status.links} links, ${status.communities} communities found by Graphify. Built ${escapeHtml(String(status.built_at).slice(0, 19).replace("T", " "))} UTC
      in ${status.seconds} s. <a href="${scoped(`/api/graphify/graph.html?${params()}`)}" target="_blank" rel="noopener">Open full page</a>
      · <a href="${scoped(`/api/graphify/GRAPH_REPORT.md?${params()}`)}" target="_blank" rel="noopener">Graphify report</a>
      · <button type="button" class="small" data-graphify-build>Rebuild</button>`;
    message(status.stale ? "stale" : "ready", status.stale
      ? `The knowledge changed since this view was built (now ${status.concepts_now} concepts).
         <button type="button" class="primary small" data-graphify-build>Rebuild</button>` : "");
    // The build time is part of the URL, so every rebuild reloads the frame (also when the data did not change,
    // e.g. after a new render version); the same build keeps the same URL and is not reloaded needlessly.
    frame(scoped(`/api/graphify/graph.html?${params()}&built=${encodeURIComponent(status.built_at)}`));
  }

  async function build() {
    const ticket = ++request;
    message("loading", "Rendering the knowledge graph with Graphify (a few seconds)…");
    try {
      await api(`/api/graphify/build?${params()}`, { method: "POST" });
    } catch (e) {
      if (ticket === request) message("error", `Graphify could not render the graph: ${escapeHtml(e.message)}`);
      return;
    }
    if (ticket === request) refresh();
  }

  function setup() {
    document.addEventListener("click", (event) => {
      if (event.target.closest("[data-graphify-build]")) build();
    });
  }

  return { refresh, build, setup };
})();
