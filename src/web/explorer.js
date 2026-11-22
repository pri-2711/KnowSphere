// Knowledge graph explorer: progressive, governed exploration of the project's knowledge graph (Cytoscape).
//
// The map starts with the most connected concepts that pass the filters (GET /api/knowledge/graph/view) and
// grows on demand: double-click a node, or use the panel's expand buttons, to add its neighbours one or more
// levels deep (POST /api/knowledge/graph/expand, at most EXPAND_LIMIT new concepts per step). Collapse removes
// again what an expansion added. Node identity is the canonical concept ID from the repository; labels are only
// for display. Both graph sources ("Extracted mentions" and "Governed concepts") use the same API.
//
// How the map looks (styles, layouts, labels, clusters, legend) is in graph-view.js. Nothing is loaded up front:
// the browser only holds what the user has asked to see (at most MAX_NODES concepts).
// Loaded before app.js; uses its helpers (api, $, cy, selectNode, graphSource, Types) only when called.
"use strict";

const Explorer = (() => {
  const MAX_NODES = 1200;
  const EXPAND_LIMIT = 40;
  const STATUS_LABEL = { verified: "verified", corroborated: "corroborated", adjudicated: "adjudicated",
                         needs_review: "needs review", candidate: "candidate (not validated)" };
  let loadTicket = 0;
  let edgeTicket = 0;
  let lastTotals = null;
  let lastMs = null;
  const expanded = new Set();

  // ---------------------------------------------------------------- state shown over the graph
  function state(kind, message) {
    const box = $("#graph-state");
    if (!box) return;
    box.hidden = kind === "ready";
    box.className = `graph-state ${kind}`;
    box.textContent = message || "";
    if ((kind === "empty" || kind === "error") && message) $("#graph-info").textContent = message;
  }

  function filters() {
    const value = (selector) => ($(selector) && $(selector).value) || "";
    return { source: graphSource(), document_id: value("#filter-document"), type: value("#filter-type"),
             status: value("#filter-status"), relation: value("#filter-relation"),
             min_weight: value("#filter-weight") || "0", limit: value("#filter-limit") || "150" };
  }

  // ---------------------------------------------------------------- elements
  function nodeElement(node, origin) {
    const style = Types.style(node.type);        // colour and shape both come from types.js
    return { group: "nodes", data: { ...node, color: style.color, border: style.border, shape: Types.shape(node.type),
                                     size: 16 + 30 * Math.sqrt(Math.min(1, (node.degree || 0) / 25)),
                                     origin: origin || null },
             classes: `status-${node.status}` };
  }

  function edgeElement(edge) {
    return { group: "edges", data: { ...edge, relation: edge.relation, label: edge.label },
             classes: GraphView.edgeClasses(edge) };
  }

  function addElements(nodes, edges, anchor) {
    const fresh = nodes.filter((n) => cy.getElementById(n.id).empty());
    const around = anchor && cy.getElementById(anchor).nonempty() ? cy.getElementById(anchor).position() : null;
    let added = cy.collection();
    cy.batch(() => {
      added = cy.add(fresh.map((node, index) => {
        const element = nodeElement(node, around ? anchor : null);
        if (around) {                                   // start new neighbours in a ring around the expanded node
          const angle = (2 * Math.PI * index) / Math.max(fresh.length, 1);
          const radius = 90 + 5 * fresh.length;
          element.position = { x: around.x + radius * Math.cos(angle), y: around.y + radius * Math.sin(angle) };
        } else {                                        // a deterministic spiral: never all nodes on one point
          const angle = index * 2.39996;                // the golden angle
          const radius = 28 * Math.sqrt(index + 1);
          element.position = { x: radius * Math.cos(angle), y: radius * Math.sin(angle) };
        }
        return element;
      }));
      cy.add(edges.filter((e) => cy.getElementById(e.id).empty() && cy.getElementById(e.source).nonempty()
                                 && cy.getElementById(e.target).nonempty()).map(edgeElement));
    });
    return added;
  }

  // ---------------------------------------------------------------- loading
  async function load(focus) {
    const ticket = ++loadTicket;
    const project = currentProject;
    const f = filters();
    state("loading", "Loading the graph…");
    const params = new URLSearchParams({ source: f.source, limit: f.limit, min_weight: f.min_weight });
    for (const key of ["document_id", "type", "status"]) if (f[key]) params.set(key, f[key]);
    let data;
    try {
      data = await api(`/api/knowledge/graph/view?${params}`);
    } catch (e) {
      if (ticket === loadTicket) state("error", `Could not load the graph: ${e.message}`);
      return;
    }
    if (ticket !== loadTicket || project !== currentProject) return;     // a newer load or another project
    cy.elements().remove();
    expanded.clear();
    lastTotals = data;
    lastMs = data.took_ms;
    addElements(data.nodes, data.edges);
    refresh();
    if (cy.nodes().length) {
      try {
        await GraphView.layout();
      } catch (e) {                                   // shown, not hidden: the map would be unreadable
        state("error", `Could not lay out the graph: ${e.message}`);
        return;
      }
    }
    fillTypes(data.types);
    stats();                                          // the state below may replace the summary line
    if (data.total_nodes === 0) {
      state("empty", data.source === "concept_first"
        ? "The governed graph of this project is empty: no concept-first extraction has run yet (python -m src.api.kg_cli --all). Choose \"Extracted mentions\" to see the GLiNER graph."
        : "This project has no concepts yet: add documents on the Documents screen.");
    } else if (!data.nodes.length) {
      state("empty", "No concept matches these filters.");
    } else {
      state("ready");
    }
    if (focus) await focusNode(focus);
  }

  // Everything that depends on the whole map: hubs, parallel edges, clusters, the relationship filter.
  function refresh() {
    GraphView.prepare();
    fillRelations();
    applyRelationFilter();
  }

  async function expand(conceptIds, hops = 1) {
    const ids = conceptIds.filter(Boolean);
    if (!ids.length) return;
    if (cy.nodes().length >= MAX_NODES) {
      note(`The map shows ${cy.nodes().length} concepts, the most it draws at once. Collapse, reset or filter to explore further.`);
      return;
    }
    const project = currentProject;
    const f = filters();
    note(`Expanding ${hops} level${hops > 1 ? "s" : ""}…`);
    let data;
    try {
      data = await api("/api/knowledge/graph/expand", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ concepts: ids, source: f.source, hops, document_id: f.document_id || null,
                               type: f.type || null, status: f.status || null,
                               visible: cy.nodes().map((n) => n.id()),
                               limit: Math.min(EXPAND_LIMIT * hops, MAX_NODES - cy.nodes().length) }) });
    } catch (e) {
      note(`Could not expand: ${e.message}`);
      return;
    }
    if (project !== currentProject) return;
    addElements(data.start, [], null);                // a searched concept that was not on the map yet
    const added = addElements(data.nodes, data.edges, ids[0]);
    ids.forEach((id) => expanded.add(id));
    lastMs = data.took_ms;
    refresh();
    if (added.length) {
      // What the user saw stays where it was; the new neighbours settle around the concept they came from.
      await GraphView.settle(added);
      const origin = cy.getElementById(ids[0]);
      cy.animate({ fit: { eles: origin.nonempty() ? origin.closedNeighborhood() : added, padding: 50 }, duration: 300 });
    }
    fillTypes(lastTotals ? lastTotals.types : []);
    state(cy.nodes().length ? "ready" : "empty", "No concept matches these filters.");
    stats();
    const more = data.more > 0 ? ` ${data.more} more neighbour${data.more > 1 ? "s" : ""} not shown: expand again.` : "";
    note(added.length ? `Added ${added.length} concept${added.length > 1 ? "s" : ""}.${more}`
                      : `No further neighbours${f.status || f.type || f.document_id ? " under the current filters" : ""}.`);
    return added;
  }

  // Removes what expanding this concept added (and what expanding those added), but never the concept itself,
  // the starting view, or the selected concept.
  function collapse(conceptId) {
    const removed = new Set();
    let frontier = [conceptId];
    while (frontier.length) {
      const next = [];
      cy.nodes().forEach((n) => {
        if (frontier.includes(n.data("origin")) && !removed.has(n.id()) && n.id() !== conceptId && !n.selected()) {
          removed.add(n.id());
          next.push(n.id());
        }
      });
      frontier = next;
    }
    if (!removed.size) { note("Nothing to collapse: this concept's neighbours belong to the starting view."); return 0; }
    cy.remove(cy.nodes().filter((n) => removed.has(n.id())));
    expanded.delete(conceptId);
    removed.forEach((id) => expanded.delete(id));
    refresh();
    fillTypes(lastTotals ? lastTotals.types : []);
    stats();
    note(`Collapsed ${removed.size} concept${removed.size > 1 ? "s" : ""}.`);
    return removed.size;
  }

  async function focusNode(conceptId) {
    if (cy.getElementById(conceptId).empty()) await expand([conceptId], 1);
    if (cy.getElementById(conceptId).nonempty()) {
      cy.animate({ center: { eles: cy.getElementById(conceptId) }, zoom: Math.max(cy.zoom(), 1.1), duration: 300 });
    }
    selectNode(conceptId);
  }

  // ---------------------------------------------------------------- relationship type filter (on the map only)
  function fillRelations() {
    const select = $("#filter-relation");
    if (!select) return;
    const present = [...new Set(cy.edges().map((e) => e.data("relation")))].sort();
    const current = select.value;
    const options = present.map((r) => `<option value="${escapeHtml(r)}">${escapeHtml(r.replace(/_/g, " "))}</option>`).join("");
    const html = `<option value="">All relationship types</option>${options}`;
    if (select.dataset.html !== html) { select.innerHTML = html; select.dataset.html = html; }
    select.value = present.includes(current) ? current : "";
  }

  function applyRelationFilter() {
    const relation = ($("#filter-relation") && $("#filter-relation").value) || "";
    cy.batch(() => cy.edges().forEach((e) => {
      const hide = !!relation && e.data("relation") !== relation;
      if (e.hasClass("rel-hidden") !== hide) e.toggleClass("rel-hidden", hide);
    }));
    GraphView.scheduleLabels(0);
  }

  // ---------------------------------------------------------------- statistics, legend, notes
  function note(text) {
    const box = $("#graph-note");
    if (box) box.textContent = text || "";
  }

  function fillTypes(types) {
    const select = $("#filter-type");
    if (select.options.length <= 1 && types.length) {
      select.innerHTML += types.map((t) => `<option value="${escapeHtml(t)}">${escapeHtml(t)}</option>`).join("");
      Types.paintSelect(select);
    }
    const counts = {};
    cy.nodes().forEach((n) => { counts[n.data("type")] = (counts[n.data("type")] || 0) + 1; });
    const shown = types.filter((t) => counts[t]).concat(Object.keys(counts).filter((t) => !types.includes(t)));
    const relations = [...new Set(cy.edges().map((e) => e.data("relation")))].sort();
    // The type rows (shape, colour, count) come from types.js; the view adds size, status and relationship symbols.
    const typeRows = Types.legend(shown.length ? shown : types, counts);
    $("#type-legend").innerHTML = GraphView.legend(typeRows, relations, graphSource());
  }

  function stats() {
    const nodes = cy.nodes();
    const edges = cy.edges();
    const byStatus = {};
    nodes.forEach((n) => { byStatus[n.data("status")] = (byStatus[n.data("status")] || 0) + 1; });
    const totals = lastTotals || { total_nodes: 0, total_edges: 0, matching_nodes: 0 };
    const visibleEdges = edges.filter((e) => !e.hasClass("rel-hidden") && !e.hasClass("edges-off")).length;
    $("#graph-info").textContent = `Showing ${nodes.length} of ${totals.total_nodes} concepts`
      + (totals.matching_nodes !== totals.total_nodes ? ` (${totals.matching_nodes} match the filters)` : "")
      + ` and ${edges.length} of ${totals.total_edges} relationships`
      + (visibleEdges !== edges.length ? ` (${visibleEdges} drawn)` : "") + `. `
      + `${expanded.size} expanded.` + (lastMs != null ? ` Last request ${lastMs} ms.` : "");
    const f = filters();
    const active = [];
    if (f.document_id) active.push(`document: ${$("#filter-document").selectedOptions[0].textContent}`);
    if (f.type) active.push(`type: ${f.type}`);
    if (f.status) active.push(`status: ${$("#filter-status").selectedOptions[0].textContent.toLowerCase()}`);
    if (f.relation) active.push(`relationship: ${f.relation.replace(/_/g, " ")}`);
    if (Number(f.min_weight) > 0) active.push(`min weight ${f.min_weight}`);
    $("#graph-filters").textContent = active.length ? `Filters: ${active.join(", ")}` : "No filters";
    $("#graph-stats").innerHTML = Object.entries(byStatus).map(([s, c]) =>
      `<span class="stat status-${escapeHtml(s)}">${escapeHtml(STATUS_LABEL[s] || s)} ${c}</span>`).join("");
  }

  // ---------------------------------------------------------------- relationship inspection
  async function selectEdge(edge) {
    const ticket = ++edgeTicket;
    const project = currentProject;
    const d = edge.data();
    cy.batch(() => {
      cy.$(":selected").unselect();
      cy.elements().addClass("faded");
      edge.union(edge.connectedNodes()).removeClass("faded");
    });
    edge.select();
    const end = (node) => `<button type="button" class="chip" data-concept="${escapeHtml(node.id())}">${Types.dot(node.data("type"))}${escapeHtml(node.data("label"))}</button>`;
    const panel = $("#panel");
    panel.innerHTML = `<p class="eyebrow">Relationship</p>
      <h2 class="relation-title">${end(edge.source())} <span class="relation-name">${escapeHtml(d.label)}</span> ${end(edge.target())}</h2>
      <p>${Sphere.status(d.status)} <span class="muted small">${d.weight || 0} evidence quote${d.weight === 1 ? "" : "s"}${d.method ? ` · found by ${escapeHtml(d.method)}` : ""}</span></p>
      <p class="muted small">${escapeHtml((GraphView.RELATIONS[d.relation] || { meaning: "directed relationship" }).meaning)}</p>
      <h3>Evidence</h3><div class="edge-evidence"><p class="muted small">Loading…</p></div>`;
    try {
      const record = await api(`/api/knowledge/items/${encodeURIComponent(d.id)}/evidence`);
      if (ticket !== edgeTicket || project !== currentProject) return;
      $("#panel .edge-evidence").innerHTML = Sphere.evidenceList(record.evidence);
    } catch (e) {
      if (ticket === edgeTicket) $("#panel .edge-evidence").innerHTML = `<p class="muted small">Could not load the evidence: ${escapeHtml(e.message)}</p>`;
    }
  }

  // ---------------------------------------------------------------- interactions
  function setup() {
    GraphView.setup();
    cy.on("dbltap", "node", (event) => expand([event.target.id()], 1));
    cy.on("tap", "edge", (event) => selectEdge(event.target));
    cy.on("select", "node", (event) => event.target.connectedEdges().addClass("emphasised-selected"));
    cy.on("unselect", "node", (event) => event.target.connectedEdges().removeClass("emphasised-selected"));
    document.addEventListener("click", (event) => {
      const button = event.target.closest("[data-expand]");
      if (button) expand([button.dataset.node], Number(button.dataset.expand));
      const fold = event.target.closest("[data-collapse]");
      if (fold) collapse(fold.dataset.collapse);
    });
    $("#graph-reset").addEventListener("click", () => load());
    $("#graph-fit").addEventListener("click", () => cy.animate({ fit: { eles: cy.elements(":visible"), padding: 30 }, duration: 250 }));
    $("#graph-relayout").addEventListener("click", () => { GraphView.forget(); GraphView.layout(undefined, { reset: true }); });
    $("#graph-zoom-in").addEventListener("click", () => cy.animate({ zoom: { level: cy.zoom() * 1.3, renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 } }, duration: 150 }));
    $("#graph-zoom-out").addEventListener("click", () => cy.animate({ zoom: { level: cy.zoom() / 1.3, renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 } }, duration: 150 }));
    $("#filter-relation").addEventListener("change", () => { applyRelationFilter(); stats(); });
    $("#filter-layout").addEventListener("change", (event) => {
      GraphView.setPref("layout", event.target.value);
      if (event.target.value === "cluster" && !GraphView.prefs().clusters) {
        GraphView.setPref("clusters", true);               // the cluster layout is read with its shaded areas
        const box = document.querySelector('[data-pref="clusters"]');
        if (box) box.checked = true;
      }
      GraphView.layout(event.target.value, { reset: true });
    });
    $("#filter-layout").value = GraphView.prefs().layout;
  }

  function panelActions(conceptId) {
    const id = escapeHtml(conceptId);
    return `<div class="panel-actions"><span class="muted small">Neighbours:</span>
      <button type="button" class="small" data-expand="1" data-node="${id}" title="Add the concepts directly related to this one">Expand 1 hop</button>
      <button type="button" class="small" data-expand="2" data-node="${id}">2 hops</button>
      <button type="button" class="small" data-expand="3" data-node="${id}">3 hops</button>
      <button type="button" class="small" data-collapse="${id}" title="Remove what expanding this concept added">Collapse</button></div>`;
  }

  // Governance of the selected concept: the checks behind its status and every decision about it.
  async function governance(conceptId, isCurrent) {
    const box = $("#panel .governance");
    if (!box) return;
    let html = "";
    try {
      const record = await api(`/api/knowledge/${encodeURIComponent(conceptId)}/validation`);
      html += `<p class="small">Status <strong>${escapeHtml(record.status_after)}</strong> (policy ${escapeHtml(record.policy_version)})</p>
        <ul class="list small">${record.checks.map((c) => `<li>${c.passed ? "passed" : (c.blocking ? "failed" : "flagged")}: ${escapeHtml(c.check)}${c.message ? ` <span class="muted">(${escapeHtml(c.message)})</span>` : ""}</li>`).join("")}</ul>`;
    } catch (e) {
      html += `<p class="muted small">Not validated yet: run validation or a rebuild.</p>`;
    }
    try {
      const history = await api(`/api/history?item=${encodeURIComponent(conceptId)}`);
      html += history.length ? `<ul class="list small">${history.map((h) => `<li>${escapeHtml(h.actor)} ${escapeHtml(h.action.replace("_", " "))}
        ${h.details && h.details.decision ? escapeHtml(h.details.decision) : ""} <span class="muted">${escapeHtml(String(h.at).slice(0, 19))}</span></li>`).join("")}</ul>`
        : `<p class="muted small">No reviewer decisions about this concept.</p>`;
    } catch (e) { /* history is optional */ }
    if (isCurrent()) box.innerHTML = html;
  }

  return { load, expand, collapse, focusNode, selectEdge, stats, setup, panelActions, governance, MAX_NODES };
})();
