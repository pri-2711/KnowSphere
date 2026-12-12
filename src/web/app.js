// Knowledge Map frontend: plain JavaScript, no build step.
"use strict";

const NOT_FOUND = "Not found in the uploaded documents.";
const Types = window.KnowledgeTypes;   // the only source of type colours (types.js)

const $ = (selector) => document.querySelector(selector);
let cy = null;
let documentsCache = [];
let pollTimer = null;
let replaceTarget = null;
let projectsCache = [];
let currentProject = (() => { try { return localStorage.getItem("km-project") || "default"; } catch (e) { return "default"; } })();

// Every project-owned request carries ?project=; these endpoints are not project-scoped.
const GLOBAL_ENDPOINTS = ["/api/projects", "/api/watch", "/api/jobs", "/api/health"];

function scoped(path) {
  if (!path.startsWith("/api/") || GLOBAL_ENDPOINTS.some((prefix) => path.startsWith(prefix))) return path;
  return path + (path.includes("?") ? "&" : "?") + "project=" + encodeURIComponent(currentProject);
}

function escapeHtml(text) {
  return String(text ?? "").replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
}

async function api(path, options = {}) {
  const response = await fetch(scoped(path), options);
  if (!response.ok) {
    let detail = response.statusText;
    try { detail = (await response.json()).detail || detail; } catch (e) { /* not JSON */ }
    throw new Error(detail);
  }
  return response.json();
}

// A quote rendered verbatim, with matched keywords wrapped in <mark>.
function highlighted(quote, ranges) {
  let html = "";
  let cursor = 0;
  for (const [start, end] of ranges || []) {
    if (start < cursor) continue;
    html += escapeHtml(quote.slice(cursor, start)) + "<mark>" + escapeHtml(quote.slice(start, end)) + "</mark>";
    cursor = end;
  }
  return html + escapeHtml(quote.slice(cursor));
}

function citationButton(citation, unitId, quote) {
  const q = quote ? ` data-quote="${escapeHtml(quote)}"` : "";
  return `<button type="button" class="citation" data-unit="${escapeHtml(unitId)}"${q} data-label="${escapeHtml(citation)}">${escapeHtml(citation)}</button>`;
}

// ------------------------------------------------------------------ navigation
// Visualisation of the Knowledge Map: the Cytoscape Explorer or the Graphify View (same project and filters).
const vizMode = () => $("#viz-mode").value;

function applyViz() {
  const graphify = vizMode() === "graphify";
  document.querySelectorAll("#screen-map .cy-only").forEach((element) => { element.hidden = graphify; });
  $("#graphify-pane").hidden = !graphify;
  try { localStorage.setItem("km-viz", vizMode()); } catch (e) { /* per-browser convenience only */ }
  if ($("#screen-map").hidden) return;
  if (graphify) GraphifyView.refresh();
  else if (cy) { cy.resize(); if (!cy.nodes().length) loadGraph(); }
  else ensureGraph();
}

function showScreen(name) {
  const screens = ["overview", "documents", "map", "ask", "review"];
  if (!screens.includes(name)) name = "overview";
  for (const screen of screens) $(`#screen-${screen}`).hidden = screen !== name;
  document.querySelectorAll(".nav-link").forEach((link) => link.classList.toggle("active", link.dataset.screen === name));
  if (name === "map") { if (vizMode() === "graphify") GraphifyView.refresh(); else ensureGraph(); }
  if (name === "overview") Sphere.loadOverview();
  if (name === "review") Sphere.loadReview();
}

// The map shows one graph: "concept_first" (governed concepts, claims) or "gliner" (extracted mentions).
const graphSource = () => $("#filter-source").value;
window.addEventListener("hashchange", () => showScreen(location.hash.slice(1)));

async function loadStats() {
  try {
    const stats = await api("/api/stats");
    $("#stats").innerHTML = `${stats.documents} documents<br>${stats.pages} pages<br>${stats.images} images<br>` +
      `${stats.concepts} concepts<br>${stats.relationships} relationships`;
  } catch (e) { $("#stats").textContent = ""; }
}

// ------------------------------------------------------------------- documents
function metadataInput(doc, field, cls = "") {
  const value = doc[field] || "";
  const source = doc.user_edited.includes(field) ? "edited by you" : (doc.detected_from[field] ? `found: ${doc.detected_from[field]}` : "not found");
  return `<input class="${cls}" data-field="${field}" value="${escapeHtml(value)}" placeholder="Unknown"><span class="hint">${escapeHtml(source)}</span>`;
}

function sourceLabel(sources) {
  if (!sources || !sources.length) return "";
  return sources.map((source) => source === "upload" ? "uploaded" : source.startsWith("watch:") ?
    `watched folder: ${source.slice(6)}` : source).join(", ");
}

// Concept-first extraction progress of a document (what the governed graph is built from).
function extractionHint(x) {
  if (!x) return "";
  if (!x.chunks) return `<span class="hint">governed graph: not segmented yet</span>`;
  const failed = x.failed ? `, ${x.failed} failed (retried on the next run)` : "";
  return `<span class="hint">governed graph: ${x.extracted} of ${x.chunks} chunks extracted${failed}</span>`;
}

function renderDocuments(docs) {
  documentsCache = docs;
  const rows = docs.map((doc) => {
    const busy = doc.status === "queued" || doc.status === "running";
    const progress = busy || doc.status === "processed" ? `<div class="progress"><span style="width:${Math.round((doc.progress || 0) * 100)}%"></span></div>` : "";
    const stage = busy ? `<span class="hint">${escapeHtml(doc.stage || "")}</span>` : "";
    const error = doc.error ? `<span class="hint">${escapeHtml(doc.error)}</span>` : "";
    return `<tr data-id="${escapeHtml(doc.id)}">
      <td><span class="doc-name">${escapeHtml(doc.filename)}</span><span class="hint">${doc.images} images, ${doc.concepts} concepts</span>${extractionHint(doc.extraction)}<span class="hint">${escapeHtml(sourceLabel(doc.sources))}</span></td>
      <td>${doc.pages}</td>
      <td><span class="badge ${escapeHtml(doc.status)}">${escapeHtml(doc.status)}</span>${progress}${stage}${error}</td>
      <td>${metadataInput(doc, "title")}</td>
      <td>${metadataInput(doc, "author")}</td>
      <td>${metadataInput(doc, "year", "year")}</td>
      <td><div class="actions">
        <button type="button" class="small save-meta" ${busy || !doc.pages ? "disabled" : ""}>Save</button>
        <button type="button" class="small replace-file" ${busy || !doc.pages ? "disabled" : ""} title="Upload a new version of this PDF">Replace file</button>
        <button type="button" class="small danger delete-doc" ${busy || !doc.pages ? "disabled" : ""}>Delete</button>
      </div></td>
    </tr>`;
  });
  $("#doc-rows").innerHTML = rows.join("") || `<tr><td colspan="7" class="muted">No documents yet.</td></tr>`;
  fillDocumentFilter(docs);
}

async function loadDocuments() {
  try {
    const docs = await api("/api/documents");
    const table = $("#doc-rows");
    // Do not redraw while the user is typing metadata or has unsaved edits.
    const editing = table.contains(document.activeElement) && document.activeElement.tagName === "INPUT";
    if (!editing && !table.querySelector("input[data-dirty]")) renderDocuments(docs);
    else fillDocumentFilter(docs);
    const busy = docs.some((doc) => doc.status === "queued" || doc.status === "running");
    clearTimeout(pollTimer);
    // Poll quickly while a job runs; otherwise slowly, so changes from the watched folder appear by themselves.
    pollTimer = setTimeout(loadDocuments, busy ? 1500 : 5000);
    if (!busy) loadStats();
    loadWatchStatus();
  } catch (e) {
    $("#doc-rows").innerHTML = `<tr><td colspan="7" class="muted">Could not load documents: ${escapeHtml(e.message)}</td></tr>`;
  }
}

async function loadWatchStatus() {
  try {
    const watch = await api("/api/watch");
    const box = $("#watch-status");
    if (!watch.enabled) { box.textContent = "Folder watching is off."; return; }
    const last = watch.last_scan ? new Date(watch.last_scan * 1000).toLocaleTimeString() : "not yet";
    box.textContent = `Watching ${watch.folder} every ${watch.interval_seconds} s (last scan ${last}). ` +
      "Add, change or remove PDFs there and they go through the whole pipeline." +
      (watch.busy ? " Processing changes now." : "") + (watch.last_error ? ` Last error: ${watch.last_error}` : "");
  } catch (e) { /* status is optional */ }
}

function notify(message, isError = false) {
  const box = $("#upload-message");
  box.textContent = message;
  box.classList.toggle("error", isError);
  box.hidden = false;
}

async function uploadFiles(files) {
  for (const file of files) {
    if (!/\.(pdf|docx|html?|md|markdown)$/i.test(file.name)) {
      notify(`${file.name}: accepted files are PDF, DOCX, HTML and Markdown.`, true);
      continue;
    }
    const form = new FormData();
    form.append("file", file);
    try {
      await api("/api/documents/upload", { method: "POST", body: form });
      notify(`Uploaded ${file.name}. Processing runs in the background.`);
    } catch (e) { notify(`Upload failed for ${file.name}: ${e.message}`, true); }
  }
  loadDocuments();
}

function setupDocuments() {
  const zone = $("#dropzone");
  ["dragenter", "dragover"].forEach((type) => zone.addEventListener(type, (event) => { event.preventDefault(); zone.classList.add("dragging"); }));
  ["dragleave", "drop"].forEach((type) => zone.addEventListener(type, (event) => { event.preventDefault(); zone.classList.remove("dragging"); }));
  zone.addEventListener("drop", (event) => uploadFiles(event.dataTransfer.files));
  $("#file-input").addEventListener("change", (event) => { uploadFiles(event.target.files); event.target.value = ""; });
  $("#replace-input").addEventListener("change", async (event) => {
    const file = event.target.files[0];
    event.target.value = "";
    if (!file || !replaceTarget) return;
    const form = new FormData();
    form.append("file", file);
    try {
      await api(`/api/documents/${encodeURIComponent(replaceTarget)}/file`, { method: "PUT", body: form });
      notify(`Replacing with ${file.name}. The new version goes through the whole pipeline; metadata you edited is kept.`);
    } catch (e) { notify(`Replace failed: ${e.message}`, true); }
    replaceTarget = null;
    loadDocuments();
  });
  $("#doc-rows").addEventListener("input", (event) => { event.target.dataset.dirty = "1"; });
  $("#doc-rows").addEventListener("click", async (event) => {
    const row = event.target.closest("tr");
    if (event.target.classList.contains("replace-file")) {
      replaceTarget = row.dataset.id;
      $("#replace-input").click();
      return;
    }
    if (event.target.classList.contains("delete-doc")) {
      const button = event.target;
      if (!button.classList.contains("confirm")) {
        // Two-step confirm inside the page: the first click arms the button for a few seconds.
        button.classList.add("confirm");
        button.textContent = "Confirm delete";
        setTimeout(() => { button.classList.remove("confirm"); button.textContent = "Delete"; }, 4000);
        return;
      }
      try {
        await api(`/api/documents/${encodeURIComponent(row.dataset.id)}`, { method: "DELETE" });
        notify("Deleting the document and everything derived from it. The map and index are rebuilt.");
      } catch (e) { notify(`Delete failed: ${e.message}`, true); }
      loadDocuments();
      return;
    }
    if (!event.target.classList.contains("save-meta")) return;
    const body = {};
    row.querySelectorAll("input[data-field]").forEach((input) => { body[input.dataset.field] = input.value.trim(); });
    try {
      await api(`/api/documents/${encodeURIComponent(row.dataset.id)}/metadata`, {
        method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      row.querySelectorAll("input[data-dirty]").forEach((input) => delete input.dataset.dirty);
      notify("Metadata saved. Citations everywhere now use the new values.");
      loadDocuments();
    } catch (e) { notify(`Could not save metadata: ${e.message}`, true); }
  });
}

// ---------------------------------------------------------------- knowledge map
function fillDocumentFilter(docs) {
  const select = $("#filter-document");
  const current = select.value;
  select.innerHTML = `<option value="">All documents</option>` + docs.filter((doc) => doc.pages)
    .map((doc) => `<option value="${escapeHtml(doc.id)}">${escapeHtml(doc.title || doc.filename)}</option>`).join("");
  select.value = current;
}

// Each concept request gets a number; a response is shown only if no newer request was made since (and the
// project did not change), so a slow request never fills the panel with a stale concept. Graph loads are
// numbered the same way inside explorer.js.
let graphRequest = 0;
let conceptRequest = 0;

// The map is the progressive explorer (explorer.js): a starting view, then neighbours on demand.
function loadGraph(focus) {
  return Explorer.load(focus);
}

function ensureGraph() {
  if (cy) return;
  GraphView.applyTheme();                  // the stylesheet reads the theme's colours
  // Styles, layouts and labels are in graph-view.js. Concept labels are culled where they would collide, so
  // panning stays smooth without hiding edges while moving.
  cy = cytoscape({
    container: $("#cy"),
    minZoom: 0.08,
    maxZoom: 4,
    motionBlur: false,
    style: GraphView.stylesheet(),
  });
  cy.on("tap", "node", (event) => selectNode(event.target.id()));
  cy.on("tap", (event) => {
    if (event.target !== cy) return;
    cy.batch(() => { cy.elements().removeClass("faded"); cy.$(":selected").unselect(); });
  });
  Explorer.setup();
  loadGraph();
}

async function selectNode(conceptId) {
  const ticket = ++conceptRequest;
  const project = currentProject;
  const source = graphSource();            // the graph the node belongs to; the ID is the canonical concept ID
  const node = cy.getElementById(conceptId);
  if (node.nonempty()) {
    cy.batch(() => {
      cy.elements().addClass("faded");
      node.closedNeighborhood().removeClass("faded");
      cy.$(":selected").unselect();
    });
    node.select();
    cy.animate({ center: { eles: node }, duration: 300 });
  }
  const panel = $("#panel");
  panel.innerHTML = `<p class="muted">Loading…</p>`;
  const current = () => ticket === conceptRequest && project === currentProject;
  try {
    const html = source === "concept_first"
      ? Sphere.renderKnowledgeConcept(await api(`/api/knowledge/concepts/${encodeURIComponent(conceptId)}?source=concept_first`))
      : renderConcept(await api(`/api/concepts/${encodeURIComponent(conceptId)}`));
    if (current()) {
      panel.innerHTML = Explorer.panelActions(conceptId) + html
        + `<h3>Governance</h3><div class="governance"><p class="muted small">Loading…</p></div>`;
      Explorer.governance(conceptId, current);
    }
  } catch (e) {
    if (current()) panel.innerHTML = `<p class="muted">Could not load concept: ${escapeHtml(e.message)}</p>`;
  }
}

function renderConcept(concept) {
  const description = concept.description
    ? `<p class="quote">${escapeHtml(concept.description.quote)}</p>${citationButton(concept.description.citation, concept.description.content_unit_id, concept.description.quote)}`
    : `<p class="muted">No description sentence found.</p>`;
  const aliases = concept.aliases.length
    ? `<div class="chips">${concept.aliases.slice(0, 30).map((alias) => `<span class="chip">${escapeHtml(alias)}</span>`).join("")}</div>`
    : `<p class="muted">None</p>`;
  const related = concept.related.length ? `<ul class="list">${concept.related.map((item) => {
    const evidence = item.evidence[0];
    return `<li><div class="related-row"><button type="button" class="chip" data-concept="${escapeHtml(item.id)}">${Types.dot(item.type)}${escapeHtml(item.name)}</button>
      <span class="relation">${escapeHtml(item.relation_type)}${item.direction === "in" && item.relation_type !== "related_to" ? " (inverse)" : ""}, ${escapeHtml((item.status || "unvalidated").replace("_", " "))}</span></div>
      ${evidence ? citationButton(evidence.citation, evidence.content_unit_id, evidence.quote) : ""}</li>`;
  }).join("")}</ul>` : `<p class="muted">None</p>`;
  const sources = `<ul class="list">${concept.sources.slice(0, 25).map((source) =>
    `<li>${citationButton(source.citation, source.content_unit_id, source.quote ? source.quote.quote : "")}</li>`).join("")}</ul>`;
  const images = concept.images.length ? `<h3>Images (${concept.images.length})</h3><div class="thumbs">${concept.images.slice(0, 12).map((image) =>
    `<img src="${scoped(`/api/images/${encodeURIComponent(image.id)}`)}" alt="${escapeHtml(image.caption || "Image")}" title="${escapeHtml((image.caption || "Image") + " " + image.citation)}">`).join("")}</div>` : "";
  return `<h2>${escapeHtml(concept.name)}</h2>
    ${Types.badge(concept.type)}
    <span class="chip status-chip status-${escapeHtml(concept.status || "unvalidated")}" title="${escapeHtml((concept.failed_checks || []).length ? "Checks not passed: " + concept.failed_checks.join(", ") : "Evidence governance status")}">${escapeHtml((concept.status || "unvalidated").replace("_", " "))}</span>
    <span class="muted small"> ${concept.mention_count} mentions on ${concept.page_count} pages</span>
    <h3>Description</h3>${description}
    <h3>Aliases</h3>${aliases}
    <h3>Related concepts (${concept.related.length})</h3>${related}
    <h3>Sources (${concept.sources.length})</h3>${sources}${images}`;
}

function setupMap() {
  const input = $("#concept-search");
  const list = $("#suggestions");
  let timer = null;
  let items = [];
  let active = -1;
  const close = () => { list.hidden = true; active = -1; };
  const choose = async (item) => {
    input.value = item.name;
    close();
    await Explorer.focusNode(item.id);     // jump to the node; it is added with its neighbours if not shown yet
  };
  input.addEventListener("input", () => {
    clearTimeout(timer);
    const q = input.value.trim();
    if (!q) { close(); GraphView.highlightMatches(""); return; }
    timer = setTimeout(async () => {
      const path = graphSource() === "concept_first"
        ? `/api/knowledge/concepts?q=${encodeURIComponent(q)}&source=concept_first`
        : `/api/concepts/autocomplete?q=${encodeURIComponent(q)}&limit=10`;
      try { items = (await api(path)).slice(0, 10); } catch (e) { items = []; }
      if (input.value.trim() !== q) return;          // a newer search is on its way
      const onMap = GraphView.highlightMatches(q);
      const lower = q.toLowerCase();
      list.innerHTML = items.map((item, index) => {
        const alias = !String(item.name).toLowerCase().includes(lower)
          && (item.aliases || []).find((a) => String(a).toLowerCase().includes(lower));
        const shown = cy && cy.getElementById(item.id).nonempty() ? '<span class="muted small">on the map</span>' : "";
        return `<li data-index="${index}"><span>${Types.dot(item.type)}${escapeHtml(item.name)}${alias ? ` <span class="muted small">alias: ${escapeHtml(alias)}</span>` : ""}</span>
          <span class="suggestion-meta">${shown}${item.type ? Types.badge(item.type) : ""}</span></li>`;
      }).join("") || `<li class="muted">No matching concept</li>`;
      list.insertAdjacentHTML("beforeend", `<li class="muted small suggestions-foot">${onMap} on the map highlighted · Enter to focus</li>`);
      list.hidden = false;
    }, 200);
  });
  input.addEventListener("keydown", (event) => {
    if (list.hidden || !items.length) return;
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      active = (active + (event.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
      list.querySelectorAll("li").forEach((li, index) => li.classList.toggle("active", index === active));
    } else if (event.key === "Enter") {
      event.preventDefault();
      choose(items[Math.max(active, 0)]);
    } else if (event.key === "Escape") close();
  });
  list.addEventListener("click", (event) => {
    const li = event.target.closest("li[data-index]");
    if (li) choose(items[Number(li.dataset.index)]);
  });
  document.addEventListener("click", (event) => { if (!event.target.closest(".search-box")) close(); });
  $("#filter-weight").addEventListener("input", () => { $("#weight-value").textContent = $("#filter-weight").value; });
  // Legend and display settings: popovers over the canvas, so the graph keeps the space.
  const popovers = { "#graph-legend-toggle": "#legend-panel", "#graph-display-toggle": "#display-panel" };
  for (const [button, panel] of Object.entries(popovers)) {
    $(button).addEventListener("click", () => {
      const open = $(panel).hidden;
      Object.entries(popovers).forEach(([b, p]) => { $(p).hidden = true; $(b).setAttribute("aria-expanded", "false"); });
      $(panel).hidden = !open;
      $(button).setAttribute("aria-expanded", String(open));
    });
  }
  document.querySelectorAll("[data-close-popover]").forEach((b) => b.addEventListener("click", () => {
    b.closest(".popover").hidden = true;
    Object.keys(popovers).forEach((key) => $(key).setAttribute("aria-expanded", "false"));
  }));
  GraphView.bindSettings($("#display-settings"));
  $("#graph-fullscreen").addEventListener("click", () => GraphView.toggleFullscreen($("#map-shell")));
  document.addEventListener("fullscreenchange", () => {
    $("#graph-fullscreen").textContent = document.fullscreenElement ? "Exit full screen" : "Full screen";
    if (cy) setTimeout(() => cy.resize(), 50);
  });
  $("#map-project-select").addEventListener("change", (event) => switchProject(event.target.value));
  document.addEventListener("keydown", (event) => {      // map shortcuts, never while typing
    if ($("#screen-map").hidden || vizMode() !== "cytoscape" || !cy || event.target.closest("input, select, textarea")) return;
    if (event.key === "/") { event.preventDefault(); input.focus(); }
    else if (event.key === "f") $("#graph-fit").click();
    else if (event.key === "l") $("#graph-legend-toggle").click();
    else if (event.key === "Escape") cy.batch(() => { cy.elements().removeClass("faded"); cy.$(":selected").unselect(); });
  });
  $("#filter-type").addEventListener("change", () => Types.setVars($("#filter-type"), $("#filter-type").value));
  ["#filter-document", "#filter-type", "#filter-status", "#filter-weight", "#filter-limit"].forEach((selector) =>
    $(selector).addEventListener("change", () => (vizMode() === "graphify" ? GraphifyView.refresh() : loadGraph())));
  $("#viz-mode").addEventListener("change", applyViz);
  try { const saved = localStorage.getItem("km-viz"); if (saved) $("#viz-mode").value = saved; } catch (e) { /* none */ }
  applyViz();
  $("#filter-source").addEventListener("change", () => {
    $("#filter-type").innerHTML = `<option value="">All types</option>`;   // each graph has its own types
    $("#type-legend").innerHTML = "";
    $("#panel").innerHTML = `<p class="muted">Click a concept to see its evidence, relationships and claims.</p>`;
    if (vizMode() === "graphify") GraphifyView.refresh(); else loadGraph();
  });
}

// ------------------------------------------------------------------------- ask
function renderAnswer(result) {
  if (!result.answer_found) {
    return `<div class="answer-card"><p class="not-found">${escapeHtml(result.message || NOT_FOUND)}</p></div>`;
  }
  const groups = result.groups.map((group) => `<div class="source-group">
      ${group.sentences.map((sentence) => `<p class="sentence">${highlighted(sentence.quote, sentence.highlights)} ${citationButton(sentence.citation, sentence.content_unit_id, sentence.quote)}</p>`).join("")}
    </div>`).join("");
  const chips = result.concepts.length ? `<h3 class="muted small">Related concepts</h3><div class="chips">${result.concepts.map((concept) =>
    `<button type="button" class="chip" data-concept="${escapeHtml(concept.id)}">${escapeHtml(concept.name)}</button>`).join("")}</div>` : "";
  return `<div class="answer-card"><h2>Answer from your documents</h2>${groups}</div>
    <div class="answer-card">${chips || '<p class="muted">No related concepts.</p>'}<p class="muted small">Answered in ${result.took_ms} ms. Every sentence above is copied word for word from the cited page.</p></div>`;
}

function renderSearch(result) {
  const concepts = result.concepts.length ? `<div class="chips">${result.concepts.map((concept) =>
    `<button type="button" class="chip" data-concept="${escapeHtml(concept.id)}">${escapeHtml(concept.name)}</button>`).join("")}</div>` : "";
  const rows = result.results.map((item) => `<div class="result"><p class="sentence">${highlighted(item.quote, item.highlights)}</p>
    ${citationButton(item.citation, item.content_unit_id, item.quote)} <span class="muted small">score ${item.score}</span></div>`).join("");
  return `<div class="answer-card"><h2>Page search</h2>${concepts}${rows || `<p class="not-found">${NOT_FOUND}</p>`}
    <p class="muted small">${result.results.length} pages in ${result.took_ms} ms.</p></div>`;
}

let askSequence = 0;

function setupAsk() {
  const answer = $("#answer");
  $("#ask-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const question = $("#question").value.trim();
    if (!question) return;
    answer.innerHTML = `<p class="muted">Searching your documents…</p>`;
    const asked = ++askSequence;                       // a newer question replaces this one's late answer
    const body = { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question }) };
    let result;
    try {
      result = await api("/api/research", body);
      if (asked !== askSequence) return;
      answer.innerHTML = Sphere.renderResearch({ ...result, answer_pending: !result.abstained });
    } catch (e) { answer.innerHTML = `<p class="muted">Error: ${escapeHtml(e.message)}</p>`; return; }
    if (result.abstained) return;
    // The evidence is shown first; the written answer (slow on a local model) replaces its placeholder.
    let written;
    try { written = (await api("/api/research/answer", body)).answer; }
    catch (e) { written = { status: "failed", error: `The answer request failed: ${e.message}` }; }
    const slot = $("#written-answer");
    if (asked === askSequence && slot) slot.outerHTML = Sphere.renderAnswer(written, result);
  });
  $("#search-button").addEventListener("click", async () => {
    const q = $("#question").value.trim();
    if (!q) return;
    answer.innerHTML = `<p class="muted">Searching…</p>`;
    try { answer.innerHTML = Sphere.renderHybrid(await api(`/api/search/hybrid?q=${encodeURIComponent(q)}&limit=10`)); }
    catch (e) { answer.innerHTML = `<p class="muted">Error: ${escapeHtml(e.message)}</p>`; }
  });
}

// ------------------------------------------------------------- shared handlers
function showPageFallback(quote) {
  $("#modal-loading").hidden = true;
  $("#modal-image").hidden = true;
  $("#modal-fallback-quote").textContent = quote || "";
  $("#modal-fallback-quote").hidden = !quote;
  $("#modal-fallback").hidden = false;
}

function openPage(unitId, label, quote) {
  const image = $("#modal-image");
  $("#modal-title").textContent = label || "Source page";
  $("#modal-fallback").hidden = true;
  image.hidden = true;
  $("#modal").hidden = false;
  if (!unitId) { showPageFallback(quote); return; }
  $("#modal-loading").hidden = false;
  const params = new URLSearchParams();
  if (quote) params.set("quote", quote);
  // Only show the image once it has really loaded; otherwise show a clear message instead of a broken icon.
  image.onload = () => { $("#modal-loading").hidden = true; image.hidden = false; };
  image.onerror = () => showPageFallback(quote);
  image.src = scoped(`/api/pages/${encodeURIComponent(unitId)}/image?${params}`);
}

document.addEventListener("click", (event) => {
  const citation = event.target.closest(".citation");
  if (citation) { openPage(citation.dataset.unit, citation.dataset.label, citation.dataset.quote); return; }
  const chip = event.target.closest("[data-concept]");
  if (chip) {
    const wanted = chip.dataset.concept.startsWith("kg_concept") ? "concept_first" : "gliner";
    const onMap = !$("#screen-map").hidden && vizMode() === "cytoscape" && cy && graphSource() === wanted && cy.nodes().length;
    if (onMap) { Explorer.focusNode(chip.dataset.concept); return; }   // keep what the user has expanded
    if (graphSource() !== wanted) { $("#filter-source").value = wanted; $("#filter-type").innerHTML = `<option value="">All types</option>`; }
    location.hash = "#map";
    showScreen("map");
    loadGraph(chip.dataset.concept);
  }
});
$("#modal-close").addEventListener("click", () => {
  const image = $("#modal-image");
  image.onload = image.onerror = null;  // removing the source must not trigger the fallback
  image.removeAttribute("src");
  image.hidden = true;
  $("#modal").hidden = true;
});
$("#modal").addEventListener("click", (event) => { if (event.target.id === "modal") $("#modal-close").click(); });
document.addEventListener("keydown", (event) => { if (event.key === "Escape" && !$("#modal").hidden) $("#modal-close").click(); });

// ------------------------------------------------------------------- projects
function projectNotice(message, isError = false) {
  const box = $("#project-message");
  box.textContent = message;
  box.classList.toggle("error-text", isError);
}

function renderProjects() {
  const options = projectsCache.map((project) =>
    `<option value="${escapeHtml(project.id)}">${escapeHtml(project.name)} (${project.documents})</option>`).join("");
  if (!projectsCache.some((project) => project.id === currentProject)) currentProject = "default";
  for (const select of [$("#project-select"), $("#map-project-select")]) {   // sidebar and map toolbar
    select.innerHTML = options;
    select.value = currentProject;
  }
  const current = projectsCache.find((project) => project.id === currentProject);
  $("#project-delete").disabled = !current || current.is_default;
}

async function loadProjects() {
  try {
    projectsCache = await api("/api/projects");
    renderProjects();
  } catch (e) { projectNotice(`Could not load projects: ${e.message}`, true); }
}

// Switching project clears everything shown from the previous one and reloads from the server.
function switchProject(projectId) {
  currentProject = projectId;
  graphRequest++;                          // responses for the previous project are dropped
  conceptRequest++;
  try { localStorage.setItem("km-project", projectId); } catch (e) { /* per-browser convenience only */ }
  renderProjects();
  if (cy) {
    cy.elements().remove();
    $("#filter-type").innerHTML = `<option value="">All types</option>`;
    Types.paintSelect($("#filter-type"));
    $("#type-legend").innerHTML = "";
    $("#filter-document").value = "";
  }
  $("#panel").innerHTML = `<p class="muted">Click a concept to see its description, aliases, related concepts and sources.</p>`;
  $("#answer").innerHTML = "";
  $("#concept-search").value = "";
  loadDocuments();
  loadStats();
  if (!$("#screen-map").hidden && vizMode() === "graphify") GraphifyView.refresh();
  else if (!$("#screen-map").hidden && cy) loadGraph();
  if (!$("#screen-overview").hidden) Sphere.loadOverview();
  if (!$("#screen-review").hidden) Sphere.loadReview();
}

function setupProjects() {
  const form = $("#project-form");
  let mode = null;
  const openForm = (newMode, value) => {
    mode = newMode;
    $("#project-name").value = value;
    form.hidden = false;
    $("#project-name").focus();
  };
  $("#project-select").addEventListener("change", (event) => switchProject(event.target.value));
  $("#project-new").addEventListener("click", () => openForm("create", ""));
  $("#project-rename").addEventListener("click", () => {
    const current = projectsCache.find((project) => project.id === currentProject);
    openForm("rename", current ? current.name : "");
  });
  $("#project-cancel").addEventListener("click", () => { form.hidden = true; });
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const name = $("#project-name").value.trim();
    if (!name) return;
    try {
      const body = JSON.stringify({ name });
      const headers = { "Content-Type": "application/json" };
      if (mode === "create") {
        const project = await api("/api/projects", { method: "POST", headers, body });
        form.hidden = true;
        await loadProjects();
        switchProject(project.id);
        projectNotice(`Created "${project.name}". Uploads now go to this project.`);
      } else {
        await api(`/api/projects/${encodeURIComponent(currentProject)}`, { method: "PUT", headers, body });
        form.hidden = true;
        await loadProjects();
        projectNotice("Project renamed.");
      }
    } catch (e) { projectNotice(e.message, true); }
  });
  $("#project-delete").addEventListener("click", async (event) => {
    const button = event.target;
    if (!button.classList.contains("confirm")) {
      button.classList.add("confirm");
      button.textContent = "Confirm delete";
      setTimeout(() => { button.classList.remove("confirm"); button.textContent = "Delete"; }, 4000);
      return;
    }
    const deleting = currentProject;
    try {
      const job = await api(`/api/projects/${encodeURIComponent(deleting)}`, { method: "DELETE" });
      projectNotice("Deleting the project, its documents and its map...");
      switchProject("default");
      const poll = async () => {
        const state = await api(`/api/jobs/${job.id}`);
        if (state.status === "done" || state.status === "failed") {
          projectNotice(state.status === "done" ? "Project deleted." : `Delete failed: ${state.error}`, state.status !== "done");
          loadProjects();
        } else setTimeout(poll, 1000);
      };
      poll();
    } catch (e) { projectNotice(e.message, true); }
  });
}

GraphView.applyTheme();                  // light, dark or the system's theme, for every screen
setupProjects();
setupDocuments();
setupMap();
setupAsk();
Sphere.setup();
GraphifyView.setup();
loadProjects();
loadDocuments();
loadStats();
showScreen(location.hash.slice(1) || "overview");
