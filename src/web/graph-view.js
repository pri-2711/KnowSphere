// Graph view: how the knowledge map is drawn. Stylesheet and theme, layouts, label visibility and collision,
// clusters, tooltips, display preferences and the legend. explorer.js decides what is on the map (loading,
// expanding, collapsing); this file decides how it looks. Loaded after types.js and before explorer.js; uses the
// global `cy` (created in app.js) only when called.
//
// Visual language (every value below comes from a field of the graph API, nothing is invented):
//   node shape and colour  = concept type (types.js; the shape repeats the type so colour is never the only cue)
//   node size              = number of relationships (degree); bold label = hub (most connected on the map)
//   node outline           = governance status: solid verified, thick solid corroborated, dashed needs review or
//                            candidate, double a reviewer decision (adjudicated). Rejected items are never drawn.
//   edge arrow             = relationship type (related_to has none: it has no direction)
//   edge line              = solid when the relationship is accepted, dashed when it is not confirmed yet
//   edge thickness         = number of evidence quotes behind the relationship
"use strict";

const GraphView = (() => {
  const PREFS_KEY = "km-display";
  const DEFAULTS = Object.freeze({ labels: true, edgeLabels: false, edges: true, clusters: false,
                                   nodeScale: 1, labelScale: 1, layout: "force", theme: "auto" });
  const FONT = '"Segoe UI", system-ui, -apple-system, Roboto, "Helvetica Neue", Arial, sans-serif';
  // On-screen label sizes in pixels. Text keeps this size at every zoom level (the model size is divided by the
  // zoom); zooming in therefore makes room for more labels instead of making the same labels bigger.
  const LABEL_PX = { normal: 10, hub: 11.5, selected: 13, edge: 9 };
  const LABEL_WIDTH = { normal: 112, selected: 190 };        // on-screen pixels before a label wraps
  const LAYOUTS = Object.freeze({ force: "Force-directed", hierarchy: "Hierarchical", circle: "Circular",
                                  cluster: "Cluster-based" });
  // Relationship types of the concept-first vocabulary (src/contracts/vocabulary.py). Unknown types are drawn
  // as directed with a plain arrow.
  const RELATIONS = Object.freeze({
    is_a:             { target: "triangle", targetFill: "hollow", meaning: "is a kind of (points to the broader concept)" },
    includes:         { source: "diamond", meaning: "has the target as a part (diamond at the whole)" },
    uses:             { target: "vee", meaning: "makes use of the target" },
    defines:          { target: "triangle", meaning: "sets out or specifies the target" },
    prerequisite_for: { target: "triangle-tee", meaning: "is a prerequisite for" },
    example_of:       { target: "circle", targetFill: "hollow", meaning: "is an example of" },
    related_to:       { meaning: "connected, no direction (no arrow)" },
  });
  const UNCONFIRMED = new Set(["needs_review", "candidate"]);
  const STATUS_ROWS = [
    ["verified", "verified", "solid outline: every blocking check passed, evidence traced to the source text"],
    ["corroborated", "corroborated", "thick solid outline: verified and found in two or more documents"],
    ["needs_review", "needs review / candidate", "dashed outline: usable but doubtful, or not validated yet"],
    ["adjudicated", "reviewer decision", "double outline: a person accepted or rejected it"],
  ];

  let prefs = loadPrefs();
  let zoomNow = 1;
  let colors = {};
  let hovered = null;
  let labelTimer = 0;
  let hullFrame = 0;
  let clusters = [];                   // [{id, nodes: [ids]}], largest first; unconnected nodes are in none
  const positions = new Map();         // "project|source" -> Map(node id -> position): stable re-layouts
  const measure = document.createElement("canvas").getContext("2d");
  const wrapCache = new Map();

  // ---------------------------------------------------------------- preferences
  function loadPrefs() {
    try { return { ...DEFAULTS, ...JSON.parse(localStorage.getItem(PREFS_KEY) || "{}") }; }
    catch (e) { return { ...DEFAULTS }; }
  }

  function setPref(key, value) {
    prefs[key] = value;
    try { localStorage.setItem(PREFS_KEY, JSON.stringify(prefs)); } catch (e) { /* per-browser convenience */ }
  }

  // ---------------------------------------------------------------- theme
  function applyTheme() {
    const root = document.documentElement;
    if (prefs.theme === "auto") root.removeAttribute("data-theme"); else root.setAttribute("data-theme", prefs.theme);
    const css = getComputedStyle(root);
    const read = (name) => css.getPropertyValue(name).trim();
    colors = { ink: read("--graph-ink"), halo: read("--graph-halo"), edge: read("--graph-edge"),
               edgeStrong: read("--graph-edge-strong"), accent: read("--accent"), match: read("--graph-match"),
               hull: read("--graph-hull"), hullLine: read("--graph-hull-line"), surface: read("--surface") };
    if (typeof cy !== "undefined" && cy) { cy.style(stylesheet()); scheduleLabels(0); drawHulls(); }
  }

  // ---------------------------------------------------------------- stylesheet
  const px = (screen) => screen / zoomNow;                         // on-screen pixels -> model units
  const nodeFont = (ele) => px((ele.data("hub") ? LABEL_PX.hub : LABEL_PX.normal) * prefs.labelScale);

  function stylesheet() {
    const sheet = [
      { selector: "node", style: {
        shape: "data(shape)", "background-color": "data(color)", "border-color": "data(border)", "border-width": 1.5,
        width: (ele) => ele.data("size") * prefs.nodeScale, height: (ele) => ele.data("size") * prefs.nodeScale,
        label: "data(label)", "font-family": FONT, "font-size": nodeFont,
        "font-weight": (ele) => (ele.data("hub") ? 600 : 400), color: colors.ink,
        "text-valign": "bottom", "text-halign": "center", "text-margin-y": () => px(3),
        "text-wrap": "wrap", "text-max-width": () => px(LABEL_WIDTH.normal), "text-overflow-wrap": "whitespace",
        "text-outline-color": colors.halo, "text-outline-width": () => px(2.2), "text-outline-opacity": 0.92,
        "text-events": "no", "overlay-opacity": 0, "transition-property": "opacity", "transition-duration": "120ms" } },
      { selector: "node.status-corroborated", style: { "border-width": 3 } },
      { selector: "node.status-needs_review, node.status-candidate", style: { "border-style": "dashed", "border-width": 2.2 } },
      { selector: "node.status-adjudicated", style: { "border-style": "double", "border-width": 4 } },
      { selector: "node.nolabel", style: { label: "" } },
      { selector: "node.match", style: { "underlay-color": colors.match, "underlay-opacity": 0.55,
                                         "underlay-padding": 7, "underlay-shape": "ellipse" } },
      { selector: "node.hovered", style: { label: "data(label)", "z-index": 20 } },
      { selector: "node:selected", style: {
        label: "data(label)", "border-width": 3.5, "border-color": colors.accent, "border-style": "solid",
        "font-size": () => px(LABEL_PX.selected * prefs.labelScale), "font-weight": 600,
        "text-max-width": () => px(LABEL_WIDTH.selected), "z-index": 30 } },
      // Edges: no text unless the user hovers or selects the edge itself, or turns relationship labels on.
      { selector: "edge", style: {
        width: (ele) => 1 + Math.min(2.2, Math.log2(Math.max(1, ele.data("weight") || 1)) * 0.75),
        "line-color": colors.edge, "target-arrow-color": colors.edge, "source-arrow-color": colors.edge,
        "curve-style": "straight", "arrow-scale": 0.8, opacity: 0.85, label: "",
        "font-family": FONT, "font-size": () => px(LABEL_PX.edge * prefs.labelScale), color: colors.ink,
        "text-rotation": "autorotate", "text-background-color": colors.surface, "text-background-opacity": 0.9,
        "text-background-padding": () => px(2), "text-background-shape": "round-rectangle", "overlay-opacity": 0 } },
      // related_to has no arrow: the cheapest edge type; parallel edges (rule below wins) curve apart.
      { selector: "edge.rel-related_to", style: { "curve-style": "haystack", "haystack-radius": 0 } },
      { selector: "edge.multi", style: { "curve-style": "bezier", "control-point-step-size": 26 } },
      { selector: "edge.directed", style: { "line-color": colors.edgeStrong, "target-arrow-color": colors.edgeStrong,
                                            "source-arrow-color": colors.edgeStrong } },
      { selector: "edge.unconfirmed", style: { "line-style": "dashed", "line-dash-pattern": [5, 4] } },
      { selector: "edge.emphasised, edge.emphasised-selected", style: {
        opacity: 1, "line-color": colors.accent, "target-arrow-color": colors.accent, "source-arrow-color": colors.accent,
        width: (ele) => 1.8 + Math.min(2.2, Math.log2(Math.max(1, ele.data("weight") || 1)) * 0.75), "z-index": 10 } },
      { selector: "edge.show-label, edge.hovered, edge:selected", style: { label: "data(label)" } },
      { selector: "edge:selected", style: { "line-color": colors.accent, "target-arrow-color": colors.accent,
                                            "source-arrow-color": colors.accent, width: 3.2, opacity: 1, "z-index": 30 } },
      { selector: ".rel-hidden, .edges-off", style: { display: "none" } },
      { selector: ".faded", style: { opacity: 0.14 } },
      { selector: ".dimmed", style: { opacity: 0.22 } },
    ];
    for (const [relation, spec] of Object.entries(RELATIONS)) {
      const style = {};
      if (spec.target) { style["target-arrow-shape"] = spec.target; style["target-arrow-fill"] = spec.targetFill || "filled"; }
      if (spec.source) { style["source-arrow-shape"] = spec.source; style["source-arrow-fill"] = "filled"; }
      if (Object.keys(style).length) sheet.push({ selector: `edge.rel-${relation}`, style });
    }
    sheet.push({ selector: "edge.directed.rel-unknown", style: { "target-arrow-shape": "triangle" } });
    return sheet;
  }

  // ---------------------------------------------------------------- element data
  function edgeClasses(edge) {
    const known = Object.prototype.hasOwnProperty.call(RELATIONS, edge.relation);
    return [`rel-${known ? edge.relation : "unknown"}`, edge.relation !== "related_to" ? "directed" : "",
            UNCONFIRMED.has(edge.status) ? "unconfirmed" : ""].filter(Boolean).join(" ");
  }

  // Hubs, parallel edges and clusters depend on the whole map: recomputed after every load, expand or collapse.
  function prepare() {
    const nodes = cy.nodes();
    const ranked = nodes.sort((a, b) => b.degree(false) - a.degree(false) || (a.id() < b.id() ? -1 : 1));
    const hubs = Math.max(3, Math.min(25, Math.round(nodes.length * 0.08)));
    cy.batch(() => {
      ranked.forEach((n, i) => n.data("hub", i < hubs && n.degree(false) > 1));
      const pairs = new Map();
      cy.edges().forEach((e) => {
        const key = [e.data("source"), e.data("target")].sort().join("|");
        pairs.set(key, (pairs.get(key) || 0) + 1);
      });
      cy.edges().forEach((e) => e.toggleClass("multi",
        pairs.get([e.data("source"), e.data("target")].sort().join("|")) > 1));
      if (!prefs.edges) cy.edges().addClass("edges-off");
      cy.edges().toggleClass("show-label", prefs.edgeLabels);
    });
    detectClusters();
  }

  // Label propagation over the map (deterministic: fixed order, ties to the smallest label). Concepts without a
  // relationship on the map belong to no cluster: unrelated concepts are never forced together.
  function detectClusters() {
    const nodes = cy.nodes().filter((n) => n.degree(false) > 0).sort((a, b) => (a.id() < b.id() ? -1 : 1));
    const label = new Map(nodes.map((n, i) => [n.id(), i]));
    for (let round = 0; round < 20; round++) {
      let changed = 0;
      nodes.forEach((n) => {
        const votes = new Map();
        n.connectedEdges().forEach((e) => {
          const other = e.source().id() === n.id() ? e.target() : e.source();
          if (!label.has(other.id())) return;
          const l = label.get(other.id());
          votes.set(l, (votes.get(l) || 0) + (e.data("weight") || 1));
        });
        let best = label.get(n.id()), score = -1;
        for (const [l, v] of votes) if (v > score || (v === score && l < best)) { best = l; score = v; }
        if (best !== label.get(n.id())) { label.set(n.id(), best); changed++; }
      });
      if (!changed) break;
    }
    const groups = new Map();
    for (const [id, l] of label) { if (!groups.has(l)) groups.set(l, []); groups.get(l).push(id); }
    clusters = [...groups.values()].sort((a, b) => b.length - a.length || (a[0] < b[0] ? -1 : 1))
      .map((ids, i) => ({ id: i + 1, nodes: ids }));
    cy.batch(() => {
      cy.nodes().data("cluster", 0);
      clusters.forEach((c) => c.nodes.forEach((id) => cy.getElementById(id).data("cluster", c.id)));
    });
  }

  // ---------------------------------------------------------------- layouts
  const fcoseReady = () => typeof cytoscape !== "undefined" && typeof window.cytoscapeFcose !== "undefined";

  function forceOptions(incremental, fixed) {
    if (!fcoseReady()) {                               // fallback: the layout built into Cytoscape
      return { name: "cose", animate: false, randomize: !incremental, fit: !incremental, padding: 30,
               nodeRepulsion: 8000, idealEdgeLength: 70, componentSpacing: 60, numIter: cy.nodes().length > 200 ? 400 : 900 };
    }
    const n = cy.nodes().length;
    return { name: "fcose", animate: false, randomize: !incremental, fit: !incremental, padding: 30,
             quality: n > 350 && !incremental ? "default" : "proof",
             nodeSeparation: 60, idealEdgeLength: (e) => (e.hasClass("rel-related_to") ? 75 : 60),
             nodeRepulsion: () => 6500, edgeElasticity: () => 0.45, gravity: 0.3, gravityRange: 3.2,
             numIter: incremental ? 1200 : 2500, tile: true, tilingPaddingVertical: 18, tilingPaddingHorizontal: 18,
             fixedNodeConstraint: fixed && fixed.length ? fixed : undefined };
  }

  // Pushes overlapping nodes apart (a few rounds over a spatial grid, linear in the number of nodes). Only the
  // `movable` nodes move; a pair of which one is fixed moves the movable one the whole way.
  function separate(movable, gap = 6, rounds = 30) {
    const nodes = cy.nodes();
    const free = new Set(movable.map((n) => n.id()));
    const pos = new Map(nodes.map((n) => [n.id(), { ...n.position() }]));
    // Circles need their radius; other shapes their half-diagonal (their corners reach further).
    const radius = new Map(nodes.map((n) => [n.id(), (n.width() / 2) * (n.data("shape") === "ellipse" ? 1 : 1.3) + 1.5]));
    const ids = nodes.map((n) => n.id());
    const cell = 2 * Math.max(...radius.values()) + gap;
    for (let round = 0; round < rounds; round++) {
      const grid = new Map();
      for (const id of ids) {
        const p = pos.get(id), k = `${Math.floor(p.x / cell)},${Math.floor(p.y / cell)}`;
        if (!grid.has(k)) grid.set(k, []);
        grid.get(k).push(id);
      }
      let moved = 0;
      for (const id of ids) {
        const p = pos.get(id), gx = Math.floor(p.x / cell), gy = Math.floor(p.y / cell);
        for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) {
          for (const other of grid.get(`${gx + dx},${gy + dy}`) || []) {
            if (other <= id || (!free.has(id) && !free.has(other))) continue;
            const q = pos.get(other);
            let vx = q.x - p.x, vy = q.y - p.y, d = Math.hypot(vx, vy);
            const need = radius.get(id) + radius.get(other) + gap;
            if (d >= need) continue;
            if (d < 0.01) { vx = 1; vy = 0.5; d = Math.hypot(vx, vy); }     // same point: a fixed direction
            const push = need - d, ux = vx / d, uy = vy / d;
            const share = free.has(id) && free.has(other) ? 0.5 : 1;
            if (free.has(id)) { p.x -= ux * push * share; p.y -= uy * push * share; }
            if (free.has(other)) { q.x += ux * push * share; q.y += uy * push * share; }
            moved++;
          }
        }
      }
      if (!moved) break;
    }
    cy.batch(() => movable.forEach((n) => n.position(pos.get(n.id()))));
  }

  function run(options, eles) {
    return new Promise((resolve) => {
      const layout = (eles || cy.elements()).layout(options);
      layout.one("layoutstop", () => resolve());
      layout.run();
    });
  }

  const isolated = () => cy.nodes().filter((n) => n.degree(false) === 0);

  // Concepts without a relationship on the map: a tidy grid below the rest instead of scattered points.
  function placeIsolated(nodes, below) {
    if (!nodes.length) return;
    const step = 56;
    const columns = Math.max(4, Math.ceil(Math.sqrt(nodes.length * 2.5)));
    const left = below ? below.x1 : 0;
    const top = below && below.h ? below.y2 + 90 : 0;
    nodes.sort((a, b) => (a.data("label") < b.data("label") ? -1 : 1)).forEach((n, i) =>
      n.position({ x: left + (i % columns) * step * 1.6, y: top + Math.floor(i / columns) * step }));
  }

  function roots(connected) {
    const directed = connected.edges(".directed").nonempty();
    const chosen = [];
    connected.components().forEach((component) => {
      const nodes = component.nodes();
      const selected = nodes.filter(":selected");
      if (selected.nonempty()) { chosen.push(selected[0]); return; }
      let candidates = directed ? nodes.filter((n) => n.incomers("edge.directed").empty() && n.outgoers("edge.directed").nonempty()) : nodes;
      if (candidates.empty()) candidates = nodes;
      chosen.push(candidates.max((n) => n.degree(false)).ele);
    });
    return { roots: cy.collection(chosen), directed };
  }

  async function runCluster() {
    const groups = clusters.filter((c) => c.nodes.length > 1);
    const rowWidth = Math.max(900, Math.sqrt(groups.reduce((sum, c) => sum + c.nodes.length, 0)) * 170);
    let x = 0, y = 0, rowHeight = 0;
    for (const group of groups) {
      const eles = cy.collection(group.nodes.map((id) => cy.getElementById(id)));
      const side = 70 + 55 * Math.sqrt(group.nodes.length);
      if (x > 0 && x + side > rowWidth) { x = 0; y += rowHeight + 80; rowHeight = 0; }
      await run({ name: "concentric", animate: false, fit: false, avoidOverlap: true, minNodeSpacing: 14,
                  concentric: (n) => n.degree(false), levelWidth: () => 2,
                  boundingBox: { x1: x, y1: y, w: side, h: side } }, eles.union(eles.edgesWith(eles)));
      x += side + 80;
      rowHeight = Math.max(rowHeight, side);
    }
    const connected = cy.nodes().filter((n) => n.degree(false) > 0);
    placeIsolated(isolated(), connected.nonempty() ? connected.boundingBox() : null);
  }

  /** Lays out the whole map with the given layout (default: the user's choice). */
  async function layout(name, { reset = false } = {}) {
    if (!cy.nodes().length) return;
    name = LAYOUTS[name] ? name : prefs.layout;
    const started = performance.now();
    const key = cacheKey();
    if (name === "force") {
      const cached = !reset && positions.get(key);
      const known = cached ? cy.nodes().filter((n) => cached.has(n.id())) : cy.collection();
      if (cached && known.length === cy.nodes().length) {
        cy.nodes().forEach((n) => n.position(cached.get(n.id())));   // the same view as before, unchanged
        cy.fit(undefined, 30);
      } else {
        await run(forceOptions(false));
        separate(cy.nodes());
        cy.fit(undefined, 30);
      }
    } else if (name === "hierarchy") {
      const connected = cy.elements().filter((e) => (e.isNode() ? e.degree(false) > 0 : true));
      const { roots: r, directed } = roots(connected);
      await run({ name: "breadthfirst", animate: false, fit: false, directed, roots: r, spacingFactor: 1.05,
                  avoidOverlap: true, nodeDimensionsIncludeLabels: false }, connected);
      placeIsolated(isolated(), connected.nodes().nonempty() ? connected.nodes().boundingBox() : null);
      cy.fit(undefined, 30);
    } else if (name === "circle") {
      const connected = cy.elements().filter((e) => (e.isNode() ? e.degree(false) > 0 : true));
      await run({ name: "concentric", animate: false, fit: false, avoidOverlap: true, minNodeSpacing: 10,
                  concentric: (n) => n.degree(false), levelWidth: (nodes) => Math.max(1, nodes.maxDegree(false) / 5) },
                connected);
      placeIsolated(isolated(), connected.nodes().nonempty() ? connected.nodes().boundingBox() : null);
      cy.fit(undefined, 30);
    } else {
      await runCluster();
      cy.fit(undefined, 30);
    }
    remember();
    afterLayout(name, started);
  }

  /** Adds new neighbours to the current picture: what the user already sees stays where it is. */
  async function settle(added) {
    if (!added || !added.length) return;
    const started = performance.now();
    if (prefs.layout === "force") {
      const fixed = cy.nodes().not(added).map((n) => ({ nodeId: n.id(), position: { ...n.position() } }));
      await run(forceOptions(true, fcoseReady() ? fixed : null));
      separate(added);                                 // the new neighbours make room first
      separate(cy.nodes(), 4, 10);                     // where they are boxed in, the others give way a little
      remember();
      afterLayout("force", started);
    } else {
      await layout(prefs.layout);                     // the other layouts are deterministic: redo them
    }
  }

  function afterLayout(name, started) {
    const box = $("#graph-layout");
    if (box) box.textContent = `${LAYOUTS[name]} layout, ${Math.round(performance.now() - started)} ms`;
    scheduleLabels(0);
    drawHulls();
  }

  const cacheKey = () => `${typeof currentProject !== "undefined" ? currentProject : ""}|${graphSource()}`;

  function remember() {
    if (prefs.layout !== "force") return;
    const key = cacheKey();
    if (!positions.has(key)) positions.set(key, new Map());
    const map = positions.get(key);
    cy.nodes().forEach((n) => map.set(n.id(), { ...n.position() }));
  }

  function forget() { positions.delete(cacheKey()); }

  // ---------------------------------------------------------------- labels
  // Which labels are drawn: selected, hovered and searched concepts always; then the neighbours of the selected
  // concept, hubs, and the rest by number of relationships, each only where its label does not cover another
  // label or another node. Zoomed out, only the important ones fit; zoomed in, all of them do.
  function scheduleLabels(delay = 90) {
    clearTimeout(labelTimer);
    labelTimer = setTimeout(updateLabels, delay);
  }

  function wrap(text, size, maxWidth) {
    const key = `${size}|${maxWidth}|${text}`;
    if (wrapCache.has(key)) return wrapCache.get(key);
    measure.font = `${size}px ${FONT}`;
    const lines = [];
    let line = "";
    for (const word of String(text).split(/\s+/)) {
      const next = line ? `${line} ${word}` : word;
      if (line && measure.measureText(next).width > maxWidth) { lines.push(line); line = word; } else line = next;
    }
    if (line) lines.push(line);
    const result = { width: Math.min(maxWidth, Math.max(0, ...lines.map((l) => measure.measureText(l).width))),
                     height: lines.length * size * 1.3 };
    if (wrapCache.size > 5000) wrapCache.clear();
    wrapCache.set(key, result);
    return result;
  }

  function updateLabels() {
    if (typeof cy === "undefined" || !cy || cy.destroyed()) return;
    const z = cy.zoom();
    if (Math.abs(z - zoomNow) / zoomNow > 0.01) {      // keep text at its on-screen size
      zoomNow = z;
      cy.style().update();
    }
    const width = cy.width(), height = cy.height();
    const cell = 48;
    const grid = new Map();
    const boxes = [];
    const put = (box) => {
      const i = boxes.push(box) - 1;
      for (let gx = Math.floor(box.x1 / cell); gx <= Math.floor(box.x2 / cell); gx++)
        for (let gy = Math.floor(box.y1 / cell); gy <= Math.floor(box.y2 / cell); gy++) {
          const k = gx * 100003 + gy;
          if (!grid.has(k)) grid.set(k, []);
          grid.get(k).push(i);
        }
    };
    const hits = (box) => {
      for (let gx = Math.floor(box.x1 / cell); gx <= Math.floor(box.x2 / cell); gx++)
        for (let gy = Math.floor(box.y1 / cell); gy <= Math.floor(box.y2 / cell); gy++)
          for (const i of grid.get(gx * 100003 + gy) || []) {
            const b = boxes[i];
            if (b.owner !== box.owner && b.x1 < box.x2 && b.x2 > box.x1 && b.y1 < box.y2 && b.y2 > box.y1) return true;
          }
      return false;
    };
    // One pass over the nodes: position, size and priority are read once (the sort compares numbers only).
    const selected = cy.$("node:selected");
    const near = new Set(selected.neighborhood("node").map((n) => n.id()));
    const items = [];
    cy.nodes().forEach((n) => {
      if (!n.visible()) return;
      const p = n.renderedPosition();
      if (p.x < -60 || p.x > width + 60 || p.y < -60 || p.y > height + 60) return;
      const r = n.renderedWidth() / 2;
      const forced = n.selected() || n.hasClass("hovered") || n.hasClass("match");
      const hub = n.data("hub");
      items.push({ n, id: n.id(), x: p.x, y: p.y, r, forced, selected: n.selected(), hub,
                   score: (forced ? 1e9 : 0) + (near.has(n.id()) ? 1e6 : 0) + (hub ? 1e4 : 0)
                     + n.degree(false) * 10 + (n.data("rank") || 0) });
      put({ x1: p.x - r, y1: p.y - r, x2: p.x + r, y2: p.y + r, owner: n.id() });   // obstacle for other labels
    });
    items.sort((a, b) => b.score - a.score);
    const show = new Set();
    for (const item of items) {
      if (!item.forced && !prefs.labels) continue;
      const size = (item.selected ? LABEL_PX.selected : item.hub ? LABEL_PX.hub : LABEL_PX.normal) * prefs.labelScale;
      const text = wrap(item.n.data("label"), size, item.selected ? LABEL_WIDTH.selected : LABEL_WIDTH.normal);
      const box = { x1: item.x - text.width / 2 - 4, x2: item.x + text.width / 2 + 4, y1: item.y + item.r + 1,
                    y2: item.y + item.r + 6 + text.height, owner: item.id };
      if (item.forced || !hits(box)) { put(box); show.add(item.id); }
    }
    cy.batch(() => cy.nodes().forEach((n) => {
      const off = !show.has(n.id());
      if (n.hasClass("nolabel") !== off) n.toggleClass("nolabel", off);
    }));
    const counter = $("#graph-labels");
    if (counter) counter.textContent = `${show.size} of ${cy.nodes().length} labels shown`;
  }

  // ---------------------------------------------------------------- clusters (drawn under the graph)
  function hullCanvas() {
    let canvas = $("#cy-hulls");
    if (!canvas) {
      canvas = document.createElement("canvas");
      canvas.id = "cy-hulls";
      canvas.setAttribute("aria-hidden", "true");
      $("#cy").parentElement.insertBefore(canvas, $("#cy"));
    }
    return canvas;
  }

  function convexHull(points) {
    const p = points.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    if (p.length < 3) return p;
    const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    const lower = [], upper = [];
    for (const q of p) { while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], q) <= 0) lower.pop(); lower.push(q); }
    for (const q of p.reverse()) { while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], q) <= 0) upper.pop(); upper.push(q); }
    return lower.slice(0, -1).concat(upper.slice(0, -1));
  }

  function drawHulls() {
    if (hullFrame) return;
    hullFrame = requestAnimationFrame(() => {
      hullFrame = 0;
      if (typeof cy === "undefined" || !cy) return;
      const canvas = hullCanvas();
      const ratio = window.devicePixelRatio || 1;
      const w = cy.width(), h = cy.height();
      if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
        canvas.width = Math.round(w * ratio); canvas.height = Math.round(h * ratio);
        canvas.style.width = `${w}px`; canvas.style.height = `${h}px`;
      }
      const ctx = canvas.getContext("2d");
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      ctx.clearRect(0, 0, w, h);
      if (!prefs.clusters) return;
      const pad = Math.max(10, 22 * cy.zoom());
      ctx.lineJoin = "round"; ctx.lineCap = "round";
      for (const cluster of clusters) {
        if (cluster.nodes.length < 2) continue;
        const pts = cluster.nodes.map((id) => cy.getElementById(id)).filter((n) => n.nonempty() && n.visible())
          .map((n) => { const p = n.renderedPosition(); return [p.x, p.y]; });
        if (pts.length < 2) continue;
        const hull = convexHull(pts);
        ctx.beginPath();
        hull.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
        ctx.closePath();
        ctx.strokeStyle = colors.hullLine; ctx.lineWidth = pad * 2 + 2; ctx.stroke();
        ctx.strokeStyle = colors.hull; ctx.lineWidth = pad * 2; ctx.stroke();
        ctx.fillStyle = colors.hull; ctx.fill();
      }
    });
  }

  // ---------------------------------------------------------------- tooltip
  function tip(html, position) {
    const box = $("#graph-tip");
    if (!box) return;
    if (!html) { box.hidden = true; return; }
    box.innerHTML = html;
    box.hidden = false;
    const wrapRect = box.parentElement.getBoundingClientRect();
    const x = Math.min(position.x + 14, wrapRect.width - box.offsetWidth - 8);
    const y = position.y + 14 + box.offsetHeight > wrapRect.height ? position.y - box.offsetHeight - 10 : position.y + 14;
    box.style.transform = `translate(${Math.max(4, x)}px, ${Math.max(4, y)}px)`;
  }

  const STATUS_TEXT = { verified: "verified", corroborated: "corroborated", adjudicated: "reviewer decision",
                        needs_review: "needs review", candidate: "candidate (not validated)" };

  function nodeTip(n) {
    const d = n.data();
    const cluster = d.cluster ? ` · cluster ${d.cluster}` : "";
    return `<strong>${escapeHtml(d.label)}</strong>
      <span>${Types.shapeIcon(d.type)} ${escapeHtml(d.type || "concept")} · ${escapeHtml(STATUS_TEXT[d.status] || d.status)}</span>
      <span class="muted">${n.degree(false)} relationship${n.degree(false) === 1 ? "" : "s"} on the map · ${d.evidence ?? 0} evidence · ${d.documents ?? 0} document${d.documents === 1 ? "" : "s"}${cluster}</span>`;
  }

  function edgeTip(e) {
    const d = e.data();
    return `<strong>${escapeHtml(e.source().data("label"))} <span class="tip-rel">${escapeHtml(d.label)}</span> ${escapeHtml(e.target().data("label"))}</strong>
      <span class="muted">${escapeHtml(STATUS_TEXT[d.status] || d.status || "")} · ${d.weight || 0} evidence quote${d.weight === 1 ? "" : "s"}${d.method ? ` · ${escapeHtml(d.method)}` : ""} · click to inspect</span>`;
  }

  // ---------------------------------------------------------------- interactions owned by the view
  function setup() {
    applyTheme();
    cy.on("viewport", () => { tip(null); scheduleLabels(); drawHulls(); });
    cy.on("position", "node", () => drawHulls());
    cy.on("add remove", () => scheduleLabels());
    cy.on("select unselect", "node", () => scheduleLabels(0));
    cy.on("mouseover", "node", (event) => {
      const node = event.target;
      hovered = node;
      node.addClass("hovered");
      const hood = node.closedNeighborhood();
      cy.batch(() => { cy.elements().not(hood).addClass("dimmed"); hood.edges().addClass("emphasised"); });
      tip(nodeTip(node), event.renderedPosition);
    });
    cy.on("mouseout", "node", () => {
      if (hovered) hovered.removeClass("hovered");
      hovered = null;
      cy.batch(() => { cy.elements().removeClass("dimmed"); cy.edges().removeClass("emphasised"); });
      tip(null);
    });
    cy.on("mouseover", "edge", (event) => { event.target.addClass("hovered"); tip(edgeTip(event.target), event.renderedPosition); });
    cy.on("mouseout", "edge", (event) => { event.target.removeClass("hovered"); tip(null); });
    cy.on("tapstart", () => tip(null));
    const resize = new ResizeObserver(() => { cy.resize(); drawHulls(); scheduleLabels(); });
    resize.observe($("#cy"));
    if (window.matchMedia) window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
      if (prefs.theme === "auto") applyTheme();
    });
  }

  /** Marks the concepts on the map whose name or alias contains the text (search as you type). */
  function highlightMatches(text) {
    if (typeof cy === "undefined" || !cy) return 0;
    const q = String(text || "").trim().toLowerCase();
    let count = 0;
    cy.batch(() => cy.nodes().forEach((n) => {
      const hit = q.length > 1 && (String(n.data("label")).toLowerCase().includes(q)
        || (n.data("aliases") || []).some((a) => String(a).toLowerCase().includes(q)));
      if (hit) count++;
      if (n.hasClass("match") !== hit) n.toggleClass("match", hit);
    }));
    scheduleLabels(0);
    return count;
  }

  // ---------------------------------------------------------------- display settings
  function applyPrefs() {
    if (typeof cy === "undefined" || !cy) return;
    cy.batch(() => {
      cy.edges().toggleClass("edges-off", !prefs.edges);
      cy.edges().toggleClass("show-label", prefs.edgeLabels);
    });
    cy.style().update();
    scheduleLabels(0);
    drawHulls();
  }

  function settingsForm() {
    const check = (key, label) => `<label class="setting"><input type="checkbox" data-pref="${key}"${prefs[key] ? " checked" : ""}> ${label}</label>`;
    const range = (key, label, min, max, step) => `<label class="setting range-setting">${label}
      <input type="range" data-pref="${key}" min="${min}" max="${max}" step="${step}" value="${prefs[key]}"><output>${Number(prefs[key]).toFixed(2)}×</output></label>`;
    return `<h3>Display</h3>
      ${check("labels", "Concept labels")}${check("edgeLabels", "Relationship labels")}
      ${check("edges", "Relationships (lines)")}${check("clusters", "Clusters (shaded areas)")}
      ${range("nodeScale", "Node size", 0.6, 1.8, 0.1)}${range("labelScale", "Label size", 0.8, 1.5, 0.05)}
      <label class="setting">Theme <select data-pref="theme">
        ${["auto", "light", "dark"].map((t) => `<option value="${t}"${prefs.theme === t ? " selected" : ""}>${t === "auto" ? "Same as the system" : t[0].toUpperCase() + t.slice(1)}</option>`).join("")}
      </select></label>
      <p class="muted small">Saved in this browser.</p>`;
  }

  function bindSettings(box) {
    box.innerHTML = settingsForm();
    box.addEventListener("input", (event) => {
      const input = event.target.closest("[data-pref]");
      if (!input) return;
      const key = input.dataset.pref;
      const value = input.type === "checkbox" ? input.checked : input.type === "range" ? Number(input.value) : input.value;
      setPref(key, value);
      if (input.type === "range") input.nextElementSibling.textContent = `${value.toFixed(2)}×`;
      if (key === "theme") applyTheme(); else applyPrefs();
    });
  }

  // ---------------------------------------------------------------- legend
  function edgeIcon(relation, dashed) {
    const spec = RELATIONS[relation] || { target: "triangle" };
    const stroke = relation === "related_to" ? "var(--graph-edge)" : "var(--graph-edge-strong)";
    const line = `<line x1="${spec.source ? 9 : 2}" y1="6" x2="${spec.target ? 24 : 32}" y2="6" stroke="${stroke}" stroke-width="1.6"${dashed ? ' stroke-dasharray="4 3"' : ""}/>`;
    const heads = {
      triangle: `<polygon points="24,2 32,6 24,10" fill="${spec.targetFill === "hollow" ? "var(--surface)" : stroke}" stroke="${stroke}" stroke-width="1.2"/>`,
      vee: `<path d="M23 2 L32 6 L23 10 L26 6 Z" fill="${stroke}"/>`,
      "triangle-tee": `<line x1="22.5" y1="2" x2="22.5" y2="10" stroke="${stroke}" stroke-width="1.6"/><polygon points="24,2 32,6 24,10" fill="${stroke}"/>`,
      circle: `<circle cx="28" cy="6" r="3.4" fill="var(--surface)" stroke="${stroke}" stroke-width="1.3"/>`,
    };
    const tail = spec.source === "diamond" ? `<polygon points="1,6 5,3 9,6 5,9" fill="${stroke}"/>` : "";
    return `<svg class="edge-icon" viewBox="0 0 34 12" width="34" height="12" aria-hidden="true">${line}${tail}${spec.target ? heads[spec.target] || heads.triangle : ""}</svg>`;
  }

  function statusIcon(status) {
    const dash = status === "needs_review" ? ' stroke-dasharray="3 2"' : "";
    const width = status === "corroborated" ? 3 : 1.6;
    const inner = status === "adjudicated" ? '<circle cx="7" cy="7" r="3.4" fill="none" stroke="var(--ink)" stroke-width="1"/>' : "";
    return `<svg class="shape-icon" viewBox="0 0 14 14" width="14" height="14" aria-hidden="true"><circle cx="7" cy="7" r="5.4" fill="var(--surface)" stroke="var(--ink)" stroke-width="${width}"${dash}/>${inner}</svg>`;
  }

  /** The legend of what is on the map now: types (shape, colour, count), size, status, relationship types. */
  function legend(typeRows, relations, source) {
    const relationRows = relations.map((r) => `<li>${edgeIcon(r)}<span><strong>${escapeHtml(r.replace(/_/g, " "))}</strong>
      <span class="muted">${escapeHtml((RELATIONS[r] || { meaning: "directed relationship" }).meaning)}</span></span></li>`).join("");
    return `<div class="legend-section"><h4>Concept types <span class="muted">(shape and colour)</span></h4>${typeRows}
        ${source === "gliner" ? '<p class="muted small">Extracted mentions: types assigned by GLiNER.</p>' : ""}</div>
      <div class="legend-section"><h4>Size and labels</h4><ul class="type-legend legend-rows">
        <li><svg class="shape-icon" viewBox="0 0 28 14" width="28" height="14" aria-hidden="true"><circle cx="4" cy="7" r="3" fill="var(--muted)"/><circle cx="18" cy="7" r="6.5" fill="var(--muted)"/></svg><span>larger node: more relationships</span></li>
        <li><strong class="legend-glyph">Aa</strong><span>bold label: hub (one of the most connected concepts here)</span></li>
        <li><span class="legend-glyph legend-halo"></span><span>halo: matches the search</span></li></ul></div>
      <div class="legend-section"><h4>Governance status <span class="muted">(outline)</span></h4>
        <ul class="type-legend legend-rows status-legend">${STATUS_ROWS.map(([status, label, text]) =>
          `<li>${statusIcon(status)}<span><strong>${escapeHtml(label)}</strong> <span class="muted">${escapeHtml(text)}</span></span></li>`).join("")}
          <li><span class="legend-glyph legend-selected"></span><span><strong>selected</strong> <span class="muted">accent outline</span></span></li></ul>
        <p class="muted small">Rejected items fail a blocking check and are never drawn.</p></div>
      <div class="legend-section"><h4>Relationships <span class="muted">(arrow shape)</span></h4>
        <ul class="type-legend legend-rows">${relationRows || '<li class="muted">No relationships on the map.</li>'}</ul>
        <ul class="type-legend legend-rows">
          <li>${edgeIcon("defines")}<span>solid line: accepted relationship</span></li>
          <li>${edgeIcon("defines", true)}<span>dashed line: needs review or not validated</span></li>
          <li><svg class="edge-icon" viewBox="0 0 34 12" width="34" height="12" aria-hidden="true"><line x1="2" y1="3" x2="32" y2="3" stroke="var(--graph-edge-strong)" stroke-width="1"/><line x1="2" y1="9" x2="32" y2="9" stroke="var(--graph-edge-strong)" stroke-width="3"/></svg><span>thicker line: more evidence quotes</span></li>
          <li><svg class="edge-icon" viewBox="0 0 34 12" width="34" height="12" aria-hidden="true"><path d="M2 9 Q17 -2 32 9" fill="none" stroke="var(--graph-edge-strong)" stroke-width="1.4"/><path d="M2 9 Q17 16 32 9" fill="none" stroke="var(--graph-edge-strong)" stroke-width="1.4"/></svg><span>curved lines: several relationships between the same two concepts</span></li>
        </ul></div>`;
  }

  // ---------------------------------------------------------------- fullscreen
  function toggleFullscreen(element) {
    if (document.fullscreenElement) { document.exitFullscreen(); return; }
    if (element.requestFullscreen) element.requestFullscreen().catch(() => element.classList.toggle("pseudo-fullscreen"));
    else element.classList.toggle("pseudo-fullscreen");
  }

  return { LAYOUTS, RELATIONS, prefs: () => prefs, setPref, applyTheme, stylesheet, edgeClasses, prepare,
           layout, settle, forget, scheduleLabels, updateLabels, highlightMatches, setup, bindSettings, legend,
           drawHulls, toggleFullscreen, clusters: () => clusters };
})();
