# Implementation status

Living checklist of KnowPal against its specification. Updated with every milestone.
Last update: 2026-11-17, 170 tests passing (`python -m pytest`).

**Specification used.** No single "KnowPal requirements document" exists in the repository. The
specification is the finalisation request (November 2026) together with the documents in the
repository root: `KnowledgeMap_doc.docx` (planning document: pipeline stages, outputs, stress-test
targets, phases), `Knowledge_Map_1pager.docx` (concept note: two-pass discovery, evidence-first
retrieval, evaluation criteria) and `Knowledge_Map_Project_Concept.docx` (image understanding,
abstention). Quality targets quoted below come from the planning document's stress-test matrix.

Legend: **Done** (implemented and exercised by a test), **Partial**, **Missing**, **Blocked**
(needs a download, an install or an approval), **Decision** (evaluated; outcome recorded).
"Measured" numbers come from runs on the real database, read-only, with no model inference.

## Current status

### 1. Knowledge engine

| Item | Status | Where | Evidence |
|---|---|---|---|
| Universal schemas: concept/entity, claim, relationship, evidence, provenance | Done | `contracts/schemas.py` | `test_contracts_runtime.py` |
| Canonical resolution, abbreviations, synonyms (general rules + model judgement) | Done | `knowledge_extraction/resolution.py`, `enrichment.py` | `test_canonical_resolution.py` |
| Alias management | Done | Pass 2 aliases, reviewer merges | `test_knowledge_engine.py` |
| Extensible ontology with domain extensions | Partial | `contracts/ontology.py`, repository, `/api/ontology` | extensions validated and stored; extraction prompts still use the core types, extensions are used by proposals (mapped to their core type) |
| Evidence-backed claims with kind (requirement, measurement, method, limitation, result, ...) | Done | `knowledge_extraction/claims.py` (`claims-2`) | `test_knowledge_engine.py` |
| Fact / interpretation / hypothesis | Done | claim `modality`; the source's own hedging always wins over the model's label | `test_claim_modality_follows_the_sources_own_hedging` |
| Confidence and uncertainty as separate properties | Done | `confidence` (number, never decides) and `uncertainty` (reasons the source states) | same |
| Contradiction detection | Done | `governance.find_contradictions`, served by retrieval | `test_research_separates_facts_...` |
| Status lifecycle candidate to adjudicated | Done | `governance-1` | `test_governance.py` |
| Reversible merges | Done | reviewer "same" / "different" decisions override every rule; revert restores the automatic result | `test_reviewer_split_and_merge_are_reversible_and_recorded` |
| Reversible governance decisions | Done | `revoke_adjudication` | `test_adjudication_can_be_revoked_...` |
| Historical decision and contribution records | Done | `decision_history` (append only) | same |
| Extraction proposes, governance decides | Done | model output, figures and agent proposals all enter Pass 2 as candidates | `test_agent_proposals_enter_the_graph_only_through_governance` |

### 2. Document intelligence

| Item | Status | Notes |
|---|---|---|
| PDF ingestion, SHA-256 fingerprint, duplicate detection | Done | unchanged |
| Digital / scanned / mixed classification and quality report | Done | `document_intelligence/quality.py`; measured: 3 digital documents, NASA-STD-3000B scanned (503 OCR pages, 98.2 % usable) |
| PyMuPDF + Tesseract | Done | unchanged |
| Structure: headings, tables, figures, captions, equations | Done | `parsers.py` (PyMuPDF) |
| Docling evaluation | **Blocked** | not installed: its PyTorch/Transformers requirements conflict with the pinned GLiNER stack. Needs approval to install into a copy of the `.venv`; the adapter is ready |
| Semantic chunking with section references | Done | unchanged |
| Incremental ingestion, retries, recovery | Done | stage runs, `resume` |
| Original preservation, version history | Done | unchanged |
| DOCX, HTML, Markdown | Done | `document_intelligence/text_formats.py`: logical pages through the PDF sidecar path; upload, CLI and watcher accept them. No page images (the viewer falls back to text) |

### 3. Local AI

| Item | Status | Notes |
|---|---|---|
| Provider-neutral router, Ollama, sequential gate, RAM budget | Done | unchanged; no silent cloud fallback (the benchmark forces the Ollama provider) |
| Concept, relationship, claim, figure extraction; abbreviation and synonym resolution | Done | all through `TextModel` / `VisionModel` |
| Methodology and limitation extraction | Done | claim kinds `method`, `limitation`, `result` |
| Table and equation interpretation by a model | Missing | tables and equations are located (PyMuPDF) and their text is chunked; no dedicated prompt |
| Document classification by a model | Missing | deterministic digital/scanned classification only |
| Contradiction analysis | Done | deterministic (negation, values with unit conversion, inverse edges); no model step |
| Benchmarks: RAM, latency, failures, quality | Measured (2 chunks) | `qwen2.5:7b` on CPU: 284 s and 292 s per chunk, 0 failures, 14.5 concepts per chunk, Ollama RSS 4 719 MB (`output/reports/benchmark_qwen2.5_7b.json`). A 20-chunk run was not done; 10 real chunks were extracted in the pipeline instead (below) |
| Prompt-injection protection | Done | untrusted-text rule in every extraction prompt, delimiter fencing, instruction detection sends candidates to review (`evidence_quality/injection.py`) |

### 4. Repository

| Item | Status | Notes |
|---|---|---|
| Shared repository interface | Partial | services, governance, retrieval of the governed graph, MCP and API use it; the GLiNER stages and the lexical engine still read MongoDB directly (listed in `tests/test_architecture.py`) |
| Entities, aliases, claims, relationships, evidence, provenance, versions | Done | |
| Ontology records, governance decisions, agent contributions, merge history | Done | `ontologies`, `adjudications`, `decision_history`, `proposals`, `kg_resolutions` |
| Idempotent writes | Done | stable IDs, upserts |
| Concurrency protection | Done | `knowledge_repository/locks.py`: one writer per project across threads and processes, expiring locks; API answers 409 |
| Transactions | Decision | the local MongoDB is a standalone server, which has no multi-document transactions. Writes are idempotent and rebuildable instead; enabling a single-node replica set would allow transactions |
| PostgreSQL + pgvector | Decision | not migrated. Measured: the largest graph has 545 concepts and 813 relationships, hybrid search answers in a median of 78 ms, and semantic vectors (about 4 000 passages at 384 dimensions, about 6 MB) fit in memory. Reconsider when one project exceeds about 1 million passages or needs relational constraints across services. The repository interface keeps the migration path described in `ARCHITECTURE.md` section 8 |
| Backup and restore | Done | `knowledge_repository/backup.py`, `cli backup|restore`: per project, checksummed, never overwrites |

### 5. Retrieval and reasoning

| Item | Status | Notes |
|---|---|---|
| Lexical retrieval | Done | BM25 with phrase and concept boosts |
| Semantic retrieval | Partial | `retrieval/semantic.py`: passages, incremental index, tested with a fake embedder. The real index is not built: building runs the fastembed model (`cli semantic-index`), which needs approval |
| Graph retrieval, multi-hop, paths | Done | `retrieval/knowledge_graph.py` over the governed graph (either source) |
| Hybrid retrieval (reciprocal rank fusion) | Done | `retrieval/hybrid.py` |
| Answers: accepted knowledge, conflicts, facts vs interpretations vs hypotheses, uncertainty | Done | `research`; contested claims are never shown as facts |
| Citations preserved and validated | Done | every returned quote is re-checked against its page; claims with a failing quote are demoted |
| Deterministic calculations and unit validation | Done | conversions to the unit a question asks for (`units.convert`) |
| Governed concept-first graph served to users | Done | map source selector, `/api/knowledge/*`, MCP |

### 6. Interfaces

| Item | Status | Notes |
|---|---|---|
| REST: projects, documents, jobs, search, ask, graph, governance | Done | |
| REST: hybrid search, research, ontology, claims, evidence, conflicts, exploration, review, merges, proposals, history, agent activity, diagnostics, quality, semantic index | Done | `api/app.py`, `test_rest_endpoints_reach_the_same_services` |
| CLI: search, research, diagnostics, review, history, activity, semantic-index, backup, restore, evaluate, benchmark | Done | `api/cli.py` (commands that need MongoDB are exercised through the services they call) |
| MCP server | Done | `api/mcp_server.py`, 14 tools, see `docs/MCP.md`; verified in process and over stdio against the local database (handshake, tool list, ping). A session driven by Claude Code or Codex itself has not been run |
| Scoped agent permissions, audit | Done | `orchestration/agents.py`, `agent_activity` |

### 7. Knowledge Sphere (web)

| Item | Status | Notes |
|---|---|---|
| Overview: counts, statuses, central concepts, problems, decisions, agent activity | Done | `sphere.js` |
| Concept and relationship exploration of the governed graph | Done | map source "Governed concepts"; panel with claims by modality, relationships, evidence |
| Evidence explorer | Partial | evidence in the concept panel and the review queue, each quote re-checked; no standalone evidence screen |
| Document library | Done | upload of PDF, DOCX, HTML, Markdown |
| Assistant (formerly Research) | Done | the Assistant screen shows `/api/research` evidence first, then the answer from `/api/research/answer` |
| Governance review | Done | queue, accept/reject, merge or keep apart, revert merges, proposals, history |
| Semantic colours | Done | unchanged; concept-first core types (artifact, process, ...) are not among the six coloured types and show in the neutral grey, as the colour specification requires. Mapping them is a product decision |
| Browser check | Partial | renderers tested with Node on real API responses; pages and endpoints served by a running app checked over HTTP. Not checked visually in a browser |

### 8. Quality, security, reliability

| Item | Status | Measured / notes |
|---|---|---|
| Unit, integration, architecture tests | Done | 170 tests |
| Evaluation datasets | Partial | `evaluation/datasets/eclss_seed.json`: 12 retrieval queries, a DRAFT labelled by the assistant, needs human review. No extraction gold set yet |
| Retrieval Recall@10 | Done (measured) | seed set: lexical Recall@10 0.917, MRR 0.75; hybrid (lexical + GLiNER graph, no semantic index) Recall@10 0.917, MRR 0.683. The paraphrased query about a fire is missed by both; the graph signal moved one exact-term query from rank 1 to 5 |
| Citation correctness | Done (measured) | returned quotes 1.0 (both methods); stored graph evidence 3 606 of 3 606 quotes found in their source (1.0) |
| Extraction precision and recall | Blocked | metric implemented (`evaluate_extraction`); needs a human-labelled page set and extractions from a real model |
| Prompt-injection protection | Done | see section 3 |
| Scoped agent permissions, audit logs | Done | |
| Structured logging | Done | `src/observability.py`, `KM_LOG_FORMAT=json` (MCP server; the API and CLI keep their handlers) |
| Backup and restore | Done | |
| Recovery from failed jobs | Done | stage runs and `resume`; expiring project locks |
| Concurrency protection | Done | project locks |
| Performance | Done (measured) | hybrid search median 78 ms, max 101 ms; research answers median 139 ms (10 queries, real database). Target from the planning document: search under 500 ms |

## Canonical resolution and governed concept detail (2026-11-18)

| Item | Status | Notes |
|---|---|---|
| NASA and its full form as one node, GLiNER graph ("Extracted mentions") | Done, **applied to the real database 2026-11-18** (approved) | Rule 1b in `merging.py`: an abbreviation the project's text defines with matching initials is the canonical name, its full form an alias; ambiguous definitions merge nothing. Backup `backups/knowledge_map_20261118_082931` (verified record for record). 545 to 543 concepts, 813 to 797 relationships (796 re-pointed, 1 new); 3 813 mentions and every quote kept; 0 edges to removed IDs. Not defined in the documents, so left separate: MSFC / Marshall Space Flight Center, USAF / U.S. Air Force, AIAA / American Institute of Aeronautics and Astronautics |
| Relationships keep associations when names merge | Done | `relationships.py`: a window edge is kept when the merged concepts or any pair of their names pass the thresholds |
| Rebuild without the embedding model | Done | earlier embedding merges are reused (`embedding_previous`) instead of undone |
| Same rule in the governed graph (Pass 2) | Done | `enrichment.cluster`; works without a model, respects reviewer "keep apart" decisions. Verified with a scripted model only (simulated); the real governed graph is empty until Pass 1 runs with Ollama |
| Governed concept detail | Done | canonical name, names as written, description, type, relationships with names, documents and pages, evidence, status, merge history with reasons, resolution decisions, open duplicates |
| Governed node click | Done | two race conditions fixed (an earlier graph load could redraw the map after a focused one; a late concept response could fill the panel after another click or a project switch). Real-browser regression test `tests/test_browser_governed.py` |
| Graphify code graph | Done | `graphify-out/` (graph.html, graph.json, GRAPH_REPORT.md), local AST only; showed that `merge_concepts()` never reached the abbreviation logic before the fix |

## Knowledge graph explorer (2026-11-18)

| Item | Status | Notes |
|---|---|---|
| Progressive exploration of the real graph | Done | `retrieval/knowledge_graph.py` (`view`, `expand`), `/api/knowledge/graph/view` and `/expand`, `src/web/explorer.js`; both graph sources, canonical IDs |
| Interactions | Done | zoom, pan, drag, select, hover neighbourhood, double-click expand, 1 or 2 level expand from the panel, search jumps to (and loads) a concept, Fit, Reset |
| Filters, legend, statistics, states | Done | project (sidebar), document, type, governance status, minimum evidence; type and status legend; per-type and per-status counts; loading, empty and error states |
| Performance (real data, 543 concepts, 797 relationships) | Measured | API: view 7 to 27 ms end to end (4 to 10 ms in the server), expand 1 to 3 levels 10 to 14 ms. Browser (headless Chrome): full render with layout 0.15 s for 50 concepts, 0.82 s for 150 (default start), 1.5 s for 300, 2.8 s for all 543 |
| Browser tests | Done | `tests/test_browser_governed.py`: real mouse clicks and double-clicks, search, labels, governance panel, error state |

## Graphify view of the knowledge graph (2026-11-18)

| Item | Status | Notes |
|---|---|---|
| Shared export | Done | `GovernedGraph.export` and `GET /api/knowledge/graph/export`: the one repository-backed graph both visualisations read (the Cytoscape explorer through `view`/`expand` of the same object) |
| Graphify adapter | Done | `src/orchestration/graphify_view.py`: node-link `graph.json` in Graphify's documented schema (ids `kp_<canonical id>`, `knowpal_id` kept; `file_type` concept or document; `mentioned_in` edges with pages; EXTRACTED for quoted relationships, INFERRED 0.75 for co-occurrence), rendered with `graphify cluster-only --no-label` in a subprocess without API keys. Writes files only |
| API and frontend | Done | `/api/graphify/status`, `POST /api/graphify/build`, `/api/graphify/graph.html` and `GRAPH_REPORT.md`; "Visualisation" selector (Cytoscape Explorer / Graphify View) keeping project, graph source and document filter; stale-view detection by fingerprint |
| Real data | Measured | 543 concepts and 4 documents, 1 389 links (797 relationships, 592 page-referenced mentions), 41 Graphify communities, export 0.5 s, render 5.9 s, NASA one node with its aliases, concept IDs identical to the Cytoscape view, database unchanged |
| Limits of Graphify (version 0.9.112) | Documented | its viewer colours by its own communities (not KnowPal types) and its panel shows label, type, source and neighbours only; aliases, status, evidence and claims stay in graph.json (`graphify explain` shows them partly); community names need an LLM, so they stay "Community N"; the page needs unpkg.com for vis-network; it renders the whole graph at once (no progressive loading) |

## Graph views: fixes of 2026-11-19

| Item | Status | Notes |
|---|---|---|
| Graphify View answered "Not Found" | Fixed | the running server predated the Graphify endpoints (started 2026-11-18 09:12; no `/api/graphify/*` routes registered). Restarted; the page now explains a 404 from these endpoints instead of a bare "Not Found". A rebuild with unchanged data did not reload the frame (same URL): the build time is now part of the URL |
| Governed concepts empty | Resolved 2026-11-22 (partial corpus) | real extraction ran on the first 10 chunks of the ECLSS brief; see "Pipeline audit and repair (2026-11-22)" |
| Edge labels | Removed from both views | Cytoscape: no edge text (hover and selection only emphasise lines; arrows kept for directed types). Graphify: its renderer has no switch, so the build appends a script that sets edge font size 0 and clears edge hover text (render version 2; older views are reported out of date). Relationship records and types are unchanged and shown in the concept panel |

## Pipeline audit and repair (2026-11-22)

All four ECLSS documents (project ID `default`) are segmented: 1 479 chunks (brief 54, ICES 33, BVAD 785,
NASA-STD-3000B 607). Real `qwen2.5:7b` extraction ran on the first 10 chunks of the brief (pages 1 to 5): 0 failures,
96 to 419 s per chunk (mean 225 s). The governed graph now holds 70 concepts (66 verified, 3 needs review, 1 rejected)
and 31 relationships (29 verified, 2 rejected), 0 dangling edges, 0 duplicate names. A second rebuild changed nothing.

| Item | Status | Notes |
|---|---|---|
| `import fitz` FutureWarning | Fixed and verified | `import pymupdf as fitz` everywhere (PyMuPDF 2.0) |
| Progress of long runs | Fixed and verified | a log line per chunk (characters, concepts, relationships, seconds, failures so far, minutes left and finish time) on stderr and in `output/logs/kg_extraction.log`; `kg_cli --status` and `GET /api/projects/{id}/extraction`; Documents rows show "governed graph: X of Y chunks extracted" |
| Interrupt and resume | Fixed and verified | Ctrl+C keeps every saved chunk and still builds the graph (exit 130); the same command continues with pending and failed chunks; no duplicates on rerun (tested and checked on the real graph) |
| Mid-run graph builds | Fixed and verified | `--graph-every N` rebuilds from stored decisions only (no model questions) |
| Locks left by a killed process | Fixed and verified | same host and the owning PID is gone: taken over at once; long runs extend their lock per chunk |
| Runaway model output | Fixed | `num_predict` (default 2048, `KM_OLLAMA_NUM_PREDICT`) caps each answer |
| Quotes split by a second PDF column | Fixed and verified | words in order with up to 12 words of the other column between them; the stored quote is the exact source slice, marked `match: interleaved`. 17 real mentions recovered (they had been rejected as "no evidence quote") |
| "Full Form (ABBR)" names, "&" vs "and" | Fixed and verified | the abbreviation becomes an alias; "&" reads as "and" in concept-first keys. Three ECLSS nodes became one |
| Part and whole merged by the model | Fixed and verified | `qwen2.5:7b` said "same" for "Fecal & Urine" vs "Feces" and vs "Urine". Part-of-name pairs are no longer model questions and a model merge never joins a combined name with one of its parts. The three stay separate (needs review, possible duplicates) |
| Re-validation of stored answers | Fixed and verified | records with an older `validation_version` are re-checked from the stored model answer at the next build, with no model call |
| Full extraction of the corpus | **Blocked by CPU time** | 1 469 chunks left, about 92 hours at the measured mean. Resumable: `python -m src.api.kg_cli --all` |
| Visual extraction | **Blocked** | `qwen2.5vl:3b` is not pulled |
| Claims on real data | Not run | `--claims` doubles the model time; tested with fakes only |
| fastembed download | Note | the first graph build downloaded `BAAI/bge-small-en-v1.5` (about 70 MB) from Hugging Face for embedding candidates (`KM_KG_EMBEDDINGS=0` turns it off) |

## Knowledge map redesign (2026-11-22)

Checked in headless Chrome on the real ECLSS data (governed graph 69 concepts, extracted mentions 543) and by
`tests/test_graph_view.py` and `tests/test_browser_governed.py`.

| Item | Status | Notes |
|---|---|---|
| Visual language | Done | shape and colour = concept type (shapes in `types.js`, so the grey concept-first types are told apart), size = relationships, outline = governance status, arrow = relationship type, dashed line = not confirmed, thickness = evidence quotes. Every value comes from an API field |
| Labels | Done | constant on-screen size (10, 11.5 hubs, 13 selected, 9 relationships); collision culling by priority (selected, hovered, searched, neighbours, hubs, connections): 0 overlapping labels measured at every zoom level; 12, 56 and 64 labels at zoom 0.25, 0.5 and 1 on the 543-concept graph. Label pass 6 ms |
| Layouts | Done | force-directed (fCoSE, vendored), hierarchical, circular, cluster-based (label propagation; unrelated concepts are in no cluster); concepts without a relationship on the map go to a grid; overlap removal after force layouts: 0 overlapping nodes measured. Positions are kept per project and graph, so reloading the view does not move anything |
| Cytoscape 3.30.2 bug | Worked around | curved edges and "round-" polygon shapes throw ("reading 'corners'") and stopped the layout of the real governed graph; plain polygons are used and layout failures are shown, not hidden |
| Interaction | Done | node: select, neighbourhood highlight, details; double-click or 1, 2, 3 hops; collapse; edge: label on hover or selection and a relationship panel with its evidence; tooltips; search highlights names and aliases on the map; keys / f l Esc |
| Page | Done | toolbar (project, view, graph, search, layout, legend, display, full screen), filter bar (document, type, status, relationship type, minimum evidence, starting size), canvas with zoom and layout controls, details panel, status bar (totals, statuses, filters, layout time, labels shown) |
| Display settings | Done | labels, relationship labels, lines, clusters, node size, label size, theme (system, light, dark); saved in the browser |
| Dark theme | Done | the whole application, from design tokens |
| Edge labels | By choice | not drawn on node selection (the earlier decision, kept by its test); drawn on hover, edge selection, or the display setting |

## Quality targets from the planning document

| Target | Status |
|---|---|
| Search API under 500 ms | Met on the current corpus (median 78 ms) |
| 0 duplicate canonical nodes | Not measured: needs a labelled duplicate set; resolution and its guards are tested |
| 0 % hallucination, 100 % abstention without evidence | Answers are extractive by construction; abstention tested on fixtures. No 100-question benchmark exists yet |
| > 95 % text reading accuracy | Not measured: needs ground-truth text for scanned pages |
| Zero cross-tenant access | Project isolation tested throughout; agent grants per project |

## Blockers that need a decision or approval

1. Pull `qwen2.5vl:3b` for figures, and run the remaining 1 469 chunks with `qwen2.5:7b` (about 92 CPU hours).
2. Build the semantic index (`cli semantic-index`): runs the fastembed model over about 4 000 passages.
3. Install Docling in a separate environment to evaluate it on the scanned standard.
4. Human review of `evaluation/datasets/eclss_seed.json` and a labelled extraction set.
5. Decide whether concept-first core types get colours (they are grey under the current colour specification).

## Audit at the start of the finalisation (before any change)

| Area | Item | Status at audit |
|---|---|---|
| Contracts | Canonical models | Done |
| Contracts | Confidence vs uncertainty | Partial |
| Contracts | Fact / interpretation / hypothesis | Missing |
| Contracts | Extensible ontology | Missing |
| Knowledge | Canonical resolution | Done |
| Knowledge | Claims, contradictions, lifecycle | Done |
| Knowledge | Reversible merges and decisions, history, agent contributions | Missing |
| Knowledge | Methodology and limitation extraction | Missing |
| Documents | PDF, OCR, structure, chunking, versions, recovery | Done |
| Documents | Digital / scanned / mixed classification, quality report | Partial |
| Documents | Docling | Blocked |
| Documents | DOCX, HTML, Markdown | Missing |
| Models | Router and Ollama | Done |
| Models | Benchmarks | Blocked, no harness |
| Repository | Shared interface | Partial |
| Repository | Ontology, history, contributions, merge history, transactions | Missing |
| Retrieval | Lexical | Done |
| Retrieval | Semantic, hybrid | Missing |
| Retrieval | Graph retrieval | Partial (GLiNER neighbours only) |
| Retrieval | Governed concept-first graph served to users | Disconnected |
| Interfaces | REST and CLI basics | Done |
| Interfaces | MCP, agent permissions | Missing |
| Frontend | Overview, review, evidence, agent activity | Missing |
| Quality | Evaluation, injection protection, audit, logging, backup, locks, performance | Missing or partial |
