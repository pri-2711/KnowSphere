"""Hybrid retrieval and evidence-first research answers.

Three methods rank pages for a query, and reciprocal rank fusion (RRF) combines them:

- lexical: BM25 with phrase and concept boosts (``engine.KnowledgeService``), exact names and numbers;
- semantic: passage embeddings (``semantic.SemanticIndex``), related meaning in other words;
- graph: pages that evidence the concepts named in the query and the relationships around them
  (``knowledge_graph.GovernedGraph``).

Every returned quote is an exact slice of its page and passes ``validate_quote`` before it is
returned. ``research`` adds what the knowledge base says about the question: accepted claims as
facts, interpretations and hypotheses (as the source words them), unconfirmed claims apart,
conflicts governance found, and unit conversions computed deterministically. When no passage supports
the question, the answer is an abstention.

``research`` returns the evidence: passages chosen by ``answering.EvidenceSelector`` for the kind of
question. ``answer`` also has the project's text model write an answer from exactly those passages,
checked statement by statement against them (``answering.synthesize``).
"""

from __future__ import annotations

import re
import time
from collections import Counter, defaultdict
from typing import Any

from src.contracts.interfaces import Embedder
from src.contracts.schemas import Quantity
from src.evidence_quality.units import convert, requested_unit
from src.retrieval.answering import EvidenceSelector, Passage, classify, low_value, stated_values, synthesize

VALUE_TYPES = {"numerical", "requirements", "comparison", "cross_document", "design"}   # list stated values
DOCUMENT_TYPES = {"evidence", "cross_document"}                                        # list documents
from src.retrieval.engine import NOT_FOUND, CitationError, KnowledgeService
from src.retrieval.knowledge_graph import GovernedGraph, group_claims
from src.retrieval.semantic import SemanticIndex
from src.textutil import collapse_whitespace, split_sentences, tokenize, word_spans

RRF_K = 60
DEPTH = 50                 # results taken from each method before fusion


def fuse(rankings: dict[str, list[str]], k: int = RRF_K) -> list[tuple[str, float, list[str]]]:
    """Reciprocal rank fusion: (id, score, methods that found it), best first, ties by id."""
    scores: dict[str, float] = defaultdict(float)
    methods: dict[str, list[str]] = defaultdict(list)
    for method, ranked in rankings.items():
        for rank, item in enumerate(ranked):
            scores[item] += 1.0 / (k + rank + 1)
            methods[item].append(method)
    return sorted(((item, round(score, 6), methods[item]) for item, score in scores.items()),
                  key=lambda row: (-row[1], row[0]))


class HybridRetriever:
    def __init__(self, lexical: KnowledgeService, graph: GovernedGraph | None = None,
                 semantic: SemanticIndex | None = None, embedder: Embedder | None = None,
                 selector: EvidenceSelector | None = None, topic: str | None = None) -> None:
        self.lexical = lexical
        self.topic = topic
        self.graph = graph
        self.semantic = semantic if semantic is not None and semantic.ready and embedder is not None else None
        self.embedder = embedder
        self.selector = selector or EvidenceSelector.cached(lexical)

    @property
    def methods(self) -> list[str]:
        return ["lexical"] + (["semantic"] if self.semantic else []) + (["graph"] if self.graph else [])

    def search(self, query: str, limit: int = 10) -> dict[str, Any]:
        started = time.perf_counter()
        pages = self.lexical.pages
        ranked, terms, _ = self.lexical.rank_pages(query)
        rankings: dict[str, list[str]] = {"lexical": [unit for unit, _ in ranked[:DEPTH]]}
        best_passage: dict[str, tuple[int, int]] = {}
        if self.semantic:
            semantic_units: list[str] = []
            for passage, _ in self.semantic.query(query, self.embedder, DEPTH * 2):
                unit = passage["unit_id"]
                if unit in pages and unit not in best_passage:
                    best_passage[unit] = (passage["start"], passage["end"])
                    semantic_units.append(unit)
            rankings["semantic"] = semantic_units[:DEPTH]
        concepts: list[str] = []
        if self.graph:
            concepts = self.graph.match(query)
            units = self.graph.evidence_units(concepts) + self.graph.related_units(concepts)
            rankings["graph"] = list(dict.fromkeys(u for u in units if u in pages))[:DEPTH]
        results = []
        for unit, score, methods in fuse(rankings):
            if len(results) == limit:
                break
            span = best_passage.get(unit) or self._best_sentence(unit, set(terms)) or self._concept_quote(unit, concepts)
            if span is None:
                continue
            try:
                payload = self.lexical._quote_payload(unit, span[0], span[1], set(terms))
            except CitationError:
                continue                                       # never return a quote that fails the check
            results.append({**payload, "score": score, "methods": methods})
        return {"query": query, "methods": self.methods, "results": results,
                "concepts": [self.graph.summary(c) for c in concepts[:10]] if self.graph else [],
                "took_ms": round((time.perf_counter() - started) * 1000, 2)}

    def _best_sentence(self, unit: str, terms: set[str]) -> tuple[int, int] | None:
        text = self.lexical.pages[unit]["text"]
        best, hits = None, 0
        for start, end in split_sentences(text):
            found = sum(1 for _, _, stem in word_spans(text[start:end]) if stem in terms)
            if found > hits:
                best, hits = (start, end), found
        return best

    def _concept_quote(self, unit: str, concepts: list[str]) -> tuple[int, int] | None:
        if not self.graph:
            return None
        text = self.lexical.pages[unit]["text"]
        for concept_id in concepts:
            for evidence in self.graph.concepts[concept_id].evidence:
                if evidence.source.content_unit_id == unit:
                    start = text.find(evidence.quote)
                    if start >= 0:
                        return start, start + len(evidence.quote)
        return None

    # ------------------------------------------------------------ research answers
    def research(self, question: str, limit: int = 8) -> dict[str, Any]:
        return self._research(question, limit)[0]

    def answer(self, question: str, model: Any) -> dict[str, Any]:
        """``research`` plus an answer the text model writes from the same passages, checked against them."""
        result, evidence = self._research(question)
        if result["abstained"]:
            return {**result, "answer": None}
        answer = synthesize(question, result["question_type"], evidence, model, self._title, self._page_number,
                            self._citation)
        answer["timing"]["retrieval_ms"] = round(result["took_ms"])
        return {**result, "answer": answer, "took_ms": round(result["took_ms"] + answer["took_ms"], 2)}

    def _research(self, question: str, limit: int = 8) -> tuple[dict[str, Any], list[Passage]]:
        started = time.perf_counter()
        found = self.search(question, limit)
        extract = self.lexical.ask(question)
        question_type = classify(question)
        if not found["results"] and not extract["answer_found"]:
            return {"question": question, "abstained": True, "message": NOT_FOUND, "methods": found["methods"],
                    "question_type": question_type, "sentences": [], "evidence": [],
                    "passages": [], "claims": group_claims([]), "conflicts": [], "calculations": [],
                    "relationships": [], "knowledge_base": self._knowledge_base(), "stated_values": [],
                    "documents": [], "took_ms": round((time.perf_counter() - started) * 1000, 2)}, []
        evidence = self.evidence(question, question_type, found)
        claims = self._claims(found, [p.unit_id for p in evidence])
        unit = requested_unit(question)
        passages = [self._passage_payload(p) for p in evidence] or found["results"]
        stated = self._stated_values(evidence) if question_type in VALUE_TYPES else []
        documents = self._documents_overview(self.last_query["subjects"] or [c["name"] for c in found["concepts"]]) \
            if question_type in DOCUMENT_TYPES else []
        return {"question": question, "abstained": False, "message": None, "question_type": question_type,
                "stated_values": stated, "documents": documents,
                "sentences": extract["sentences"] if extract["answer_found"] else [],   # extractive, validated
                "methods": found["methods"], "passages": passages, "evidence": [p.id for p in evidence],
                "concepts": found["concepts"], "claims": group_claims(claims),
                "conflicts": [c for c in claims if c["conflicts"]],
                "relationships": self._relationships(found["concepts"]),
                "knowledge_base": self._knowledge_base(),
                "calculations": self._calculations(claims, unit) if unit else [],
                "took_ms": round((time.perf_counter() - started) * 1000, 2)}, evidence

    # ------------------------------------------------------------ evidence for answers
    def evidence(self, question: str, question_type: str | None = None,
                 found: dict[str, Any] | None = None) -> list[Passage]:
        """Passages for the question: pages ranked by every method with the query expanded through concept
        names and aliases, the best passages on them (near-duplicates removed, spread over documents), and
        the evidence of the knowledge-graph relationships and claims about the concepts asked about."""
        question_type = question_type or classify(question)
        found = found or self.search(question)
        names: list[list[str]] = []
        graph_concepts = [c["id"] for c in found["concepts"]] if self.graph else []
        for concept_id in graph_concepts:
            concept = self.graph.concepts[concept_id]
            names.append([concept.name, *concept.aliases])
        for concept_id in self.lexical.match_concepts(question):
            concept = self.lexical.concepts[concept_id]
            names.append([concept["canonical_name"], *concept.get("aliases", [])])
        topic = self._topic_names() if not names else []      # "What are the design challenges?" in an ECLSS project
        expansions = list(dict.fromkeys(n for group in [*names, topic] for n in group[:4]
                                        if n.lower() not in question.lower()))
        query = " ".join([question, *expansions])
        rankings: dict[str, list[str]] = {"lexical": [u for u, _ in self.lexical.rank_pages(query)[0][:DEPTH]]}
        if self.semantic:
            units = [p["unit_id"] for p, _ in self.semantic.query(question, self.embedder, DEPTH * 2)]
            rankings["semantic"] = list(dict.fromkeys(u for u in units if u in self.lexical.pages))[:DEPTH]
        if self.graph and graph_concepts:
            units = self.graph.evidence_units(graph_concepts) + self.graph.related_units(graph_concepts)
            rankings["graph"] = list(dict.fromkeys(u for u in units if u in self.lexical.pages))[:DEPTH]
        ranked = [(unit, methods, score) for unit, score, methods in fuse(rankings)]
        weights = self.selector.expand(question, names, question_type, topic)
        core = set(tokenize(question)) or set(weights)
        subjects = [n for group in [*names, topic] for n in group[:6]]
        passages = self.selector.select(ranked, weights, core, subjects=subjects, question_type=question_type)
        passages += self._graph_passages(graph_concepts, passages)
        for index, passage in enumerate(passages, 1):
            passage.id = f"P{index}"
        self.last_query = {"weights": weights, "subjects": subjects}
        return passages

    def _stated_values(self, passages: list[Passage]) -> list[dict[str, Any]]:
        """Sentences of the chosen passages that state a value with a unit, about the question: exact page
        quotes, so values the written answer leaves out are still shown (no model involved)."""
        rows = []
        text_of = lambda p: self.lexical.pages[p.unit_id]["text"][p.start:p.end]   # noqa: E731
        for passage, s, e in stated_values(passages, self.last_query["weights"], text_of):
            span = Passage(passage.id, passage.unit_id, passage.start + s, passage.start + e, "", Counter())
            rows.append({"passage": passage.id, **self._citation(span)})
        return rows

    def _documents_overview(self, subjects: list[str], limit_pages: int = 15) -> list[dict[str, Any]]:
        """Per document of the project: the pages whose prose names the subject, and how often (no model).
        Indexes, reference lists and glossaries do not count."""
        names = sorted({s for s in subjects if len(s) >= 3}, key=len, reverse=True)[:12]
        if not names:
            return []
        pattern = re.compile(r"(?<![\w-])(" + "|".join(re.escape(n) for n in names) + r")(?![\w-])", re.IGNORECASE)
        found: dict[str, dict[int, int]] = defaultdict(dict)
        for unit_id, page in self.lexical.pages.items():
            masked = self.selector.masked(unit_id)
            hits = [m.start() for m in pattern.finditer(masked)]
            if not hits:
                continue
            prose = 0
            for s, e in self.selector.passages(unit_id):
                inside = sum(1 for h in hits if s <= h < e)
                if inside and not low_value(collapse_whitespace(masked[s:e])):
                    prose += inside
            if prose:
                found[page["document_id"]][page["page_number"]] = prose
        rows = []
        for document_id, pages in found.items():
            unit = self.lexical.page_id(document_id, min(pages))
            rows.append({"document_id": document_id, "title": self._title(unit) if unit else document_id[:12],
                         "mentions": sum(pages.values()), "page_count": len(pages),
                         "pages": sorted(pages)[:limit_pages], "more_pages": max(0, len(pages) - limit_pages)})
        rows.sort(key=lambda r: (-r["mentions"], r["title"]))
        return rows

    def _graph_passages(self, concept_ids: list[str], chosen: list[Passage], limit: int = 4) -> list[Passage]:
        """The quotes behind the relationships and claims about the concepts (accepted first), when the
        chosen passages do not already contain them."""
        if not self.graph or not concept_ids:
            return []
        wanted = set(concept_ids)
        items: list[tuple[str, Any]] = []
        for relationship in self.graph.relationships.values():
            if wanted & {relationship.source_id, relationship.target_id}:
                note = (f"{self.graph.concepts[relationship.source_id].name} {relationship.relation_type} "
                        f"{self.graph.concepts[relationship.target_id].name} ({relationship.status.value})")
                items.append((note, relationship))
        for concept_id in concept_ids:
            for claim_id in self.graph.claims_by_concept.get(concept_id, []):
                claim = self.graph.claims[claim_id]
                items.append((f"claim: {claim.statement} ({claim.status.value})", claim))
        items.sort(key=lambda item: (self.graph.standing(item[1]) != "accepted", item[0]))
        out: list[Passage] = []
        for note, item in items:
            if len(out) >= limit:
                break
            for evidence in item.evidence[:1]:
                unit = evidence.source.content_unit_id
                page = self.lexical.pages.get(unit)
                if page is None:
                    continue
                start = evidence.source.char_start
                if start is None or page["text"][start:start + len(evidence.quote)] != evidence.quote:
                    start = page["text"].find(evidence.quote)
                if start < 0:
                    continue                                  # the quote no longer matches its page
                end = start + len(evidence.quote)
                # The passage around the quote: a bare quote is often a fragment of a multi-column page.
                around = next(((s, e) for s, e in self.selector.passages(unit) if s <= start < e), (start, end))
                s, e = min(around[0], start), max(around[1], end)
                if any(p.unit_id == unit and p.start < e and s < p.end for p in chosen + out):
                    continue                                  # already among the passages
                text = collapse_whitespace(self.selector.masked(unit)[s:e])
                if len(text.split()) < 8 or low_value(text):
                    continue
                out.append(Passage("", unit, s, e, text, Counter(tokenize(text)), 0.0, ["graph"], note,
                                   raw=self.selector.masked(unit)[s:e]))
        return out

    def _topic_names(self) -> list[str]:
        """The project's subject when its name is a concept of the project (the ECLSS project and ECLSS)."""
        if not self.topic:
            return []
        if self.graph:
            for concept_id in self.graph.match(self.topic)[:1]:
                concept = self.graph.concepts[concept_id]
                return [concept.name, *concept.aliases]
        for concept_id in self.lexical.match_concepts(self.topic)[:1]:
            concept = self.lexical.concepts[concept_id]
            return [concept["canonical_name"], *concept.get("aliases", [])]
        return []

    def _title(self, unit_id: str) -> str:
        document_id = self.lexical.pages[unit_id]["document_id"]
        meta = self.lexical.metadata.get(document_id) or {}
        return (meta.get("title") or "").strip() or document_id[:12]

    def _page_number(self, unit_id: str) -> int:
        return self.lexical.pages[unit_id]["page_number"]

    def _citation(self, passage: Passage) -> dict[str, Any]:
        """A passage's quote, an exact slice of its stored page (checked), with its citation label."""
        page = self.lexical.pages[passage.unit_id]
        quote = page["text"][passage.start:passage.end]
        self.lexical.validate_quote(passage.unit_id, passage.start, passage.end, quote, page["document_id"],
                                    page["page_number"])
        return {"quote": quote, "content_unit_id": passage.unit_id, "document_id": page["document_id"],
                "document_title": self._title(passage.unit_id), "page_number": page["page_number"],
                "citation": self.lexical.citation(page["document_id"], page["page_number"])}

    def _passage_payload(self, passage: Passage) -> dict[str, Any]:
        payload = self.lexical._quote_payload(passage.unit_id, passage.start, passage.end, set(passage.tokens))
        return {**payload, "id": passage.id, "text": passage.text, "score": passage.score,
                "methods": passage.methods, "note": passage.note, "document_title": self._title(passage.unit_id)}

    def _relationships(self, concepts: list[dict[str, Any]], limit: int = 12) -> list[dict[str, Any]]:
        """The knowledge graph's relationships of the concepts the question names, accepted ones first,
        each with the evidence that still matches its page."""
        if not self.graph or not concepts:
            return []
        wanted = {c["id"] for c in concepts}
        rows = [self.graph.edge(r) for r in self.graph.relationships.values() if wanted & {r.source_id, r.target_id}]
        for row in rows:
            row["evidence"] = [{**e, "citation": self.lexical.citation(e["document_id"], e["page_number"])}
                               for e in row["evidence"] if e.get("page_number") is not None and self._quote_holds(e)]
        rows.sort(key=lambda r: (r["standing"] != "accepted", r["source_name"], r["type"], r["target_name"]))
        return rows[:limit]

    def _knowledge_base(self) -> dict[str, Any]:
        """What the project's knowledge base holds, so an empty claims section can say why it is empty."""
        if not self.graph:
            return {"source": None, "concepts": 0, "relationships": 0, "claims": 0}
        return {"source": self.graph.source, "concepts": len(self.graph.concepts),
                "relationships": len(self.graph.relationships), "claims": len(self.graph.claims)}

    def _claims(self, found: dict[str, Any], evidence_units: list[str] | None = None) -> list[dict[str, Any]]:
        """Claims about the matched concepts or quoted on the returned pages or the answer's passages,
        with checked citations."""
        if not self.graph:
            return []
        pages = {result["content_unit_id"] for result in found["results"]} | set(evidence_units or [])
        wanted: list[str] = []
        for concept in found["concepts"]:
            wanted += self.graph.claims_by_concept.get(concept["id"], [])
        wanted += [claim.id for claim in self.graph.claims.values()
                   if any(e.source.content_unit_id in pages for e in claim.evidence)]
        rows = []
        for claim_id in dict.fromkeys(wanted):
            row = self.graph.claim(self.graph.claims[claim_id])
            row["citation_valid"] = all(self._quote_holds(e) for e in row["evidence"]) and bool(row["evidence"])
            if not row["citation_valid"]:
                row["standing"] = "unconfirmed"      # a claim whose quote no longer matches is never a fact
            rows.append(row)
        return rows

    def _quote_holds(self, evidence: dict[str, Any]) -> bool:
        page = self.lexical.pages.get(evidence["content_unit_id"])
        if page is None:
            return False
        text = page["text"]
        if evidence["start"] is not None and text[evidence["start"]:evidence["end"]] == evidence["quote"]:
            return True
        return evidence["quote"] in text

    @staticmethod
    def _calculations(claims: list[dict[str, Any]], unit: str) -> list[dict[str, Any]]:
        rows = []
        for claim in claims:
            for raw in claim["quantities"]:
                quantity = Quantity.model_validate(raw)
                value = convert(quantity, unit)
                if value is not None:
                    rows.append({"claim_id": claim["id"], "statement": claim["statement"], "stated": quantity.raw,
                                 "value": round(value, 6), "unit": unit, "standing": claim["standing"]})
        return rows
