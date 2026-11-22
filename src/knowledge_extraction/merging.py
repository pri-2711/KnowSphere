"""Merge concept mentions into concept nodes so names with the same meaning become ONE node.

Rules, applied in this order:
1. alias hash: names with the same ``concept_key`` (case, plural, hyphen and
   spacing differences only) always merge;
1b. defined abbreviation: the project's own text defines the abbreviation
   ("National Aeronautics and Space Administration (NASA)" or "NASA (National
   Aeronautics and Space Administration)") and its letters are the initials of the
   full form. The abbreviation becomes the canonical name, the full form an alias.
   An abbreviation defined with two different full forms in one project is
   ambiguous and merges nothing. General rule, no list of terms, no model;
2. fuzzy string similarity (rapidfuzz ratio) at or above ``FUZZY_THRESHOLD``;
3. embedding cosine similarity (fastembed, bge-small) at or above
   ``EMBEDDING_THRESHOLD``. Without an embedder (the model is not available), the
   embedding merges of the stored graph are reused when both names still exist and
   the pair still passes the embedding guards (``embedding_previous``), so a rebuild
   without the model does not undo them.
Rules 2 and 3 are blocked when the concept types are incompatible, the names
contain different numbers, one name negates the other ("non-functional"), one
name is a strict sub-phrase of the other ("design review" vs "preliminary design
review"), or (embeddings only) the names share no word or the words that differ
are not variants of each other (stem or prefix match such as "electric" and
"electrical", or initials such as "U.S." and "United States"). The last check
stops near-synonyms with different meaning ("network node" vs "terminal node"). A merge into an existing
cluster must also pass against that cluster's canonical name, so chains cannot
drift. Every decision is written to the merge report.
"""

from __future__ import annotations

import csv
import logging
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.contracts.interfaces import Embedder
from src.contracts.vocabulary import looks_like_abbreviation
from src.knowledge_extraction.resolution import is_initialism
from src.knowledge_repository.projects import DEFAULT_PROJECT, project_filter, scoped_id, scoped_key
from src.knowledge_repository.mongodb_store import MongoKnowledgeStore, upsert_all  # noqa: F401
from src.textutil import concept_key, singularize, stem

MERGE_VERSION = "merge-1"
MIN_MENTIONS = 2
FUZZY_THRESHOLD = 94.0
FUZZY_MIN_LENGTH = 8
EMBEDDING_THRESHOLD = 0.92

# Types that may describe the same thing; anything else must match exactly.
TYPE_GROUPS = {
    "engineering concept": "abstract",
    "process": "abstract",
    "method": "abstract",
    "system component": "component",
    "document": "document",
    "organization": "organization",
}
_NEGATION_PREFIXES = ("non", "anti", "un", "dis", "in", "im")
_NEGATION_WORDS = frozenset({"non", "not", "no", "anti", "without"})
_DEFINITION = r"\b{name}s?\b[^.]{{0,40}}?\b(is|are|refers to|means|can be defined as|is defined as)\b"

logger = logging.getLogger("knowledge_map.merge")


@dataclass
class Candidate:
    name: str
    count: int = 0
    pages: set = field(default_factory=set)
    forms: Counter = field(default_factory=Counter)
    labels: dict = field(default_factory=lambda: defaultdict(float))
    mentions: list = field(default_factory=list)

    @property
    def concept_type(self) -> str:
        return sorted(self.labels.items(), key=lambda item: (-item[1], item[0]))[0][0]

    @property
    def words(self) -> set[str]:
        return {singularize(word) for word in re.findall(r"[a-z0-9]+", self.name.replace("-", " "))}


def load_candidates(store: MongoKnowledgeStore, min_mentions: int = MIN_MENTIONS,
                    project_id: str = DEFAULT_PROJECT) -> tuple[dict[str, Candidate], int]:
    """Aggregate mention records by normalized name; returns (kept candidates, raw name count)."""
    candidates: dict[str, Candidate] = {}
    for record in store.database["concept_mentions"].find(project_filter(project_id)):
        candidate = candidates.setdefault(record["name"], Candidate(record["name"]))
        candidate.count += record["count"]
        candidate.pages.add(record["content_unit_id"])
        for form, count in record["surface_forms"]:
            candidate.forms[form] += count
        for label, score in record["label_scores"]:
            candidate.labels[label] += score
        candidate.mentions.append(record)
    raw = len(candidates)
    kept = {name: candidate for name, candidate in candidates.items() if candidate.count >= min_mentions}
    return kept, raw


def _digits(name: str) -> set[str]:
    return set(re.findall(r"\d+", name))


def _negates(a: set[str], b: set[str]) -> bool:
    if (a ^ b) & _NEGATION_WORDS:          # "non functional" vs "functional"
        return True
    for word in a - b:                     # "nonfunctional" vs "functional"
        for prefix in _NEGATION_PREFIXES:
            if word.startswith(prefix) and word[len(prefix):].lstrip("-") in b:
                return True
    return False


def block_reason(a: Candidate, b: Candidate, rule: str) -> str | None:
    """Return why two candidates must not merge, or None when allowed."""
    if TYPE_GROUPS.get(a.concept_type, a.concept_type) != TYPE_GROUPS.get(b.concept_type, b.concept_type):
        return f"incompatible types ({a.concept_type} vs {b.concept_type})"
    if _digits(a.name) != _digits(b.name):
        return "different numbers"
    words_a, words_b = a.words, b.words
    if _negates(words_a, words_b) or _negates(words_b, words_a):
        return "negation"
    if words_a != words_b and (words_a < words_b or words_b < words_a):
        return "one name is a sub-phrase of the other"
    if rule == "embedding" and not ({stem(w) for w in words_a} & {stem(w) for w in words_b}):
        return "no shared word"
    if rule == "embedding" and not _only_variants(words_a - words_b, words_b - words_a):
        return "the differing words are not variants of each other"
    return None


def _variant(a: str, b: str) -> bool:
    """Same stem, or one stem is a prefix of the other (electric/electrical, view/viewpoint)."""
    stem_a, stem_b = stem(a), stem(b)
    short, long = sorted((stem_a, stem_b), key=len)
    return stem_a == stem_b or (len(short) >= 4 and long.startswith(short))


def _initials(letters: set[str], words: set[str]) -> bool:
    """'u s' against 'united states': every letter is the initial of one word."""
    return (all(len(letter) == 1 for letter in letters) and len(letters) == len(words)
            and sorted(letters) == sorted(word[0] for word in words))


def _only_variants(extra_a: set[str], extra_b: set[str]) -> bool:
    """True when the words found in only one name are spelling or form variants of the other's."""
    if not extra_a and not extra_b:
        return True
    if _initials(extra_a, extra_b) or _initials(extra_b, extra_a):
        return True
    return (all(any(_variant(a, b) for b in extra_b) for a in extra_a)
            and all(any(_variant(b, a) for a in extra_a) for b in extra_b))


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, index: int) -> int:
        while self.parent[index] != index:
            self.parent[index] = self.parent[self.parent[index]]
            index = self.parent[index]
        return index

    def union(self, a: int, b: int, keep: int | None = None) -> int:
        root_a, root_b = self.find(a), self.find(b)
        # The smaller index has more mentions (names are sorted), so it stays canonical, unless the caller
        # names the root to keep (a defined abbreviation keeps its full form).
        if keep is None or keep not in (root_a, root_b):
            keep = min(root_a, root_b)
        drop = root_b if keep == root_a else root_a
        self.parent[drop] = keep
        return keep

    def make_root(self, index: int) -> None:
        """Make ``index`` the canonical member of the cluster it is already in."""
        root = self.find(index)
        if root != index:
            self.parent[index] = index
            self.parent[root] = index


_CONNECTORS = frozenset({"and", "of", "the", "for", "in", "on", "to", "a", "an", "with", "by", "&"})
_PARENS = re.compile(r"\(\s*([^()\n]{1,80}?)\s*\)")
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9&\-]*|&")


def defined_abbreviations(texts: Iterable[str], key: Any = None) -> dict[str, dict[str, str]]:
    """Abbreviations the text defines: abbreviation key -> {full form key: defining quote}.

    "Full Form (ABBR)": the shortest run of words before the parenthesis whose initials are ABBR.
    "ABBR (Full Form)": the words in the parenthesis are the full form of the token before it.
    ``key`` turns names into keys (default ``concept_key``; the concept-first graph passes ``name_key``).
    """
    key = key or concept_key
    found: dict[str, dict[str, str]] = defaultdict(dict)
    for text in texts:
        for match in _PARENS.finditer(text or ""):
            inside = match.group(1).strip()
            before = text[max(0, match.start() - 160):match.start()]
            words = _WORD.findall(before.split(".")[-1])
            if looks_like_abbreviation(inside):
                for size in range(2, min(len(words), 14) + 1):
                    phrase = words[-size:]
                    if phrase[0].lower() in _CONNECTORS:
                        continue
                    if is_initialism(inside, " ".join(phrase)):
                        quote = f"{' '.join(phrase)} ({inside})"
                        found[key(inside)].setdefault(key(" ".join(phrase)), quote)
                        break
            elif words and looks_like_abbreviation(words[-1]) and len(inside.split()) >= 2 \
                    and is_initialism(words[-1], inside):
                found[key(words[-1])].setdefault(key(inside), f"{words[-1]} ({inside})")
    return dict(found)


def _fuzzy_pairs(names: Sequence[str]) -> list[tuple[float, int, int]]:
    from rapidfuzz import fuzz, process
    eligible = [index for index, name in enumerate(names) if len(name) >= FUZZY_MIN_LENGTH]
    if len(eligible) < 2:
        return []
    texts = [names[index] for index in eligible]
    matrix = process.cdist(texts, texts, scorer=fuzz.ratio, score_cutoff=FUZZY_THRESHOLD, workers=-1)
    pairs = []
    rows, cols = matrix.nonzero()
    for row, col in zip(rows.tolist(), cols.tolist()):
        if row < col:
            pairs.append((float(matrix[row, col]), eligible[row], eligible[col]))
    return pairs


def _embedding_pairs(names: Sequence[str], embedder: Embedder, block: int = 1024) -> list[tuple[float, int, int]]:
    import numpy as np
    if len(names) < 2:
        return []
    vectors = embedder.embed(list(names))
    pairs = []
    for start in range(0, len(names), block):
        scores = vectors[start:start + block] @ vectors.T
        rows, cols = np.nonzero(scores >= EMBEDDING_THRESHOLD)
        for row, col in zip(rows.tolist(), cols.tolist()):
            i = start + row
            if i < col:
                pairs.append((float(scores[row, col]), i, col))
    return pairs


def _pair_score(rule: str, a: str, b: str, vectors: Mapping[str, Any]) -> float:
    if rule == "fuzzy":
        from rapidfuzz import fuzz
        return float(fuzz.ratio(a, b))
    return float(vectors[a] @ vectors[b])


def cluster_candidates(
    candidates: Mapping[str, Candidate],
    embedder: Embedder | None,
    definitions: Mapping[str, Mapping[str, str]] | None = None,
    previous_pairs: Iterable[tuple[str, str]] = (),
) -> tuple[list[list[str]], list[dict[str, Any]]]:
    """Return clusters of names (canonical first) and the merge decision log.

    ``definitions`` (from ``defined_abbreviations``) adds rule 1b.
    """
    names = sorted(candidates, key=lambda name: (-candidates[name].count, name))
    index_of = {name: index for index, name in enumerate(names)}
    union = _UnionFind(len(names))
    log: list[dict[str, Any]] = []

    def record(decision: str, rule: str, score: float, a: str, b: str, reason: str = "") -> None:
        log.append({"decision": decision, "rule": rule, "score": round(score, 4), "name_a": a, "name_b": b,
                    "type_a": candidates[a].concept_type, "type_b": candidates[b].concept_type, "reason": reason})

    by_key: dict[str, list[str]] = defaultdict(list)
    for name in names:
        by_key[concept_key(name)].append(name)
    for members in by_key.values():
        for other in members[1:]:
            union.union(index_of[members[0]], index_of[other])
            record("merged", "alias_hash", 1.0, members[0], other, "same normalized key")

    vectors: dict[str, Any] = {}
    pairs: list[tuple[str, float, int, int]] = [("fuzzy", s, i, j) for s, i, j in _fuzzy_pairs(names)]
    if embedder is not None and names:
        embedded = embedder.embed(names)
        vectors = {name: embedded[index] for index, name in enumerate(names)}
        pairs += [("embedding", s, i, j) for s, i, j in _embedding_pairs(names, _Cached(embedded))]
    if embedder is None:                         # reuse the model's earlier merges instead of undoing them
        pairs += [("embedding_previous", 1.0, index_of[a], index_of[b]) for a, b in previous_pairs
                  if a in index_of and b in index_of and a != b]
    pairs.sort(key=lambda item: (item[0] != "fuzzy", -item[1], item[2], item[3]))

    for rule, score, i, j in pairs:
        root_i, root_j = union.find(i), union.find(j)
        if root_i == root_j:
            continue
        a, b = candidates[names[i]], candidates[names[j]]
        reason = block_reason(a, b, "embedding" if rule == "embedding_previous" else rule)
        if reason is None:
            canon_a, canon_b = candidates[names[root_i]], candidates[names[root_j]]
            if (canon_a.name, canon_b.name) != (a.name, b.name) and rule != "embedding_previous":
                chain_reason = block_reason(canon_a, canon_b, rule)
                threshold = FUZZY_THRESHOLD if rule == "fuzzy" else EMBEDDING_THRESHOLD
                if chain_reason is None and _pair_score(rule, canon_a.name, canon_b.name, vectors) < threshold:
                    chain_reason = "canonical names are not similar enough"
                if chain_reason:
                    reason = f"cluster check: {chain_reason}"
        if reason:
            record("rejected", rule, score, a.name, b.name, reason)
            continue
        union.union(i, j)
        record("merged", rule, score, a.name, b.name)

    # Rule 1b runs after the spelling and embedding merges, so variants of the full form (OCR typos)
    # have already joined it and the whole cluster joins the abbreviation.
    for short_key, full_forms in sorted((definitions or {}).items()):
        shorts = by_key.get(short_key, [])
        present = {key: quote for key, quote in full_forms.items() if by_key.get(key) and key != short_key}
        if not shorts or not present:
            continue
        if len(present) > 1:                     # "SE" defined as two different things: never guess
            for key in sorted(present):
                record("rejected", "abbreviation_defined", 1.0, shorts[0], by_key[key][0],
                       "ambiguous: defined with several full forms in this project")
            continue
        (full_key, quote), = present.items()
        short, full = candidates[shorts[0]], candidates[by_key[full_key][0]]
        if _digits(short.name) != _digits(full.name) or _negates(short.words, full.words):
            record("rejected", "abbreviation_defined", 1.0, short.name, full.name, "numbers or negation differ")
            continue
        if union.find(index_of[short.name]) == union.find(index_of[full.name]):
            union.make_root(index_of[short.name])   # already joined by another rule: the abbreviation names it
        else:
            union.union(index_of[short.name], index_of[full.name], keep=union.find(index_of[short.name]))
        record("merged", "abbreviation_defined", 1.0, short.name, full.name, f"defined in the text: {quote}")

    clusters: dict[int, list[str]] = defaultdict(list)
    for index, name in enumerate(names):
        clusters[union.find(index)].append(name)
    # The root is the canonical name (build_nodes reads the first member); it is the most mentioned name
    # unless a rule chose another root (a defined abbreviation keeps its full form).
    return [[names[root]] + [name for name in clusters[root] if name != names[root]] for root in sorted(clusters)], log


class _Cached:
    """Wrap precomputed vectors so pair search does not embed twice."""

    def __init__(self, vectors: Any) -> None:
        self.vectors = vectors

    def embed(self, texts: Sequence[str]) -> Any:
        return self.vectors


def _choose_description(name_forms: Iterable[str], mentions: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Prefer a definitional sentence ("X is ..."); otherwise the first mention sentence."""
    patterns = [re.compile(_DEFINITION.format(name=re.escape(form)), re.IGNORECASE) for form in name_forms if form]
    for mention in mentions:
        for quote in mention["quotes"]:
            if any(pattern.search(quote["quote"]) for pattern in patterns):
                return {**quote, "document_id": mention["document_id"],
                        "content_unit_id": mention["content_unit_id"], "page_number": mention["page_number"]}
    for mention in mentions:
        if mention["quotes"]:
            return {**mention["quotes"][0], "document_id": mention["document_id"],
                    "content_unit_id": mention["content_unit_id"], "page_number": mention["page_number"]}
    return None


def build_nodes(
    clusters: list[list[str]],
    candidates: Mapping[str, Candidate],
    page_texts: Mapping[str, str],
    project_id: str = DEFAULT_PROJECT,
) -> list[dict[str, Any]]:
    """Turn clusters into concept records with all aliases and all mentions."""
    nodes = []
    for members in clusters:
        canonical = candidates[members[0]]
        forms: Counter = Counter()
        labels: dict[str, float] = defaultdict(float)
        by_unit: dict[str, dict[str, Any]] = {}
        for name in members:
            candidate = candidates[name]
            forms.update(candidate.forms)
            for label, score in candidate.labels.items():
                labels[label] += score
            for record in candidate.mentions:
                unit = by_unit.setdefault(record["content_unit_id"], {
                    "document_id": record["document_id"], "content_unit_id": record["content_unit_id"],
                    "page_number": record["page_number"], "count": 0, "spans": set(), "names": set(),
                })
                unit["count"] += record["count"]
                unit["names"].add(name)              # which of the merged names occur on this page
                unit["spans"].update(tuple(span) for span in record["sentences"])
        mentions = []
        for unit in sorted(by_unit.values(), key=lambda item: (item["document_id"], item["page_number"])):
            text = page_texts.get(unit["content_unit_id"], "")
            quotes = [{"quote": text[start:end], "start": start, "end": end}
                      for start, end in sorted(unit["spans"]) if end <= len(text)]
            mentions.append({"document_id": unit["document_id"], "content_unit_id": unit["content_unit_id"],
                             "page_number": unit["page_number"], "count": unit["count"], "quotes": quotes[:5],
                             "sentence_spans": sorted([start, end] for start, end in unit["spans"]),
                             "names": sorted(unit["names"])})
        display = sorted(canonical.forms.items(), key=lambda item: (-item[1], item[0]))[0][0]
        aliases = sorted((set(forms) | set(members)) - {display})
        concept_type = sorted(labels.items(), key=lambda item: (-item[1], item[0]))[0][0]
        nodes.append({
            "_id": scoped_id("concept", project_id, canonical.name),
            "project_id": project_id,
            "canonical_name": display,
            "normalized_name": canonical.name,
            "aliases": aliases,
            "member_names": members,
            "concept_type": concept_type,
            "description": _choose_description([display, *members], mentions),
            "mentions": mentions,
            "mention_count": sum(mention["count"] for mention in mentions),
            "page_count": len(mentions),
            "document_ids": sorted({mention["document_id"] for mention in mentions}),
            "merge_version": MERGE_VERSION,
        })
    return nodes


def write_report(log: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["decision", "rule", "score", "name_a", "name_b", "type_a", "type_b", "reason"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(log)


def previous_embedding_pairs(store: MongoKnowledgeStore, project_id: str = DEFAULT_PROJECT) -> list[tuple[str, str]]:
    """Name pairs the stored graph joined, for reuse when the embedding model is not available.

    Every pair inside a stored concept is returned; pairs the deterministic rules explain anyway join
    nothing new, and every pair is checked again with the embedding guards before it merges.
    """
    pairs = []
    for concept in store.concepts.find(project_filter(project_id), {"member_names": 1}):
        members = concept.get("member_names") or []
        pairs += [(members[0], other) for other in members[1:]]
    return pairs


def merge_concepts(
    store: MongoKnowledgeStore,
    embedder: Embedder | None,
    report_path: Path | None = None,
    min_mentions: int = MIN_MENTIONS,
    project_id: str = DEFAULT_PROJECT,
) -> dict[str, Any]:
    """Rebuild one project's records in ``concepts`` and ``concept_aliases`` from its mentions."""
    started = time.perf_counter()
    scope = project_filter(project_id)
    candidates, raw_names = load_candidates(store, min_mentions, project_id)
    definitions = defined_abbreviations(
        unit.get("text") or "" for unit in store.content_units.find({"unit_type": "page", **scope}, {"text": 1}))
    previous = [] if embedder is not None else previous_embedding_pairs(store, project_id)
    clusters, log = cluster_candidates(candidates, embedder, definitions, previous)
    unit_ids = {record["content_unit_id"] for candidate in candidates.values() for record in candidate.mentions}
    page_texts = {unit["_id"]: unit.get("text") or "" for unit in
                  store.content_units.find({"_id": {"$in": sorted(unit_ids)}}, {"text": 1})}
    nodes = build_nodes(clusters, candidates, page_texts, project_id)

    stale = upsert_all(store.concepts, nodes, scope)

    aliases: dict[str, tuple[int, str, str]] = {}
    for node in nodes:
        for alias in [node["canonical_name"], *node["aliases"]]:
            key = concept_key(alias)
            if key and (key not in aliases or aliases[key][0] < node["mention_count"]):
                aliases[key] = (node["mention_count"], node["_id"], alias)
    alias_collection = store.database["concept_aliases"]
    upsert_all(alias_collection, [{"_id": scoped_key(project_id, key), "key": key, "concept_id": concept_id,
                                   "alias": alias, "project_id": project_id}
                                  for key, (_, concept_id, alias) in sorted(aliases.items())], scope)
    alias_collection.create_index([("concept_id", 1)], name="ix_alias_concept")

    if report_path is not None:
        write_report(log, report_path)
    rules = Counter(entry["rule"] for entry in log if entry["decision"] == "merged")
    summary = {
        "raw_names": raw_names,
        "names_after_min_mentions": len(candidates),
        "concepts": len(nodes),
        "merges": dict(rules),
        "rejected_merges": sum(1 for entry in log if entry["decision"] == "rejected"),
        "stale_removed": len(stale),
        "aliases": len(aliases),
        "seconds": round(time.perf_counter() - started, 1),
    }
    logger.info("merge summary: %s", summary)
    return summary
