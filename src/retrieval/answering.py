"""Answers written from a project's evidence: question type, evidence selection, synthesis, verification.

The research endpoint (``hybrid.HybridRetriever.research``) finds pages; this module turns them into an
answer:

1. ``classify``: what kind of question it is (definition, components, requirements, comparison, ...), which
   sets the cue words used for retrieval and the structure asked of the writer.
2. ``EvidenceSelector``: query expansion through concept names and aliases (ECLSS -> Environmental Control
   and Life Support System), passages of whole sentences from the ranked pages with running headers and
   dot leaders masked out (offsets stay valid, so every quote is still an exact page slice), scoring,
   near-duplicate removal and document diversity.
3. ``synthesize``: the project's text model writes a structured answer in which every statement names the
   passages it rests on. Nothing else is given to the model, and it is told to say what is missing.
4. ``verify``: each statement is checked against the passages it cites. A statement that cites no given
   passage, or states a number that is not in its passages, is removed (and listed as removed); one whose
   words are only partly in its passages is shown as an interpretation, never as a source-stated fact.

A model failure (timeout, invalid structured output, no model) is reported as a failed answer with its
error, never as an answer.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable

from src.contracts.interfaces import LLMError, LLMFatalError, TextModel
from src.retrieval.engine import CitationError, KnowledgeService
from src.textutil import collapse_whitespace, is_toc_page, mask_dot_leaders, split_sentences, tokenize

logger = logging.getLogger("knowledge_map.answering")

ANSWER_PROMPT_VERSION = 2
MAX_PASSAGES = 8
PASSAGE_WORDS = (35, 110)          # a passage is whole sentences, at least / at most this many words
CONTEXT_WORDS = 1100               # all passages together: a 7B model on a laptop CPU reads about 20 tokens/s
CANDIDATE_PAGES = 30
SOURCE_SUPPORT = 0.6               # share of a statement's content words found in its cited passages
MIN_SUPPORT = 0.3                  # below this the statement is removed

# ------------------------------------------------------------------------------------------ question types
# Checked in order; the first match wins. Cue words are added to retrieval with a small weight.
QUESTION_TYPES: list[tuple[str, str, str]] = [
    ("evidence", r"\b(which|what) (documents?|sources?|pages?|references?)\b|\bwhere (is|are) .* (stated|described|documented)\b|\bcite\b",
     ""),
    ("comparison", r"\b(differ|difference|differences|compare|compared|comparison|versus|vs\.?|contrast)\b",
     "compar differ"),
    ("relationship", r"\b(relat\w*|connect\w*|link\w*|affect\w*|influenc\w*|depend\w*)\b.*\?*$|\brelationship between\b",
     ""),
    ("cross_document", r"\b(across|collectively|together|all (the )?(documents|sources)|multiple (documents|sources)|"
                       r"according to the (documents|sources)|different (documents|sources)|each (document|source))\b",
     ""),
    ("numerical", r"\bhow (much|many|long|often|large|high|low)\b", "rate valu level"),
    ("design", r"\b(challenges?|trade-?offs?|design considerations?|difficult\w*|risks?|limitations?|drawbacks?|issues?)\b",
     "challeng trade design risk limit constraint"),
    ("explanation", r"^\s*why\b", "caus effect becaus"),
    ("components", r"\b(subsystems?|components?|parts?|consists?|made up|elements?|modules?|assembl\w*|includes?|"
                   r"contains?)\b", "subsystem compon includ consist function"),
    ("requirements", r"\b(requirements?|required|must|shall|standards?|specifications?|specified|limits?)\b",
     "requir shall must limit standard"),
    ("numerical", r"\b(values?|rates?|units?|amounts?|quantit\w+|levels?|percent\w*|pressures?|ranges?|"
                  r"temperatures?|concentrations?|content)\b", "rate valu level"),
    ("explanation", r"^\s*how\b|\b(work|works|operate|operates|function|functions|support|supports|process)\b",
     "function provid maintain"),
    ("definition", r"^\s*(what (is|are)|define|definition of|meaning of|what does .* (stand for|mean|do))\b",
     "defin provid system"),
]

STRUCTURE: dict[str, str] = {
    "definition": "Start with a direct one or two sentence definition. Then, only where the passages support them, "
                  "add short sections: purpose and function; main components or subsystems (bullets); how it "
                  "operates; important technical characteristics; limitations or design considerations.",
    "components": "Start with one sentence, then a bulleted list with one bullet per component or subsystem and "
                  "what it does.",
    "explanation": "Explain how it works or why, step by step, in short paragraphs or bullets.",
    "relationship": "State how the two subjects are connected, then the mechanism. Say so when the passages only "
                    "show an indirect connection.",
    "comparison": "Use a table with one row per aspect and one column per item compared, then a short summary.",
    "requirements": "List each requirement as a bullet with its identifier, value, unit and condition exactly as "
                    "written.",
    "numerical": "Give every value with its unit and condition exactly as written; use a table for several values.",
    "design": "Group the challenges, trade-offs or considerations as bullets under short headings; keep conditions.",
    "evidence": "One bullet per document: which document, and what it supports about the subject.",
    "cross_document": "Say what the sources agree on, what each adds, and where they differ.",
    "general": "Answer directly, then give the supporting details.",
}

# Words asked for and the output token limit, per question type. The answer is plain lines (about 1.5 tokens a
# word plus 3 to 4 a citation), so each limit leaves room above the word budget; an answer that still reaches it
# keeps its complete lines and is shown as partial (see ``parse_lines``).
BUDGET: dict[str, tuple[int, int]] = {
    "definition": (200, 560), "components": (180, 520), "explanation": (200, 560), "relationship": (160, 460),
    "comparison": (230, 640), "requirements": (230, 640), "numerical": (180, 520), "design": (200, 560),
    "evidence": (160, 460), "cross_document": (230, 640), "general": (180, 520),
}

SYSTEM_PROMPT = """You answer questions about a project's documents using ONLY the numbered passages given.

Write plain lines in this format (no JSON, no other text):
STATUS: answered | partial | insufficient | ambiguous
## A short heading (optional, starts a section)
- A statement the passages state. [P1] [P3]
~ A statement you infer or combine from the passages. [P2]
| cell | cell | [P4]   (a table row; a first row without ids names the columns)
CONFLICT: where the passages disagree, giving both sides. [P1] [P5]
GAP: what the question asks that the passages do not say.
CLARIFY: a clarifying question (only with STATUS: ambiguous)

Rules:
- End every statement and table row with the ids of the passages that support it.
- Copy each number with its unit and its condition (when, for what, where) exactly as the passage pairs them,
  in the same sentence. Never attach a value to a different condition. One value-condition pair per statement
  when you can.
- Keep qualifiers exactly: up to, at least, minimum, maximum, <, >, approximately, average.
- When passages give different values for the same thing, write a CONFLICT line; do not pick one.
- Name a document by its title, never as D1 or D2.
- Say only what a passage says about the subject it is about: do not move a function, part or value of one
  system, document or condition to another.
- Use nothing that is not in the passages. One fact per line. Never repeat a line."""


def user_prompt(question: str, question_type: str, block: str) -> str:
    words = BUDGET.get(question_type, BUDGET["general"])[0]
    return (f"Question: {question}\nQuestion type: {question_type}. {STRUCTURE[question_type]} "
            f"At most {words} words.\n\n{block}\n\nAnswer from these passages only, in the line format.")


def classify(question: str) -> str:
    text = question.strip().lower()
    for name, pattern, _ in QUESTION_TYPES:
        if re.search(pattern, text):
            return name
    return "general"


def cue_terms(question_type: str) -> list[str]:
    return next((cues.split() for name, _, cues in QUESTION_TYPES if name == question_type), [])


NUMBER = re.compile(r"(?<![A-Za-z])\d+(?:[.,]\d+)*")
SECTION_NUMBER = re.compile(r"\b\d+(?:[.,]\d+){2,}\b")
REFERENCE_MARK = re.compile(r"et al\.|\(\d{4}[a-z]?\)|retrieved from|https?://|\bdoi\b|\bAIAA\b|proceedings|\bpp\.|"
                            r"\bvol\.|paper \d|conference on|mail code|bibliography|\b[A-Z]\. ?[A-Z]\.,", re.IGNORECASE)
INITIAL = re.compile(r"(?<![A-Za-z])[A-Z]\.(?=[\s,])")
DEFINING = r"\b(is|are|refers to|means|provides|functions|manages|maintains|consists|includes|comprises)\b"


def low_value(text: str) -> str | None:
    """Why a passage is not prose worth answering from: an index, a reference list, a glossary of acronyms."""
    words = text.split()
    if not words:
        return "empty"
    if len(SECTION_NUMBER.findall(text)) / len(words) > 0.06:
        return "index"
    # A reference list has author initials ("Weidner, D. K.") among its marks; one citation closing a prose
    # passage ("For additional information: Stambaugh et al. (2013) ... doi") has none (OCHMO p. 14).
    marks, initials = len(REFERENCE_MARK.findall(text)), len(INITIAL.findall(text))
    if marks >= max(4, len(words) / 15) or (initials >= 2 and marks + initials >= 4
                                             and (marks + initials / 2) / len(words) >= 0.025):
        return "references"
    caps = sum(1 for w in words if len(w) >= 2 and w.isalpha() and w.isupper())
    sentence_ends = len(re.findall(r"[.!?](\s|$)", text))
    if caps / len(words) > 0.3 or (caps / len(words) > 0.12 and sentence_ends < len(words) / 60):
        return "glossary"                                   # an acronym list: many capitals, no sentences
    if len(re.findall(r"[.;] [a-z]", text)) >= 3 and len(re.findall(r"[.;] [a-z]", text)) > sentence_ends / 2:
        return "garbled"                                    # words of a rotated table read out of order
    return None


LISTED_PART = re.compile(r"\b[A-Z][\w-]*\s+(?:Subsystem|System|Assembly|Monitor|Control)\b|•|\(\w{2,5}\)\s*[-–]")
VALUE_WITH_UNIT = re.compile(r"\d\s?(?:%|°\s?[CF]|kPa|psia|mmHg|mm Hg|kg|g/|L\b|L/|mL|kcal|W\b|kW|ppm|hours?|days?|min)")
REQUIREMENT_MARK = re.compile(r"\[V2 \d{4}\]|\bshall\b|\bminimum\b|\bmaximum\b|\blimits?\b", re.IGNORECASE)


def type_boost(question_type: str, text: str) -> float:
    """Passages shaped like what the question asks for: lists of parts for components, stated values and
    requirement wording for requirements and numbers."""
    if question_type == "components" and len(LISTED_PART.findall(text)) >= 3:
        return 1.3
    if question_type in {"requirements", "numerical", "comparison"}:
        values, marks = len(VALUE_WITH_UNIT.findall(text)), len(REQUIREMENT_MARK.findall(text))
        return 1.0 + min(0.35, 0.1 * values + (0.1 * marks if question_type == "requirements" else 0))
    return 1.0


def numbers_in(text: str) -> set[str]:
    return {m.group(0).replace(",", "") for m in NUMBER.finditer(text)}


# ------------------------------------------------------------------------------------------ evidence
@dataclass
class Passage:
    id: str
    unit_id: str
    start: int
    end: int
    text: str                       # whitespace collapsed, headers masked: what the model reads
    tokens: Counter
    score: float = 0.0
    methods: list[str] = field(default_factory=list)
    note: str | None = None         # for knowledge-graph evidence: the relationship or claim it supports
    raw: str | None = None          # the same text with the page's spacing (columns), for the value checks


class EvidenceSelector:
    """Passages for a question from one project's pages (the retriever only holds that project)."""

    def __init__(self, lexical: KnowledgeService) -> None:
        self.lexical = lexical
        self.pages = lexical.pages
        self._masked: dict[str, str] = {}
        self._boilerplate: dict[str, set[str]] | None = None

    @classmethod
    def cached(cls, lexical: KnowledgeService) -> "EvidenceSelector":
        """One selector per loaded page cache (header detection reads every page once)."""
        selector = getattr(lexical, "_evidence_selector", None)
        if selector is None or selector.pages is not lexical.pages:
            selector = cls(lexical)
            lexical._evidence_selector = selector
        return selector

    # ----------------------------------------------------------------- page cleaning
    def boilerplate(self) -> dict[str, set[str]]:
        """Per document, lines repeated on many pages (running headers and footers)."""
        if self._boilerplate is None:
            pages_of: dict[str, list[str]] = defaultdict(list)
            for unit in self.lexical.pages.values():
                pages_of[unit["document_id"]].append(unit["text"])
            found: dict[str, set[str]] = {}
            for document_id, texts in pages_of.items():
                counts: Counter = Counter()
                for text in texts:
                    counts.update({collapse_whitespace(line) for line in text.splitlines()
                                   if len(collapse_whitespace(line)) >= 12})
                threshold = max(3, 0.2 * len(texts))
                found[document_id] = {line for line, n in counts.items() if n >= threshold}
            self._boilerplate = found
        return self._boilerplate

    def masked(self, unit_id: str) -> str:
        """The page text with running headers and dot leaders replaced by spaces (same length)."""
        cached = self._masked.get(unit_id)
        if cached is None:
            page = self.lexical.pages[unit_id]
            repeated = self.boilerplate().get(page["document_id"], set())
            out = []
            for line in page["text"].splitlines(keepends=True):
                out.append(" " * len(line.rstrip("\r\n")) + line[len(line.rstrip("\r\n")):]
                           if collapse_whitespace(line) in repeated else line)
            cached = mask_dot_leaders("".join(out))
            self._masked[unit_id] = cached
        return cached

    def passages(self, unit_id: str) -> list[tuple[int, int]]:
        """Runs of whole sentences of PASSAGE_WORDS words (the last short run joins the one before)."""
        text = self.masked(unit_id)
        if is_toc_page(self.lexical.pages[unit_id]["text"]):
            return []
        runs, start, end, words = [], None, None, 0
        for s, e in split_sentences(text, max_chars=900):
            count = len(text[s:e].split())
            if not count:
                continue
            if start is not None and words + count > PASSAGE_WORDS[1] and words >= PASSAGE_WORDS[0]:
                runs.append((start, end, words))
                start, words = None, 0
            start = s if start is None else start
            end, words = e, words + count
        if start is not None:
            if runs and words < PASSAGE_WORDS[0] and runs[-1][2] + words <= PASSAGE_WORDS[1] * 1.3:
                runs[-1] = (runs[-1][0], end, runs[-1][2] + words)
            else:
                runs.append((start, end, words))
        return [(s, e) for s, e, _ in runs]

    # ----------------------------------------------------------------- query
    def expand(self, question: str, concept_names: list[list[str]], question_type: str,
               topic: list[str] | None = None) -> dict[str, float]:
        """Term weights: question words 1.0, names and aliases of the concepts it names 0.5, the project's
        topic 0.4 (when the question names no concept), cue words 0.25."""
        weights: dict[str, float] = {}
        for term in tokenize(question):
            weights[term] = 1.0
        for name in topic or []:
            for term in tokenize(name):
                weights.setdefault(term, 0.4)
        for names in concept_names:
            for name in names[:6]:
                for term in tokenize(name):
                    weights.setdefault(term, 0.5)
        for term in cue_terms(question_type):
            weights.setdefault(term, 0.25)
        return weights

    def select(self, ranked_pages: list[tuple[str, list[str], float]], weights: dict[str, float],
               core: set[str], limit: int = MAX_PASSAGES, subjects: list[str] | None = None,
               question_type: str = "general") -> list[Passage]:
        """Score passages on the ranked pages, drop near-duplicates, spread over documents.

        Indexes, reference lists and acronym glossaries are left out (they name everything and explain
        nothing). For definitions and explanations a passage that defines a subject ("X is", "X provides")
        scores higher."""
        idf = {term: self.lexical.idf(term) for term in weights}
        core_weight = sum(idf[t] for t in core) or 1.0
        top_page = ranked_pages[0][2] if ranked_pages else 1.0
        defining = None
        if subjects and question_type in {"definition", "explanation", "components", "general"}:
            names = "|".join(re.escape(s) for s in sorted(set(subjects), key=len, reverse=True) if len(s) >= 2)
            defining = re.compile(rf"\b({names})\b(\s*\([^)]{{1,12}}\))?(\s+\w+){{0,3}}\s+{DEFINING}", re.IGNORECASE)
        candidates: list[Passage] = []
        for unit_id, methods, page_score in ranked_pages[:CANDIDATE_PAGES]:
            if unit_id not in self.lexical.pages:
                continue
            masked = self.masked(unit_id)
            for start, end in self.passages(unit_id):
                text = collapse_whitespace(masked[start:end])
                if low_value(text):
                    continue
                tokens = Counter(tokenize(text))
                matched = [t for t in weights if tokens.get(t)]
                if not matched:
                    continue
                coverage = sum(idf[t] for t in core if tokens.get(t)) / core_weight
                if core and coverage == 0:
                    continue
                score = sum(weights[t] * idf[t] * (1 + math.log(tokens[t])) for t in matched)
                score = score * (0.4 + coverage) + 2.0 * page_score / (top_page or 1.0)
                if defining is not None and defining.search(text):
                    score *= 1.4
                score *= type_boost(question_type, text)
                candidates.append(Passage("", unit_id, start, end, text, tokens, round(score, 3), methods,
                                          raw=masked[start:end]))
        candidates.sort(key=lambda p: (-p.score, p.unit_id, p.start))
        if not candidates:
            return []

        chosen: list[Passage] = []
        per_doc: Counter = Counter()
        per_page: Counter = Counter()

        def take(p: Passage) -> bool:
            document = self.lexical.pages[p.unit_id]["document_id"]
            if per_page[p.unit_id] >= 2 or per_doc[document] >= max(4, limit // 2):
                return False
            words = set(p.tokens)
            for other in chosen:
                union = words | set(other.tokens)
                if union and len(words & set(other.tokens)) / len(union) >= 0.6:
                    return False                                   # near-duplicate passage
            if sum(len(o.text.split()) for o in chosen) + len(p.text.split()) > CONTEXT_WORDS:
                return False
            chosen.append(p)
            per_doc[document] += 1
            per_page[p.unit_id] += 1
            return True

        best = candidates[0].score
        seen_docs: set[str] = set()
        floor = 0.15 if question_type in {"evidence", "cross_document", "comparison"} else 0.35
        for p in candidates:                         # first the best passage of each document that is relevant
            document = self.lexical.pages[p.unit_id]["document_id"]
            if document not in seen_docs and p.score >= floor * best:
                seen_docs.add(document)
                take(p)
        for p in candidates:
            if len(chosen) >= limit:
                break
            if p not in chosen:
                take(p)
        chosen.sort(key=lambda p: -p.score)
        return chosen


# ------------------------------------------------------------------------------------------ quantities
# A value is checked together with its unit, its qualifier (up to, at least, <, >) and the words that state its
# condition. Words belong to the nearest value in the same sentence; a clause boundary (comma, semicolon, "and",
# "while") counts as extra distance, so in "57 kPa during high frequency EVA ... and 101 kPa during other phases"
# "high frequency EVA" belongs to 57 kPa and "other phases" to 101 kPa.
# In page text with its original spacing, a run of 3 or more spaces separates columns of a multi-column page
# (OCHMO p. 6 puts the heading "Oxygen" of one column next to "must contain at least 30% diluent" of another),
# so it ends the reach of a word like a sentence end; a line break is a small distance.
QUANTITY_TOKEN = re.compile(
    r"(?P<gap>(?<=\S)[ \t]{3,}(?=\S))|(?P<line>\n)|(?P<num>(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?)|(?P<word>[A-Za-z][A-Za-z']*)"
    r"|(?P<stop>\.(?=\s|$)|[!?](?=\s|$))|(?P<clause>[;,:•])")
LINE_PENALTY = 2
UNIT_AFTER = re.compile(r"\s?(°\s?[CF]\b|%|[A-Za-z][A-Za-z³²]*(?:/[A-Za-z]+)*)")
IDENTIFIER_BEFORE = re.compile(r"(V2\s*|[A-Za-z]-|\b(?:Table|Figure|Fig\.|Section|Rev\.?|Volume|Vol\.|Chapter|p\.|pp\.)\s?|\[)$",
                               re.IGNORECASE)
LOWER_BOUND = re.compile(r"(>|≥|\bat least|\bminimum|\bmin\.|\bmore than|\bgreater than|\babove|\bexceed\w*|\bover)"
                         r"(?:\s+[A-Za-z][\w/-]*){0,3}\s*$", re.IGNORECASE)
UPPER_BOUND = re.compile(r"(<|≤|\bup to|\bat most|\bmaximum|\bmax\.?|\bless than|\bbelow|\bunder|\bno more than|"
                         r"\bnot (?:to )?exceed\w*)(?:\s+[A-Za-z][\w/-]*){0,3}\s*$", re.IGNORECASE)
CLAUSE_WORDS = {"and", "while", "whereas", "but", "or"}
# Qualifier words are checked as qualifiers (bounds), not as condition words.
QUALIFIER_STEMS = set(tokenize("at least at most minimum maximum max min up to approximately about nearly roughly "
                               "less more greater than exceed exceeds below above over under average"))
CLAUSE_PENALTY = 6
MAX_OWN_DISTANCE = 14
KNOWN_UNITS = {"%", "kpa", "pa", "psia", "psi", "mmhg", "°c", "°f", "kg", "g", "mg", "l", "ml", "kcal", "cal", "w", "kw",
               "kwh", "h", "hr", "hrs", "hour", "hours", "day", "days", "min", "minute", "minutes", "s", "sec",
               "ppm", "m", "m3", "m³", "cm", "mm", "lb", "lbs", "liters", "litres", "liter", "litre", "k", "torr",
               "year", "years", "month", "months", "week", "weeks"}
UNIT_BASE = {"psi": "psia", "liters": "l", "litres": "l", "liter": "l", "litre": "l", "hours": "h", "hour": "h",
             "hr": "h", "hrs": "h", "days": "day", "minutes": "min", "minute": "min", "sec": "s", "lbs": "lb",
             "years": "year", "months": "month", "weeks": "week", "m³": "m3"}


@dataclass
class Quantity:
    value: float
    raw: str
    unit: str | None
    bound: str | None                # "lower", "upper" or None
    identifier: bool                 # a requirement number, table number or year: matched as text only


@dataclass
class QuantityGroup:
    values: list[Quantity]
    words: set[str]                  # stems of the words that state the condition of these values


def _unit(text: str, end: int) -> tuple[str | None, int]:
    match = UNIT_AFTER.match(text, end)
    if not match:
        return None, end
    unit = match.group(1).replace(" ", "")
    base = unit.lower().split("/")[0]
    if base in KNOWN_UNITS or unit.startswith("°") or unit == "%":
        if unit.lower() == "mm" and text[match.end():match.end() + 3].strip().lower().startswith("hg"):
            return "mmHg", text.lower().index("hg", match.end()) + 2
        return unit, match.end()
    return None, end


def unit_base(unit: str | None) -> str | None:
    if not unit:
        return None
    base = unit.lower().split("/")[0]
    return UNIT_BASE.get(base, base)


def units_compatible(a: str | None, b: str | None) -> bool:
    return a is None or b is None or unit_base(a) == unit_base(b)


def quantity_groups(text: str, strict: bool = False) -> list[QuantityGroup]:
    """Values of a text grouped with their parenthetical equivalents ("57 kPa (8.2 psia)") and the condition
    words nearest to them. ``strict``: only words of the value's own clause."""
    items: list[tuple[str, Any]] = []        # ("num", Quantity) | ("word", stem) | ("clause", None) | ("stop", None)
    skip_until = -1
    previous_end = -1
    groups: list[QuantityGroup] = []
    for match in QUANTITY_TOKEN.finditer(text):
        if match.start() < skip_until:
            continue
        if match.group("num"):
            raw = match.group("num")
            unit, unit_end = _unit(text, match.end())
            before = text[max(0, match.start() - 40):match.start()]
            identifier = bool(IDENTIFIER_BEFORE.search(text[max(0, match.start() - 12):match.start()])) or (
                unit is None and len(raw) == 4 and raw.isdigit() and 1900 <= int(raw) <= 2099)
            # Upper first: "must not exceed" and "no more than" contain the lower-bound words "exceed", "more than".
            bound = "upper" if UPPER_BOUND.search(before) else "lower" if LOWER_BOUND.search(before) else None
            quantity = Quantity(float(raw.replace(",", "")), raw, unit, bound, identifier)
            between = text[previous_end:match.start()] if items and items[-1][0] == "num" else None
            if between is not None and re.fullmatch(r"\s*[(/]\s*|\s*\)?\s*[-–]\s*", between):
                groups[-1].values.append(quantity)           # "57 kPa (8.2 psia)", "18°C/75%", "145-155"
            else:
                groups.append(QuantityGroup([quantity], set(tokenize(unit or ""))))
            items.append(("num", len(groups) - 1))
            skip_until = unit_end
            previous_end = unit_end
            continue
        if match.group("word"):
            word = match.group("word")
            if word.lower() in CLAUSE_WORDS:
                items.append(("clause", None))
            else:
                for stem in tokenize(word):
                    items.append(("word", stem))
        elif match.group("stop") or match.group("gap"):
            items.append(("stop", None))
        elif match.group("line"):
            items.append(("line", None))
        elif match.group("clause"):
            items.append(("clause", None))
        previous_end = match.end()
    for index, (kind, value) in enumerate(items):
        if kind != "word":
            continue
        best: tuple[float, int] | None = None
        for direction in (-1, 1):
            distance, position = 0.0, index + direction
            while 0 <= position < len(items):
                kind_here = items[position][0]
                if kind_here == "stop" or (strict and kind_here == "clause"):
                    break
                distance += {"clause": CLAUSE_PENALTY, "line": LINE_PENALTY}.get(kind_here, 1)
                if kind_here == "num":
                    if best is None or distance < best[0]:
                        best = (distance, items[position][1])
                    break
                position += direction
        if best is not None and best[0] <= MAX_OWN_DISTANCE:
            groups[best[1]].words.add(value)
    return groups


def _ranged(text: str, raw: str) -> bool:
    """Whether a value is one end of a range in the text ("between A and B", "A to B", "A-B")."""
    value = re.escape(raw)
    return bool(re.search(rf"\b(between|from|range\w*)\b[^.;]{{0,40}}?(?<![\d.]){value}(?![\d])|(?<![\d.]){value}\s*\S{{0,8}}\s*"
                          rf"(to|-|–|and)\s*\d|\d\s*\S{{0,8}}\s*(to|-|–|and|<|≤)\s*\S{{0,12}}\s*(?<![\d.]){value}(?![\d])", text,
                          re.IGNORECASE))


def _overlap(condition: set[str], words: set[str]) -> float:
    return len(condition & words) / len(condition) if condition else 1.0


def _same(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def check_quantities(statement: str, cited: list[Passage], selected: list[Passage]) -> dict[str, Any]:
    """Each value of a statement against its cited passages: same unit, same qualifier, and the condition words
    nearest to it in the source rather than to another value. Also the other values the selected passages
    give in the same terms (a possible disagreement the answer must not hide)."""
    problems: list[str] = []
    weak: list[str] = []
    other_values: list[dict[str, Any]] = []
    checked = 0
    source_groups = [(p, g) for p in cited for g in quantity_groups(p.raw or p.text)]
    for group, own_clause in zip(quantity_groups(statement), quantity_groups(statement, strict=True)):
        units = set(tokenize(" ".join(q.unit or "" for q in group.values)))
        condition = own_clause.words - units - QUALIFIER_STEMS   # the value's own clause, unless it says too little
        if len(condition) < 2:
            condition = group.words - units - QUALIFIER_STEMS
        for quantity in group.values:
            if quantity.identifier:
                continue
            found = [(p, g, q) for p, g in source_groups for q in g.values if _same(q.value, quantity.value)]
            if not found:
                continue                                       # numbers_in reports a value missing from the source
            fitting = [(p, g, q) for p, g, q in found if units_compatible(quantity.unit, q.unit)]
            if not fitting:
                units = sorted({q.unit for _, _, q in found if q.unit})
                problems.append(f"{quantity.raw} {quantity.unit} has a different unit in the source ({', '.join(units)})")
                continue
            checked += 1
            own_passage, own_group, own_quantity = max(fitting, key=lambda item: _overlap(condition, item[1].words))
            own = _overlap(condition, own_group.words)
            ranged = quantity.bound is None and _ranged(statement, quantity.raw)   # "between 26.2 and 103 kPa"
            said = {"lower": "a lower bound (at least, >)", "upper": "an upper bound (up to, <)", None: "no bound"}
            if quantity.bound and own_quantity.bound is None:
                # The page layout can separate a source's "≤" from its value (OCHMO p. 6): not shown as source-stated.
                weak.append(f"{quantity.raw} is stated as {said[quantity.bound]}; no bound was found next to it in the source")
            elif quantity.bound != own_quantity.bound and own_quantity.bound and not ranged:
                problems.append(f"{quantity.raw} is stated as {said[quantity.bound]} but the source gives "
                                f"{said[own_quantity.bound]}")
                continue
            others = [(p, g) for p, g in source_groups
                      if not any(_same(q.value, quantity.value) for q in g.values)
                      and any(not q.identifier and units_compatible(quantity.unit, q.unit) for q in g.values)]
            if len(condition) >= 2 and others:
                other_passage, other_group = max(others, key=lambda item: _overlap(condition, item[1].words))
                other = _overlap(condition, other_group.words)
                # A condition word only the other value has ("resting") is evidence even when most words are shared.
                own_only = (condition & own_group.words) - other_group.words
                other_only = (condition & other_group.words) - own_group.words
                if other >= 0.5 and (other - own >= 0.4 or (other_only and not own_only and other - own >= 0.25)):
                    value = other_group.values[0]
                    problems.append(f"in the source the condition ({', '.join(sorted(condition & other_group.words))}) "
                                    f"goes with {value.raw} {value.unit or ''}".rstrip() + f", not {quantity.raw}")
                    continue
            if len(condition) >= 3 and own < 0.2:
                weak.append(f"the condition of {quantity.raw} is not stated next to it in the source")
            if len(condition) >= 3 and quantity.unit:
                for passage in selected:
                    for g in quantity_groups(passage.raw or passage.text):
                        for q in g.values:
                            if (not q.identifier and q.unit and unit_base(q.unit) == unit_base(quantity.unit)
                                    and not _same(q.value, quantity.value) and _overlap(condition, g.words) >= 0.75
                                    and not any(o["passage"] == passage.id and o["value"] == q.raw for o in other_values)):
                                other_values.append({"value": q.raw, "unit": q.unit, "passage": passage.id})
    return {"problems": problems, "weak": weak, "values_checked": checked, "other_values": other_values[:3]}


# ------------------------------------------------------------------------------------------ synthesis
class UnavailableModel:
    """Stands in for a text model the router refused, so each answer fails with the router's reason."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        self.model = None

    def complete(self, system: str, messages: Any, schema: dict[str, Any] | None, **options: Any) -> Any:
        raise LLMFatalError(self.reason)


def document_codes(passages: list[Passage], title_of: Callable[[str], str]) -> dict[str, str]:
    """Document title -> short code (D1, D2, ...) in order of first passage."""
    documents: dict[str, str] = {}
    for p in passages:
        documents.setdefault(title_of(p.unit_id), f"D{len(documents) + 1}")
    return documents


def name_documents(data: dict[str, Any], documents: dict[str, str]) -> None:
    """Replace the codes D1, D2 the model may still write with the document titles."""
    titles = {code: title for title, code in documents.items()}
    swap = lambda text: re.sub(r"\bD(\d+)\b", lambda m: titles.get(m.group(0), m.group(0)), str(text or ""))  # noqa: E731
    for section in data.get("sections") or []:
        section["heading"] = swap(section.get("heading", ""))
        for point in section.get("points") or []:
            point["text"] = swap(point.get("text", ""))
        for row in section.get("rows") or []:
            row["cells"] = [swap(c) for c in row.get("cells") or []]
    for conflict in data.get("conflicts") or []:
        conflict["text"] = swap(conflict.get("text", ""))
    data["gaps"] = [swap(g) for g in data.get("gaps") or []]


def passage_block(passages: list[Passage], title_of: Callable[[str], str], page_of: Callable[[str], int]) -> str:
    """Documents listed once (D1, D2, ...), then the passages, each with its document and page."""
    documents = document_codes(passages, title_of)
    lines = ["Documents: " + "; ".join(f"{code} = {title}" for title, code in documents.items()), ""]
    for p in passages:
        note = f" (knowledge graph: {p.note})" if p.note else ""
        lines.append(f"[{p.id}] {documents[title_of(p.unit_id)]} p. {page_of(p.unit_id)}{note}: {p.text}")
    return "\n".join(lines)


def structure_errors(data: Any) -> list[str]:
    if not isinstance(data, dict):
        return ["the answer must be a JSON object"]
    errors = []
    if data.get("status") not in {"answered", "partial", "insufficient", "ambiguous"}:
        errors.append("status must be answered, partial, insufficient or ambiguous")
    if not isinstance(data.get("sections"), list):
        errors.append("sections must be a list")
    elif data.get("status") in {"answered", "partial"} and not data["sections"]:
        errors.append("an answered question needs at least one section")
    return errors


IDS = re.compile(r"\[\s*(P\d+(?:\s*[,;]\s*P?\d+)*)\s*\]", re.IGNORECASE)


def _ids(text: str) -> list[str]:
    out = []
    for group in IDS.findall(text):
        for part in re.split(r"\s*[,;]\s*", group):
            part = part.upper()
            out.append(part if part.startswith("P") else f"P{part}")
    return list(dict.fromkeys(out))


def _clean(text: str) -> str:
    return collapse_whitespace(IDS.sub("", str(text or "")))


def parse_lines(text: str, cut_off: bool = False) -> tuple[dict[str, Any] | None, str | None]:
    """The line format (or, as a fallback, the earlier JSON object) as {status, sections, conflicts, gaps}.

    A repeated line is dropped. When the answer was cut off at the output limit its unfinished last line is
    dropped and ``truncated`` is set, so only complete statements are checked and shown."""
    raw = (text or "").strip()
    if raw.startswith("{") or raw.startswith("```json"):
        data, error = parse_answer(raw)
        if error is None:
            return data, None
        if not cut_off:
            return None, error
    lines = (text or "").replace("\r", "").split("\n")
    if cut_off and lines and not (text or "").endswith("\n"):
        lines = lines[:-1]
    data: dict[str, Any] = {"status": None, "sections": [], "conflicts": [], "gaps": [], "clarification": "",
                            "truncated": cut_off, "repeated_lines": 0}
    seen: set[str] = set()

    def section(fmt: str) -> dict[str, Any]:
        if not data["sections"] or (data["sections"][-1]["format"] == "table") != (fmt == "table"):
            if data["sections"] and not data["sections"][-1]["points"] and not data["sections"][-1]["rows"]:
                data["sections"][-1]["format"] = fmt
            else:
                data["sections"].append({"heading": "", "format": fmt, "points": [], "columns": [], "rows": []})
        current = data["sections"][-1]
        if current["format"] == "paragraph" and fmt == "bullets" and not current["points"]:
            current["format"] = "bullets"
        return current

    for line in lines:
        line = line.strip().strip("`")
        if not line:
            continue
        key = collapse_whitespace(IDS.sub("", line)).lower()
        if key in seen:
            data["repeated_lines"] += 1
            continue
        seen.add(key)
        upper = line.upper()
        if upper.startswith("STATUS:"):
            value = re.sub(r"[^a-z]", " ", line.split(":", 1)[1].lower()).split()
            data["status"] = next((v for v in value if v in {"answered", "partial", "insufficient", "ambiguous"}), None)
        elif upper.startswith("CLARIFY:"):
            data["clarification"] = _clean(line.split(":", 1)[1])
        elif upper.startswith("GAP:"):
            data["gaps"].append(_clean(line.split(":", 1)[1]))
        elif upper.startswith("CONFLICT:"):
            data["conflicts"].append({"text": line.split(":", 1)[1], "sources": _ids(line)})
        elif line.startswith("#"):
            data["sections"].append({"heading": _clean(line.lstrip("#")), "format": "paragraph", "points": [],
                                     "columns": [], "rows": []})
        elif line.startswith("|"):
            cells = [_clean(c) for c in IDS.sub("", line).strip().strip("|").split("|")]
            current = section("table")
            if re.fullmatch(r"[\s|:-]+", line):
                continue                                            # markdown separator row
            if not _ids(line) and not current["columns"] and not current["rows"]:
                current["columns"] = cells
            else:
                current["rows"].append({"cells": cells, "sources": _ids(line)})
        elif re.match(r"^([-*•~]|\d+[.)])\s+", line):
            basis = "interpretation" if line.startswith("~") else "source"
            body = re.sub(r"^([-*•~]|\d+[.)])\s+", "", line)
            section("bullets")["points"].append({"text": body, "sources": _ids(body), "basis": basis})
        elif not data["sections"] and line.endswith(":") and len(line.split()) <= 8:
            data["sections"].append({"heading": _clean(line.rstrip(":")), "format": "paragraph", "points": [],
                                     "columns": [], "rows": []})
        else:
            section("paragraph")["points"].append({"text": line, "sources": _ids(line), "basis": "source"})
    data["sections"] = [s for s in data["sections"] if s["points"] or s["rows"]]
    cited_any = any(p["sources"] for s in data["sections"] for p in s["points"]) or         any(r["sources"] for s in data["sections"] for r in s["rows"])
    if data["status"] is None and not cited_any:
        return None, "the answer is not in the line format (no STATUS line and no statement with passage ids)"
    if data["status"] is None:
        if not data["sections"]:
            return None, "the answer has no STATUS line and no statements"
        data["status"] = "answered"
    if data["status"] in {"answered", "partial"} and not data["sections"]:
        return None, "the answer has a STATUS but no statements"
    if cut_off and data["status"] == "answered":
        data["status"] = "partial"
    return data, None


def parse_answer(text: str) -> tuple[Any, str | None]:
    """The JSON object in a model answer (code fences tolerated) and the first problem with it."""
    raw = (text or "").strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    try:
        data = json.loads(raw)
    except ValueError as exc:
        return None, f"the answer is not valid JSON ({exc})"
    errors = structure_errors(data)
    return data, ("; ".join(errors) if errors else None)


def verify(data: dict[str, Any], passages: dict[str, Passage], numbering: dict[str, int],
           titles: list[str] | None = None) -> dict[str, Any]:
    """Keep the statements their cited passages support; mark partly supported ones as interpretations.

    Removed: no cited passage given, a number not in the cited passages, a value with another unit or
    qualifier than the source gives it, a value moved to another value's condition. Shown as an
    interpretation: words only partly in the passages, or a value whose condition is not next to it."""
    removed: list[dict[str, str]] = []
    selected = list(passages.values())

    def check(text: str, sources: list[str], basis: str) -> dict[str, Any] | None:
        text = _clean(text)
        if not text:
            return None
        cited = [s.strip().upper() for s in sources if str(s).strip().upper() in passages]
        cited = list(dict.fromkeys(cited))
        if not cited:
            removed.append({"text": text, "reason": "it cites no passage it was given"})
            return None
        evidence_text = " ".join(passages[s].text for s in cited)
        checked_text = text
        for title in sorted(titles or [], key=len, reverse=True):     # "BVAD2-1-2022" is a name, not a value
            checked_text = checked_text.replace(title, " ")
        missing = numbers_in(checked_text) - numbers_in(evidence_text)
        if missing:
            removed.append({"text": text, "reason": f"the number {sorted(missing)[0]} is not in the cited passages"})
            return None
        quantities = check_quantities(checked_text, [passages[s] for s in cited], selected)
        if quantities["problems"]:
            removed.append({"text": text, "reason": quantities["problems"][0]})
            return None
        words = set(tokenize(text))
        found = set().union(*(set(passages[s].tokens) for s in cited))
        support = len(words & found) / len(words) if words else 0.0
        if support < MIN_SUPPORT:
            removed.append({"text": text, "reason": "its words are not in the cited passages"})
            return None
        stated = basis == "source" and support >= SOURCE_SUPPORT and not quantities["weak"]
        others = [o for o in quantities["other_values"] if o["passage"] not in cited]
        for s in cited + [o["passage"] for o in others]:
            numbering.setdefault(s, len(numbering) + 1)
        return {"text": text, "sources": cited, "basis": "source" if stated else "interpretation",
                "support": round(support, 2), "values_checked": quantities["values_checked"],
                "notes": quantities["weak"], "other_values": others}

    sections = []
    for section in data.get("sections") or []:
        heading = _clean(section.get("heading", ""))
        fmt = section.get("format") if section.get("format") in {"paragraph", "bullets", "table"} else "paragraph"
        points = [p for p in (check(x.get("text", ""), x.get("sources") or [], x.get("basis", "source"))
                              for x in section.get("points") or [] if isinstance(x, dict)) if p]
        columns = [_clean(c) for c in section.get("columns") or []] if fmt == "table" else []
        rows = []
        for row in section.get("rows") or [] if fmt == "table" else []:
            if not isinstance(row, dict):
                continue
            cells = [_clean(c) for c in row.get("cells") or []]
            label = ", ".join(f"{c}: {v}" for c, v in zip(columns, cells)) if len(columns) == len(cells) else " ".join(cells)
            checked = check(label, row.get("sources") or [], "source")
            if checked:
                rows.append({"cells": cells, "sources": checked["sources"], "basis": checked["basis"],
                             "other_values": checked["other_values"]})
        if fmt == "table" and not rows:
            fmt = "bullets" if len(points) > 1 else "paragraph"
        if points or rows:
            sections.append({"heading": heading, "format": fmt, "points": points, "columns": columns, "rows": rows})
    conflicts = [c for c in (check(x.get("text", ""), x.get("sources") or [], "source")
                             for x in data.get("conflicts") or [] if isinstance(x, dict)) if c]
    return {"sections": sections, "conflicts": conflicts, "removed": removed,
            "gaps": [_clean(g) for g in data.get("gaps") or [] if _clean(g)]}


@dataclass
class Structured:
    ok: bool
    data: dict[str, Any] | None
    attempts: list[dict[str, Any]]
    error: str | None = None


def ask_structured(call: Callable[[list[dict[str, Any]]], Any], prompt: str, max_retries: int) -> Structured:
    """Ask once, then ask for a corrected answer up to ``max_retries`` times. Fatal model errors propagate.
    An answer cut off at the output limit is used as far as it is complete, never asked again."""
    messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
    attempts: list[dict[str, Any]] = []
    error: str | None = None
    for attempt in range(max_retries + 1):
        try:
            response = call(messages)
        except LLMFatalError:
            raise
        except LLMError as exc:
            error = str(exc)
            attempts.append({"attempt": attempt + 1, "error": error})
            if not exc.retryable:
                break
            continue
        cut_off = response.stop_reason == "max_tokens"
        data, error = parse_lines(response.text, cut_off)
        attempts.append({"attempt": attempt + 1, "error": error, "usage": response.usage,
                         "stop_reason": response.stop_reason, "chars": len(response.text or ""),
                         "text": (response.text or "")[:20000]})
        if error is None:
            return Structured(True, data, attempts)
        if cut_off:
            error = f"the answer was cut off at the output limit before a complete statement ({error})"
            break                                    # asking again runs into the same limit
        messages = messages + [{"role": "assistant", "content": response.text or "(empty answer)"},
                               {"role": "user", "content": f"That answer cannot be used: {error}. Reply again in "
                                                           "the line format, starting with STATUS:."}]
    return Structured(False, None, attempts, error)


def synthesize(question: str, question_type: str, passages: list[Passage], model: TextModel | None,
               title_of: Callable[[str], str], page_of: Callable[[str], int],
               citation: Callable[[Passage], dict[str, Any]], max_retries: int = 1) -> dict[str, Any]:
    """The written answer. Status "failed" (with the error) when no checked answer could be produced."""
    started = time.perf_counter()
    words, max_tokens = BUDGET.get(question_type, BUDGET["general"])
    base = {"prompt_version": ANSWER_PROMPT_VERSION, "model": getattr(model, "model", None),
            "question_type": question_type, "passages_used": len(passages), "output_limit": max_tokens}

    def failed(error: str, attempts: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        logger.warning("Answer synthesis failed for %r: %s", question, error)
        return {**base, "status": "failed", "error": error, "sections": [], "conflicts": [], "gaps": [],
                "removed": [], "citations": [], "timing": _timing(attempts or [], started, None),
                "took_ms": round((time.perf_counter() - started) * 1000)}

    if model is None:
        return failed("No text model is configured for writing answers.")
    if not passages:
        return failed("No passage was selected to answer from.")
    prompt = user_prompt(question, question_type, passage_block(passages, title_of, page_of))
    options = {"options": {"num_predict": max_tokens}} if getattr(model, "supports_options", False) else {}

    def call(messages: Any) -> Any:
        try:
            return model.complete(SYSTEM_PROMPT, messages, None, **options)
        except LLMError as exc:
            if "timed out" in str(exc).lower():     # asking again would only wait as long again
                raise LLMError(str(exc), retryable=False) from exc
            raise

    try:
        result = ask_structured(call, prompt, max_retries)
    except LLMFatalError as exc:
        return failed(f"The text model is unavailable: {exc}")
    except LLMError as exc:                                     # ask_structured normally records these
        return failed(f"The text model failed: {exc}")
    if not result.ok or result.data is None:
        return failed(f"The model did not return a valid answer after {len(result.attempts)} attempt(s): "
                      f"{result.error}", result.attempts)
    generated = time.perf_counter()
    data = result.data
    codes = document_codes(passages, title_of)
    name_documents(data, codes)
    by_id = {p.id: p for p in passages}
    numbering: dict[str, int] = {}
    checked = verify(data, by_id, numbering, list(codes))
    status = data["status"]
    if status in {"answered", "partial"} and not checked["sections"]:
        out = failed("None of the model's statements could be verified against the passages, so none is shown.",
                     result.attempts)
        out["removed"] = checked["removed"]
        return out
    if data.get("truncated"):
        checked["gaps"].append(f"The answer reached the output limit for this kind of question ({max_tokens} "
                               "tokens); what it would have said after that point is missing.")
    citations = sorted(({"n": n, "passage": pid, **citation(by_id[pid])} for pid, n in numbering.items()),
                       key=lambda c: c["n"])
    usage = [a.get("usage") for a in result.attempts if a.get("usage")]
    return {**base, "status": status, "clarification": _clean(data.get("clarification", "")) or None, **checked,
            "truncated": bool(data.get("truncated")), "repeated_lines": data.get("repeated_lines", 0),
            "numbering": numbering, "citations": citations, "attempts": len(result.attempts),
            "usage": usage[-1] if usage else None, "timing": _timing(result.attempts, started, generated),
            "took_ms": round((time.perf_counter() - started) * 1000)}


def _timing(attempts: list[dict[str, Any]], started: float, generated: float | None) -> dict[str, Any]:
    """Where the time went: the model's own load, prompt reading and writing times (Ollama reports them),
    the wall time of the model calls and of the checks."""
    usage = [a.get("usage") or {} for a in attempts]
    now = time.perf_counter()
    return {"model_calls": len(attempts),
            "load_ms": sum(u.get("load_ms", 0) for u in usage), "prompt_ms": sum(u.get("prompt_ms", 0) for u in usage),
            "generate_ms": sum(u.get("generate_ms", 0) for u in usage),
            "input_tokens": sum(u.get("input_tokens", 0) for u in usage),
            "output_tokens": sum(u.get("output_tokens", 0) for u in usage),
            "model_wall_ms": round(((generated or now) - started) * 1000),
            "check_ms": round((now - generated) * 1000) if generated else 0}


# ------------------------------------------------------------------------------------------ deterministic extras
def stated_values(passages: list[Passage], weights: dict[str, float], text_of: Callable[[Passage], str],
                  limit: int = 10) -> list[tuple[Passage, int, int]]:
    """Sentences of the passages that state a value with a unit and use a word of the question: listed as
    they are, so a value the written answer leaves out is still in front of the reader."""
    out: list[tuple[float, Passage, int, int]] = []
    for passage in passages:
        text = text_of(passage)
        for s, e in split_sentences(text, max_chars=400):
            sentence = text[s:e]
            groups = quantity_groups(sentence)
            if not any(q.unit and not q.identifier for g in groups for q in g.values):
                continue
            score = sum(weights.get(t, 0) for t in set(tokenize(sentence)))
            if score >= 1.0:
                out.append((score, passage, s, e))
    out.sort(key=lambda item: -item[0])
    seen: set[str] = set()
    picked = []
    for _, passage, s, e in out:
        key = collapse_whitespace(text_of(passage)[s:e]).lower()
        if key not in seen:
            seen.add(key)
            picked.append((passage, s, e))
        if len(picked) == limit:
            break
    return picked
