"""Evaluation of the Assistant's written answers against a labelled question set (evaluation/datasets/).

Runs each question through the same service the web page uses (``research_answer``: retrieval, the text
model, the checks) and scores the answer it returns:

- fact recall: share of the reference facts that some statement of the answer states (string match, see the
  dataset notes);
- precision (automatic): statements that state a reference fact and relate no value wrongly, over those
  plus the statements that relate a value wrongly. Statements that match no reference fact are counted as
  "unjudged" and listed for a person to read; they are not counted either way;
- citation correctness: share of statements whose cited pages include a page of the fact they state
  (facts), and share of all statements citing a page the question's reference pages include (relevant);
- numerical relationship accuracy: for each reference value the answer states, whether the clause stating
  it carries its condition and qualifier and none of the conditions of other values;
- documents: for source questions, the required documents named or cited, and the deterministic documents
  overview;
- evidence page recall: share of the reference pages among the passages given to the model;
- time (retrieval, model, checks) and failures.

``retrieval_benchmark`` compares evidence page recall with and without semantic retrieval using vectors
held in memory only (nothing is written to the database).
"""

from __future__ import annotations

import json
import re
import statistics
import time
from pathlib import Path
from typing import Any, Callable

QUALIFIERS = {
    "upper": r"no more than|not exceed|<|≤|up to|maximum|max\b|below|less than|at most|limit",
    "lower": r"at least|>|≥|minimum|more than|over\b|above|greater than|exceed",
}
QUALIFIERS["any"] = QUALIFIERS["upper"] + "|" + QUALIFIERS["lower"]
DOCUMENT_NAMES = {"ochmo": ["ochmo", "human-centered", "technical brief"],
                  "bvad": ["bvad", "baseline values"],
                  "vhab": ["v-hab", "polar sortie", "ices-2023"],
                  "std": ["man-systems", "nasa-std-3000", "3000b"]}


def load(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _document_keys(app: Any, project: str, dataset: dict[str, Any]) -> dict[str, str]:
    """document id -> dataset key, from the file names the dataset lists."""
    by_name = {d["filename"]: d["_id"] for d in app.store.documents.find({"project_id": project},
                                                                          {"filename": 1})}
    keys = {}
    for key, filename in dataset["documents"].items():
        if filename not in by_name:
            raise ValueError(f"The project has no document named {filename}")
        keys[by_name[filename]] = key
    return keys


def statements(answer: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not answer:
        return []
    out = []
    for section in answer.get("sections", []):
        for point in section.get("points", []):
            out.append({"text": point["text"], "sources": point["sources"], "basis": point.get("basis")})
        columns = section.get("columns") or []
        for row in section.get("rows", []):
            cells = row["cells"]
            text = "; ".join(f"{c}: {v}" for c, v in zip(columns, cells)) if len(columns) == len(cells) else " ".join(cells)
            out.append({"text": text, "sources": row["sources"], "basis": row.get("basis")})
    for conflict in answer.get("conflicts", []):
        out.append({"text": conflict["text"], "sources": conflict["sources"], "basis": conflict.get("basis")})
    return out


def _matches(text: str, alternatives: list[list[str]]) -> bool:
    low = text.lower()
    return any(all(part in low for part in alternative) for alternative in alternatives)


def _clauses(text: str) -> list[tuple[int, int]]:
    bounds = [0] + [m.end() for m in re.finditer(r"[;,]|\band\b|\bwhile\b|\bwhereas\b|\bbut\b", text)] + [len(text)]
    return list(zip(bounds, bounds[1:]))


def value_relations(text: str, value: dict[str, Any]) -> list[str]:
    """For each place the text states the value: "correct", "wrong" or "unpaired"."""
    out = []
    low = text.lower()
    for match in re.finditer(rf"(?<![\d.]){re.escape(value['value'])}(?!\.?\d)", low):
        clause = next(low[s:e] for s, e in _clauses(low) if s <= match.start() < e)
        position = match.start() - low.find(clause)
        near = lambda words: min((abs(clause.find(w) - position) for w in words if w in clause), default=None)  # noqa: E731
        good, bad = near(value.get("with", [])), near(value.get("never_with", []))
        if bad is not None and (good is None or bad < good):
            out.append("wrong")
            continue
        if value.get("qualifier") and not re.search(QUALIFIERS[value["qualifier"]], low[max(0, match.start() - 30):match.start()]):
            out.append("wrong")                       # the qualifier the source gives was dropped
            continue
        if good is not None:
            out.append("correct")
        elif any(w in low for w in value.get("with", [])) and not any(w in low for w in value.get("never_with", [])):
            out.append("correct")                     # the condition is elsewhere in the same statement
        else:
            out.append("unpaired")
    return out


def score(item: dict[str, Any], result: dict[str, Any], keys: dict[str, str]) -> dict[str, Any]:
    answer = result.get("answer")
    relevant = {tuple(p) for p in item["relevant"]}
    citations = {c["passage"]: (keys.get(c["document_id"]), c["page_number"]) for c in (answer or {}).get("citations", [])}
    rows = statements(answer)
    for row in rows:
        row["pages"] = sorted({citations[s] for s in row["sources"] if s in citations}, key=str)
        row["facts"] = [f["id"] for f in item["facts"] if _matches(row["text"], f["match"])]
        row["values"] = {v["value"]: value_relations(row["text"], v) for v in item.get("values", [])}
        row["values"] = {k: v for k, v in row["values"].items() if v}
        row["wrong_value"] = any("wrong" in v for v in row["values"].values())
        row["judged"] = "incorrect" if row["wrong_value"] else "correct" if row["facts"] else "unjudged"
    stated = {f["id"] for row in rows if row["judged"] == "correct" for f in item["facts"] if f["id"] in row["facts"]}
    fact_citations = [any(tuple(p) in {tuple(q) for q in next(f for f in item["facts"] if f["id"] == fid)["pages"]}
                          for p in row["pages"]) for row in rows for fid in row["facts"]]
    relations = [r for row in rows for values in row["values"].values() for r in values]
    evidence_pages = {(keys.get(p["document_id"]), p["page_number"]) for p in result.get("passages", [])}
    named = {key for key, names in DOCUMENT_NAMES.items()
             if any(name in " ".join(r["text"].lower() for r in rows) for name in names)}
    cited_documents = {page[0] for row in rows for page in row["pages"]}
    out = {
        "id": item["id"], "category": item["category"], "question": item["question"],
        "status": (answer or {}).get("status", "abstained" if result.get("abstained") else "none"),
        "error": (answer or {}).get("error"),
        "facts": len(item["facts"]), "facts_stated": len(stated), "fact_recall": len(stated) / len(item["facts"]),
        "statements": len(rows), "correct": sum(r["judged"] == "correct" for r in rows),
        "incorrect": sum(r["judged"] == "incorrect" for r in rows),
        "unjudged": sum(r["judged"] == "unjudged" for r in rows),
        "fact_citations_correct": sum(fact_citations), "fact_citations": len(fact_citations),
        "citations_on_relevant_pages": sum(1 for r in rows if relevant & set(r["pages"])),
        "value_relations": {k: relations.count(k) for k in ("correct", "wrong", "unpaired")},
        "evidence_page_recall": len(relevant & evidence_pages) / len(relevant),
        "removed": len((answer or {}).get("removed", [])),
        "removed_reasons": [r["reason"] for r in (answer or {}).get("removed", [])],
        "truncated": bool((answer or {}).get("truncated")),
        "timing": (answer or {}).get("timing", {}), "took_ms": result.get("took_ms"),
        "rows": rows,
    }
    if "documents_required" in item:
        found = named | cited_documents
        overview = {keys.get(d["document_id"]) for d in result.get("documents", [])}
        allowed = set(item["documents_required"]) | set(item.get("documents_acceptable", []))
        out["documents"] = {"required": item["documents_required"], "named_or_cited": sorted(found),
                            "recall": len(set(item["documents_required"]) & found) / len(item["documents_required"]),
                            "precision": len(found & allowed) / len(found) if found else None,
                            "overview": sorted(o for o in overview if o),
                            "overview_recall": len(set(item["documents_required"]) & overview) / len(item["documents_required"])}
    return out


def summarize(scores: list[dict[str, Any]]) -> dict[str, Any]:
    if not scores:
        return {"questions": 0}
    answered = [s for s in scores if s["status"] not in {"failed", "abstained", "none"}]
    correct, incorrect = sum(s["correct"] for s in scores), sum(s["incorrect"] for s in scores)
    relations = {k: sum(s["value_relations"][k] for s in scores) for k in ("correct", "wrong", "unpaired")}
    timed = [s for s in scores if not s.get("timing_suspect")]          # a sleep during the call is not a time
    times = [s["took_ms"] / 1000 for s in timed if s["took_ms"]]
    total_statements = sum(s["statements"] for s in scores)
    docs = [s["documents"] for s in scores if "documents" in s]
    return {
        "questions": len(scores), "failed": sum(s["status"] == "failed" for s in scores),
        "failure_rate": sum(s["status"] == "failed" for s in scores) / len(scores),
        "partial": sum(s["status"] == "partial" for s in scores),
        "fact_recall": statistics.mean(s["fact_recall"] for s in scores),
        "fact_recall_answered": statistics.mean(s["fact_recall"] for s in answered) if answered else None,
        "statements": total_statements, "correct": correct, "incorrect": incorrect,
        "unjudged": sum(s["unjudged"] for s in scores),
        "precision_auto": correct / (correct + incorrect) if correct + incorrect else None,
        "fact_citation_correctness": (sum(s["fact_citations_correct"] for s in scores) /
                                      max(1, sum(s["fact_citations"] for s in scores))),
        "citations_on_relevant_pages": sum(s["citations_on_relevant_pages"] for s in scores) / max(1, total_statements),
        "value_relations": relations,
        "numerical_relationship_accuracy": (relations["correct"] / (relations["correct"] + relations["wrong"])
                                            if relations["correct"] + relations["wrong"] else None),
        "evidence_page_recall": statistics.mean(s["evidence_page_recall"] for s in scores),
        "document_recall": statistics.mean(d["recall"] for d in docs) if docs else None,
        "document_overview_recall": statistics.mean(d["overview_recall"] for d in docs) if docs else None,
        "removed_statements": sum(s["removed"] for s in scores),
        "truncated": sum(s["truncated"] for s in scores),
        "time_s": {"median": statistics.median(times), "max": max(times), "total": sum(times)} if times else None,
        "timing_suspect": sum(1 for s in scores if s.get("timing_suspect")),
        "retrieval_ms_median": statistics.median(s["timing"].get("retrieval_ms", 0) for s in timed) if timed else None,
        "prompt_tokens_median": statistics.median(s["timing"].get("input_tokens", 0) for s in scores),
        "output_tokens_median": statistics.median(s["timing"].get("output_tokens", 0) for s in scores),
        "prompt_s_median": statistics.median(s["timing"].get("prompt_ms", 0) for s in timed) / 1000 if timed else None,
        "generate_s_median": statistics.median(s["timing"].get("generate_ms", 0) for s in timed) / 1000 if timed else None,
    }


MS_PER_TOKEN_LIMIT = 2000      # measured about 180 ms per written token; far more means the machine slept


def free_memory_gb() -> float | None:
    try:
        import psutil
        return psutil.virtual_memory().available / 1e9
    except Exception:                                   # psutil missing: the guard is off, and says so in the log
        return None


def timing_suspect(result: dict[str, Any]) -> bool:
    """True when the model's own timers count far more time per token than this machine needs (a sleep or
    standby during the call), so the answer's times must not be reported as response times."""
    timing = (result.get("answer") or {}).get("timing") or {}
    tokens = timing.get("output_tokens") or 0
    return bool(tokens) and timing.get("generate_ms", 0) / tokens > MS_PER_TOKEN_LIMIT


def run(app: Any, project: str, dataset_path: Path, out_dir: Path, only: set[str] | None = None,
        progress: Callable[[str], None] = print, resume: bool = False, max_minutes: float | None = None,
        min_free_gb: float = 1.0) -> dict[str, Any]:
    """Answer every question with the real model and score it. Writes each answer as it is ready (the
    checkpoint), a timestamped progress.log, and results.json.

    resume: questions whose answer file exists are scored from it, not asked again. max_minutes: no new question
    starts after this. min_free_gb: no new question starts while less memory than this is free (the run stops,
    reports what is missing, and can be resumed). Each model call has the Ollama timeout (KM_OLLAMA_TIMEOUT)."""
    dataset = load(dataset_path)
    keys = _document_keys(app, project, dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "progress.log"

    def log(message: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        progress(line)

    started_run = time.perf_counter()
    scores, skipped = [], []
    items = [item for item in dataset["questions"] if not only or item["id"] in only]
    log(f"start: {len(items)} questions, resume={resume}, max_minutes={max_minutes}, min_free_gb={min_free_gb}")
    for item in items:
        path = out_dir / f"{item['id']}.json"
        if resume and path.exists():
            result = json.loads(path.read_text(encoding="utf-8"))
            log(f"{item['id']}: scored from the saved answer")
        else:
            elapsed = (time.perf_counter() - started_run) / 60
            free = free_memory_gb()
            if max_minutes is not None and elapsed >= max_minutes:
                skipped.append({"id": item["id"], "reason": f"maximum runtime of {max_minutes} min reached"})
                log(f"{item['id']}: not started, maximum runtime reached ({elapsed:.1f} min)")
                continue
            if free is not None and free < min_free_gb:
                skipped.append({"id": item["id"], "reason": f"only {free:.1f} GB memory free"})
                log(f"{item['id']}: not started, only {free:.1f} GB memory free (needs {min_free_gb})")
                continue
            log(f"{item['id']}: asking ({'unknown' if free is None else f'{free:.1f} GB'} free)")
            started = time.perf_counter()
            result = app.research_answer(project, item["question"])
            result["wall_s"] = round(time.perf_counter() - started, 1)
            result["timing_suspect"] = timing_suspect(result)
            path.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        scored = score(item, result, keys)
        scored["timing_suspect"] = bool(result.get("timing_suspect") or timing_suspect(result))
        scores.append(scored)
        log(f"{item['id']}: {scored['status']}, facts {scored['facts_stated']}/{scored['facts']}, "
            f"statements {scored['statements']} (incorrect {scored['incorrect']}, unjudged {scored['unjudged']}), "
            f"values {scored['value_relations']}, {result.get('wall_s')} s"
            + (" (timing suspect: the machine slept)" if scored["timing_suspect"] else ""))
    report = {"dataset": dataset["name"], "version": dataset["version"], "complete": not skipped,
              "not_run": skipped, "summary": summarize(scores), "questions": scores}
    (out_dir / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str),
                                          encoding="utf-8")
    log(f"end: {len(scores)} scored, {len(skipped)} not run")
    return report


def rescore(dataset_path: Path, out_dir: Path, keys: dict[str, str]) -> dict[str, Any]:
    """Score saved answers again (after a change to the dataset or the scoring), without the model."""
    dataset = load(dataset_path)
    scores = []
    for item in dataset["questions"]:
        path = out_dir / f"{item['id']}.json"
        if path.exists():
            result = json.loads(path.read_text(encoding="utf-8"))
            scores.append({**score(item, result, keys), "timing_suspect": timing_suspect(result)})
    return {"dataset": dataset["name"], "summary": summarize(scores), "questions": scores}


# ------------------------------------------------------------------------------------------ retrieval benchmark
class MemorySemanticIndex:
    """The semantic index's passages and vectors held in memory (same passages as ``semantic.SemanticIndex``)."""

    def __init__(self, entries: list[dict[str, Any]], matrix: Any) -> None:
        self.entries, self.matrix = entries, matrix

    @property
    def ready(self) -> bool:
        return self.matrix is not None and len(self.entries) > 0

    def query(self, text: str, embedder: Any, limit: int = 50) -> list[tuple[dict[str, Any], float]]:
        import numpy as np
        vector = np.asarray(embedder.embed([text]), dtype="float32")[0]
        vector = vector / (float(np.linalg.norm(vector)) or 1.0)
        scores = self.matrix @ vector
        order = np.argsort(-scores)[:limit]
        return [(self.entries[i], float(scores[i])) for i in order.tolist()]


def memory_index(pages: dict[str, dict[str, Any]], embedder: Any, cache: Path | None = None) -> tuple[MemorySemanticIndex, float]:
    """Embed every page passage in memory (vectors cached in a local .npz file, never in the database)."""
    import numpy as np
    from src.retrieval.semantic import passages
    entries = [p for unit_id in sorted(pages) for p in passages(unit_id, pages[unit_id]["text"])]
    started = time.perf_counter()
    if cache is not None and cache.exists():
        saved = np.load(cache, allow_pickle=False)
        if int(saved["count"]) == len(entries):
            return MemorySemanticIndex(entries, saved["matrix"]), 0.0
    texts = [pages[e["unit_id"]]["text"][e["start"]:e["end"]] for e in entries]
    matrix = np.asarray(embedder.embed(texts), dtype="float32")
    seconds = time.perf_counter() - started
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, matrix=matrix, count=np.asarray(len(entries)))
    return MemorySemanticIndex(entries, matrix), seconds


def retrieval_benchmark(app: Any, project: str, dataset_path: Path, cache: Path) -> dict[str, Any]:
    """Evidence page recall and retrieval time per question, without and with semantic retrieval."""
    from src.retrieval.hybrid import HybridRetriever
    dataset = load(dataset_path)
    keys = _document_keys(app, project, dataset)
    lexical = app.retriever(project)
    graph = app.knowledge_graph(project)
    embedder = app.pipeline.router.embedder()
    index, embed_seconds = memory_index(lexical.pages, embedder, cache)
    topic = app.project(project).get("name")
    rows = []
    for item in dataset["questions"]:
        relevant = {tuple(p) for p in item["relevant"]}
        row = {"id": item["id"]}
        for name, semantic in (("lexical+graph", None), ("lexical+graph+semantic", index)):
            retriever = HybridRetriever(lexical, graph, semantic, embedder if semantic else None, topic=topic)
            started = time.perf_counter()
            evidence = retriever.evidence(item["question"])
            took = (time.perf_counter() - started) * 1000
            pages = {(keys.get(lexical.pages[p.unit_id]["document_id"]), lexical.pages[p.unit_id]["page_number"])
                     for p in evidence}
            row[name] = {"recall": len(relevant & pages) / len(relevant), "ms": round(took),
                         "missing": sorted(f"{d} p.{n}" for d, n in relevant - pages)}
        rows.append(row)
    summary = {name: {"recall": statistics.mean(r[name]["recall"] for r in rows),
                      "ms_median": statistics.median(r[name]["ms"] for r in rows)}
               for name in ("lexical+graph", "lexical+graph+semantic")}
    return {"passages_embedded": len(index.entries), "embed_seconds": round(embed_seconds, 1),
            "summary": summary, "questions": rows}
