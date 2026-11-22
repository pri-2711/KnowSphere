"""Fixes found by the first real qwen2.5:7b run on the ECLSS brief: quotes split by a second PDF column, the
abbreviation written into the name, "&" vs "and", re-validation of stored answers without a model call, and a
combined name never merged with one of its parts."""

from __future__ import annotations

import json

from conftest import FakeEmbedder
from kg_fakes import concept, insert_corpus

from src.config import ChunkingConfig, KGConfig
from src.evidence_quality.validation import VALIDATION_VERSION, locate, locate_interleaved, validate_local
from src.knowledge_extraction.enrichment import Group
from src.knowledge_extraction.resolution import part_of
from src.knowledge_repository.kg_store import CONCEPTS
from src.orchestration.kg_pipeline import KGPipeline

# The stored text of the ECLSS brief, page 1, as PyMuPDF wrote it (left column interleaved with a sidebar).
TWO_COLUMNS = ("t System (ECLSS). The         Treatment Capability\n   ECLSS provides clean air and water to crew in a"
               "       [V2 6011] Post Landing Relative Humidity\n   manned spacecraft through artificial means.     "
               "     (RH)\n")


def _chunk(text: str) -> dict:
    span = {"content_unit_id": "page-1", "page_number": 1, "start": 0, "end": len(text), "chunk_start": 0,
            "chunk_end": len(text)}
    return {"_id": "chunk-1", "document_id": "doc-1", "text": text, "spans": [span], "page_number": 1, "page_end": 1}


def test_a_quote_interrupted_by_another_column_is_found_as_an_exact_source_slice() -> None:
    quote = "ECLSS provides clean air and water to crew in a manned spacecraft through artificial means."
    assert locate(TWO_COLUMNS, quote) is None                                   # the exact match fails
    start, end = locate_interleaved(TWO_COLUMNS, quote)
    assert TWO_COLUMNS[start:end].startswith("ECLSS provides") and TWO_COLUMNS[start:end].endswith("artificial means")
    assert "[V2 6011]" in TWO_COLUMNS[start:end]                                 # the slice is the source, verbatim
    assert locate_interleaved(TWO_COLUMNS, "Treatment Capability") is None      # short quotes: exact only
    assert locate_interleaved(TWO_COLUMNS, "clean water provides crew air") is None   # order matters
    concepts, _ = validate_local({"concepts": [concept("Post Landing Relative Humidity (RH)", "concept",
                                                       "Humidity after landing.", "Post Landing Relative Humidity (RH)")],
                                  "relationships": []}, _chunk(TWO_COLUMNS))
    item = concepts[0]
    assert item["evidence"]["match"] == "interleaved"                            # found (was: no evidence quote)
    assert item["status"] == "needs_review"   # its name is split by the other column too: a person should look


def test_the_abbreviation_in_the_name_becomes_an_alias_and_ampersand_reads_as_and() -> None:
    text = "The Environmental Control & Life Support System (ECLSS) keeps the crew alive. ECLSS recycles water."
    concepts, _ = validate_local({"concepts": [
        concept("Environmental Control and Life Support System (ECLSS)", "artifact", "Life support.",
                "The Environmental Control & Life Support System (ECLSS) keeps the crew alive"),
        concept("Environmental Control & Life Support System", "artifact", "Same system.",
                "Environmental Control & Life Support System")], "relationships": []}, _chunk(text))
    assert len(concepts) == 1                                                   # one key for both spellings
    assert concepts[0]["name"] == "Environmental Control and Life Support System"
    assert concepts[0]["aliases"] == ["ECLSS"]
    kept, _ = validate_local({"concepts": [concept("Water (H2O)", "concept", "Water.", "recycles water")],
                              "relationships": []}, _chunk(text))
    assert kept[0]["name"] == "Water (H2O)"                                     # not an initialism: unchanged


def test_stored_answers_are_revalidated_without_calling_the_model(store) -> None:
    pages = {("doc-a", 1): TWO_COLUMNS + " The ECLSS keeps the crew alive on long missions in orbit."}
    insert_corpus(store, pages)
    config = KGConfig(chunking=ChunkingConfig(min_chars=40, target_chars=2000, max_chars=4000), max_retries=1)
    pipeline = KGPipeline(store, config, None, FakeEmbedder())
    pipeline.segment(["doc-a"])
    chunk = store.content_units.find_one({"unit_type": "chunk"})
    answer = {"concepts": [concept("ECLSS", "artifact", "Life support.",
                                   "ECLSS provides clean air and water to crew in a manned spacecraft through "
                                   "artificial means.")], "relationships": []}
    old = [{**concept("ECLSS", "artifact", "Life support.", ""), "key": "eclss", "aliases": [], "evidence": None,
            "status": "needs_review", "issues": ["old rules: quote not found"]}]      # as stored by validation 1
    store.content_units.update_one({"_id": chunk["_id"]}, {"$set": {"extraction": {
        "status": "extracted", "method": "llm", "model": "qwen2.5:7b", "prompt_version": "kg-extract-3",
        "text_sha256": chunk["text_sha256"], "concepts": old, "relationships": [],
        "attempts": [{"attempt": 1, "raw": json.dumps(answer)}]}}})           # stored before validation version 2
    summary = pipeline.build_graph("default")                                  # no text model at all
    record = store.content_units.find_one({"_id": chunk["_id"]})["extraction"]
    assert record["validation_version"] == VALIDATION_VERSION
    assert record["concepts"][0]["evidence"]["match"] == "interleaved"
    eclss = store.database[CONCEPTS].find_one({"canonical_name": "ECLSS"})
    assert eclss and eclss["mentions"][0]["evidence"]["quote"].startswith("ECLSS provides")
    assert summary["canonical_concepts"] == 1


def test_a_combined_name_is_never_merged_with_one_of_its_parts() -> None:
    def group(name):
        g = Group(name.lower())
        g.surfaces[name] += 1
        return g
    assert part_of([group("Fecal & Urine")], [group("Feces")])                 # 'fecal'/'feces' share 'fec' 
    assert part_of([group("Fecal & Urine")], [group("Urine")])
    assert part_of([group("Oxygen and Nitrogen")], [group("Oxygen")])
    assert not part_of([group("Potable Water Dispensing")], [group("Potable Water Quality")])
    assert not part_of([group("Carbon Dioxide (CO2)")], [group("Oxygen (O2)")])
