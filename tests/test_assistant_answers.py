"""The Assistant's written answers (src/retrieval/answering.py): question types, evidence selection, synthesis
with a fake text model, the citation check, failure handling, project isolation and the REST endpoint.

Regression for the original behaviour: "What is ECLSS?" returned raw excerpts (page running headers among
them), no answer, and "No claims about this yet." without saying that no claim had ever been extracted."""

from __future__ import annotations

import json
import types

import pytest
from fastapi.testclient import TestClient
from kg_fakes import page_id
from test_hybrid_retrieval import app  # noqa: F401  (fixture)

from src.api.app import create_app
from src.contracts.interfaces import LLMError, LLMResponse
from src.model_runtime.router import ModelRouter
from src.retrieval.answering import classify, low_value
from src.retrieval.lexical_index import build_index


class ScriptedModel:
    """Answers with a fixed JSON document, or raises; records the prompts it was given."""
    model = "fake-writer"

    def __init__(self, *answers) -> None:
        self.answers = list(answers)
        self.prompts: list[str] = []

    def complete(self, system, messages, schema):
        self.prompts.append(messages[-1]["content"])
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return LLMResponse(answer if isinstance(answer, str) else json.dumps(answer), "end_turn", self.model)


def _answer(status="answered", sections=None, conflicts=None, gaps=None):
    return {"status": status, "sections": sections or [], "conflicts": conflicts or [], "gaps": gaps or []}


def _with_model(app, model):
    app._pipeline = types.SimpleNamespace(router=ModelRouter(overrides={"text": model}))
    return app


QUESTION = "How does the Oxygen Generation System produce oxygen?"


# ------------------------------------------------------------------------------------------ question types
@pytest.mark.parametrize("question, kind", [
    ("What is ECLSS?", "definition"),
    ("What are the main ECLSS subsystems?", "components"),
    ("How does ECLSS support crew health?", "explanation"),
    ("What are the water management requirements?", "requirements"),
    ("How are atmospheric monitoring and crew safety related?", "relationship"),
    ("What are the major design challenges?", "design"),
    ("Which documents support the explanation of ECLSS?", "evidence"),
    ("How does the Sabatier reactor differ from the Bosch reactor?", "comparison"),
    ("How much oxygen does each crew member consume per day?", "numerical"),
    ("What do the documents collectively establish about water recovery?", "cross_document"),
])
def test_question_types(question, kind) -> None:
    assert classify(question) == kind


def test_indexes_reference_lists_and_acronym_glossaries_are_not_answer_passages() -> None:
    assert low_value("Atmospheric monitoring 5.1.2.3.3 5.1.3.2 5.1.3.4 Atmospheric control 5.1.3.1 6.2.1.1 water 7.2.2.3") == "index"
    assert low_value("Stambaugh et al. (2013). ECLSS Design for a MMSEV. 43rd International Conference on "
                     "Environmental Systems, AIAA 2013-3420. Retrieved from https://ntrs.nasa.gov") == "references"
    assert low_value("CQ Crew quarters CTMP crewtime-mass-penalty CTSD Crew and Thermal Systems Division DCS "
                     "decompression sickness ECLSS Environmental Control EVA extravehicular activity") == "glossary"
    assert low_value("The ECLSS manages air and water quality, waste, and atmospheric parameters. It keeps the "
                     "crew healthy during the mission.") is None


# ------------------------------------------------------------------------------------------ evidence
def test_running_headers_are_masked_but_every_quote_stays_an_exact_page_slice(app, store) -> None:
    header = "Technical Brief  Environmental Control & Life Support System (ECLSS)"
    pages = {("doc-h", n): f"{header}\n{body}" for n, body in enumerate([
        "The ECLSS manages air and water quality for the crew of a spacecraft.",
        "Water recovery returns most of the water to the potable bus.",
        "Fire detection uses smoke detectors in each module.",
        "Crew members exercise every day to protect bone mass."], start=1)}
    for (document_id, number), text in pages.items():
        store.content_units.insert_one({"_id": page_id(document_id, number), "document_id": document_id,
                                        "unit_type": "page", "unit_index": number, "page_number": number,
                                        "text": text, "project_id": "default", "quality_status": "usable"})
    build_index(store)
    app.reload("default")
    result = app.research("default", "What is ECLSS?")
    assert result["question_type"] == "definition"
    first = result["passages"][0]
    assert first["content_unit_id"] == page_id("doc-h", 1)
    assert first["text"].startswith("The ECLSS manages air") and "Technical Brief" not in first["text"]
    page = store.content_units.find_one({"_id": first["content_unit_id"]})["text"]
    assert page[first["start"]:first["end"]] == first["quote"]
    assert len({p["content_unit_id"] for p in result["passages"]}) == len(result["passages"])   # no duplicates


def test_the_claims_section_says_when_no_claim_was_ever_extracted(app, store) -> None:
    assert app.research("default", QUESTION)["knowledge_base"]["claims"] == 3     # this corpus has claims
    store.database["kg_claims"].delete_many({})
    app.reload("default")
    result = app.research("default", QUESTION)
    assert result["knowledge_base"]["claims"] == 0 and not any(result["claims"].values())
    assert result["relationships"] and result["relationships"][0]["evidence"][0]["citation"]


# ------------------------------------------------------------------------------------------ synthesis
def test_answer_cites_real_pages_and_the_citation_check_removes_or_downgrades_statements(app, store) -> None:
    model = ScriptedModel(_answer(sections=[
        {"heading": "", "format": "paragraph", "points": [
            {"text": "The Oxygen Generation System produces oxygen by electrolysis of water.", "sources": ["P1"],
             "basis": "source"},
            {"text": "Electrolysis splits water into oxygen and hydrogen.", "sources": ["P1", "P99"], "basis": "source"},
            {"text": "Oxygen generation therefore depends on a steady water supply for the crew.",
             "sources": ["P1"], "basis": "source"},
            {"text": "Each crew member consumes 0.95 kg/day of oxygen.", "sources": ["P1"], "basis": "source"},
            {"text": "The system was flown on Skylab in 1973.", "sources": ["P42"], "basis": "source"}]}],
        gaps=["The passages do not give the power the electrolysis needs."]))
    result = _with_model(app, model).research_answer("default", QUESTION)
    answer = result["answer"]
    assert answer["status"] == "answered" and answer["model"] == "fake-writer"
    assert "[P1] D1 p. 1: " in model.prompts[0] and "Question type: explanation" in model.prompts[0]
    points = answer["sections"][0]["points"]
    assert [p["basis"] for p in points] == ["source", "source", "interpretation"]   # partly supported: interpretation
    assert points[1]["sources"] == ["P1"]                                            # an unknown id is dropped
    reasons = {r["text"]: r["reason"] for r in answer["removed"]}
    assert "0.95" in reasons["Each crew member consumes 0.95 kg/day of oxygen."]     # a number not in the source
    assert "cites no passage" in reasons["The system was flown on Skylab in 1973."]
    assert answer["gaps"] == ["The passages do not give the power the electrolysis needs."]
    citation = answer["citations"][0]
    page = store.content_units.find_one({"_id": citation["content_unit_id"]})["text"]
    assert citation["n"] == 1 and citation["quote"] in page and citation["page_number"] == 1
    assert citation["content_unit_id"] == page_id("doc-a", 1)


def test_conflicting_sources_are_kept_with_both_citations(app) -> None:
    question = "How much oxygen does each crew member consume per day?"
    evidence = app.research("default", question)["passages"]
    ids = {p["content_unit_id"]: p["id"] for p in evidence}
    a, b = ids[page_id("doc-a", 1)], ids[page_id("doc-b", 1)]
    model = ScriptedModel(_answer(sections=[{"heading": "Oxygen use", "format": "table", "points": [],
                                             "columns": ["Condition", "Oxygen"],
                                             "rows": [{"cells": ["Nominal", "0.84 kg/day of oxygen"], "sources": [a]},
                                                      {"cells": ["Heavy exercise", "1.2 kg/day of oxygen"], "sources": [b]}]}],
                                  conflicts=[{"text": "One source gives 0.84 kg/day, another 1.2 kg/day.",
                                              "sources": [a, b]}]))
    answer = _with_model(app, model).research_answer("default", question)["answer"]
    assert answer["question_type"] == "numerical" and len(answer["sections"][0]["rows"]) == 2
    assert answer["conflicts"][0]["sources"] == [a, b]


@pytest.mark.parametrize("model, message", [
    (None, "No text model is configured"),
    (ScriptedModel(LLMError("Ollama timed out")), "Ollama timed out"),
    (ScriptedModel("this is not JSON", '{"status": "answered"}'), "did not return a valid answer"),
    (ScriptedModel(_answer(sections=[{"heading": "", "format": "paragraph", "points": [
        {"text": "Mars has two moons.", "sources": ["P77"], "basis": "source"}]}])), "could be verified"),
])
def test_a_failed_synthesis_is_reported_never_shown_as_an_answer(app, model, message) -> None:
    if model is not None:
        _with_model(app, model)
    result = app.research_answer("default", QUESTION)
    assert result["answer"]["status"] == "failed" and message in result["answer"]["error"]
    assert result["answer"]["sections"] == [] and result["passages"]           # the evidence is still returned


def test_insufficient_and_ambiguous_answers_keep_their_status(app) -> None:
    model = ScriptedModel(_answer("ambiguous") | {"clarification": "Which system do you mean?"})
    answer = _with_model(app, model).research_answer("default", QUESTION)["answer"]
    assert answer["status"] == "ambiguous" and answer["clarification"] == "Which system do you mean?"
    off_topic = _with_model(app, ScriptedModel(_answer("insufficient", gaps=["Nothing about cost."])))
    assert off_topic.research_answer("default", "Who won the football world cup in 1998?")["answer"] is None  # abstained


def test_answers_read_only_the_selected_project(app, store) -> None:
    other = app.create_project("Other")["id"]
    store.content_units.insert_one({"_id": page_id("doc-x", 1), "document_id": "doc-x", "unit_type": "page",
                                    "unit_index": 1, "page_number": 1, "project_id": other, "quality_status": "usable",
                                    "text": "The Oxygen Generation System of the other project uses a solid oxide cell."})
    build_index(store, other)
    model = ScriptedModel(_answer(sections=[{"heading": "", "format": "paragraph", "points": [
        {"text": "The Oxygen Generation System uses a solid oxide cell.", "sources": ["P1"], "basis": "source"}]}]))
    _with_model(app, model)
    mine = app.research_answer(other, QUESTION)
    assert {p["content_unit_id"] for p in mine["passages"]} == {page_id("doc-x", 1)}
    assert [c["document_id"] for c in mine["answer"]["citations"]] == ["doc-x"]
    default = app.research_answer("default", QUESTION)
    assert all(p["document_id"] != "doc-x" for p in default["passages"])
    assert "solid oxide" not in " ".join(model.prompts[-1:])


def test_rest_endpoint_writes_the_answer(app, store, metadata) -> None:
    model = ScriptedModel(_answer(sections=[{"heading": "", "format": "paragraph", "points": [
        {"text": "The Oxygen Generation System produces oxygen by electrolysis of water.", "sources": ["P1"],
         "basis": "source"}]}]))
    router = ModelRouter(overrides={"text": model})
    client_app = create_app(store=store, metadata=metadata, watch_folder=None,
                            pipeline_factory=lambda: types.SimpleNamespace(router=router))
    with TestClient(client_app) as client:
        assert client.post("/api/research/answer", json={"question": " "}).status_code == 400
        body = client.post("/api/research/answer", json={"question": QUESTION}).json()
        assert body["answer"]["status"] == "answered" and body["answer"]["citations"][0]["n"] == 1
        quick = client.post("/api/research", json={"question": QUESTION}).json()
        assert "answer" not in quick and quick["question_type"] == "explanation"        # no model call
    assert len(model.prompts) == 1


def test_an_answer_cut_off_at_the_output_limit_is_not_asked_again(app) -> None:
    class CutOff(ScriptedModel):
        def complete(self, system, messages, schema):
            self.prompts.append(messages[-1]["content"])
            return LLMResponse('{"status": "answered", "sections": [{"heading": "Over and over', "max_tokens", self.model)

    model = CutOff("unused")
    answer = _with_model(app, model).research_answer("default", QUESTION)["answer"]
    assert answer["status"] == "failed" and "cut off at the output limit" in answer["error"]
    assert len(model.prompts) == 1
