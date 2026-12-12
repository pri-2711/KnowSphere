"""The Assistant page: its name, and the answer card (src/web/sphere.js) rendered from real API responses with a
scripted text model. Executed with Node.js and the same stand-ins for app.js helpers as test_web_sphere."""

from __future__ import annotations

import json
import shutil
import subprocess
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_assistant_answers import QUESTION, ScriptedModel, _answer
from test_hybrid_retrieval import app  # noqa: F401  (fixture)
from test_web_sphere import HELPERS

from src.api.app import create_app
from src.model_runtime.router import ModelRouter

WEB = Path(__file__).resolve().parent.parent / "src" / "web"


def test_the_section_is_called_assistant() -> None:
    page = (WEB / "index.html").read_text(encoding="utf-8")
    assert 'data-screen="ask" class="nav-link">Assistant</a>' in page and "<h1>Assistant</h1>" in page
    assert "Research" not in page                                     # no other visible use of the old name
    assert 'href="#ask"' in page and 'id="screen-ask"' in page        # the route is unchanged


def _render(research: dict, answer: dict) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    script = (WEB / "types.js").read_text(encoding="utf-8") + "\nconst Types = globalThis.KnowledgeTypes;\n" + HELPERS \
        + (WEB / "sphere.js").read_text(encoding="utf-8") + f"""
const r = {json.dumps(research)}, a = {json.dumps(answer)};
console.log(JSON.stringify({{pending: Sphere.renderResearch({{...r, answer_pending: true}}),
  answered: Sphere.renderAnswer(a.answered, r), failed: Sphere.renderAnswer(a.failed, r),
  insufficient: Sphere.renderAnswer(a.insufficient, r)}}));"""
    result = subprocess.run([node, "-"], input=script, capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(result.stdout)


def test_answer_card_cites_sources_marks_interpretations_and_reports_failures(app, store, metadata) -> None:
    def ask(model):
        router = ModelRouter(overrides={"text": model})
        with TestClient(create_app(store=store, metadata=metadata, watch_folder=None,
                                   pipeline_factory=lambda: types.SimpleNamespace(router=router))) as client:
            return client.post("/api/research/answer", json={"question": QUESTION}).json()

    store.database["kg_claims"].delete_many({})                      # as in the ECLSS project: no claim extracted
    answered = ask(ScriptedModel(_answer(sections=[{"heading": "How it works", "format": "bullets", "points": [
        {"text": "The Oxygen Generation System produces oxygen by electrolysis of water.", "sources": ["P1"],
         "basis": "source"},
        {"text": "Oxygen generation therefore depends on a steady water supply for the crew.", "sources": ["P1"],
         "basis": "source"},
        {"text": "<b>Electrolysis</b> splits water into oxygen and hydrogen.", "sources": ["P1"], "basis": "source"}]}],
        gaps=["The power needed is not given."])))
    failed = ask(ScriptedModel("not JSON"))
    insufficient = ask(ScriptedModel(_answer("insufficient", gaps=["Nothing about cost."])))
    research = {key: value for key, value in answered.items() if key != "answer"}
    html = _render(research, {"answered": answered["answer"], "failed": failed["answer"],
                              "insufficient": insufficient["answer"]})

    assert 'id="written-answer"' in html["pending"] and "Writing an answer from" in html["pending"]
    assert "No claims have been extracted for this project yet" in html["pending"]
    assert "No claims about this yet." not in html["pending"]
    assert "Relationships in the knowledge graph" in html["pending"]
    out = html["answered"]
    assert "<h3>How it works</h3>" in out and "<li>The Oxygen Generation System produces oxygen" in out
    assert out.count("(interpretation)") == 1 and "Not covered by the documents" in out
    assert 'class="citation"' in out and ">[1]</button>" in out and 'data-label="[' in out
    assert "&lt;b&gt;Electrolysis" in out and "<b>Electrolysis" not in out       # model text is never markup
    assert "not a verified knowledge-base claim" in out and "fake-writer" in out
    assert "No answer was written." in html["failed"] and "did not return a valid answer" in html["failed"]
    assert "do not contain enough to answer" in html["insufficient"] and "Nothing about cost." in html["insufficient"]
