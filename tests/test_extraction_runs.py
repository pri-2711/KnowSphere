"""Long extraction runs: per-chunk progress, a governed graph that grows during the run, Ctrl+C that keeps the
work and still builds the graph, resume without duplicates, retry of failed chunks, the status report, project
selection without fallback, the project lock, and the Ollama output cap. The text model is scripted."""

from __future__ import annotations

import json

import mongomock
import pytest
from conftest import FakeEmbedder
from governed_fixture import ANSWERS, CONFIG, PAGES
from kg_fakes import insert_corpus

from src.api import kg_cli
from src.config import RuntimeConfig
from src.contracts.interfaces import LLMResponse
from src.knowledge_repository.kg_store import CONCEPTS, RELATIONSHIPS
from src.knowledge_repository.mongodb_store import MongoKnowledgeStore
from src.model_runtime.ollama import OllamaModel
from src.orchestration.kg_pipeline import KGPipeline, extraction_status


class Model:
    """Pass 1 answers by passage marker; can fail a chunk or raise Ctrl+C at a given call."""
    model = "scripted-run"

    def __init__(self, interrupt_at: int | None = None, fail_marker: str | None = None) -> None:
        self.calls = 0
        self.interrupt_at = interrupt_at
        self.fail_marker = fail_marker

    def complete(self, system, messages, schema):
        self.calls += 1
        if self.interrupt_at and self.calls == self.interrupt_at:
            raise KeyboardInterrupt
        text = messages[0]["content"]
        if self.fail_marker and self.fail_marker in text:
            return LLMResponse("not json", "end_turn", self.model)
        answer = next((a for marker, a in ANSWERS.items() if marker in text), {"concepts": [], "relationships": []})
        return LLMResponse(json.dumps(answer), "end_turn", self.model)


def _chunks(store):
    return list(store.content_units.find({"unit_type": "chunk"}))


def test_each_chunk_reports_start_and_end_and_the_graph_grows_during_the_run(store) -> None:
    insert_corpus(store, PAGES)
    events, checkpoints = [], []
    pipeline = KGPipeline(store, CONFIG, Model(), FakeEmbedder())
    original = pipeline.build_graph
    pipeline.build_graph = lambda project_id, ask_model=True: (checkpoints.append(ask_model),
                                                               original(project_id, ask_model))[1]
    summary = pipeline.run(["doc-m", "doc-n"], on_chunk=events.append, graph_every=1)
    assert [e["event"] for e in events] == ["start", "done", "start", "done"]
    done = [e for e in events if e["event"] == "done"]
    assert all(e["status"] == "extracted" and e["seconds"] >= 0 and e["concepts"] for e in done)
    assert checkpoints == [False, True] and summary["interrupted"] is False          # mid-run: no model questions
    assert all(c["extraction"]["seconds"] >= 0 for c in _chunks(store))              # time kept per chunk


def test_ctrl_c_keeps_finished_chunks_builds_the_graph_and_a_rerun_continues_without_duplicates(store) -> None:
    insert_corpus(store, PAGES)
    first = KGPipeline(store, CONFIG, Model(interrupt_at=2), FakeEmbedder()).run(["doc-m", "doc-n"])
    assert first["interrupted"] is True and first["pass2"]["canonical_concepts"] >= 1   # graph from chunk 1
    extracted = [c for c in _chunks(store) if (c.get("extraction") or {}).get("status") == "extracted"]
    assert len(extracted) == 1
    model = Model()
    KGPipeline(store, CONFIG, model, FakeEmbedder()).run(["doc-m", "doc-n"])
    assert model.calls == 1                                                            # only the missing chunk
    concepts = list(store.database[CONCEPTS].find())
    assert len({c["_id"] for c in concepts}) == len(concepts) == 3                     # NASA, oxygen, life support
    again = Model()
    KGPipeline(store, CONFIG, again, FakeEmbedder()).run(["doc-m", "doc-n"])
    assert again.calls == 0 and store.database[CONCEPTS].count_documents({}) == 3      # idempotent rerun
    assert store.database[RELATIONSHIPS].count_documents({}) == 2


def test_failed_chunks_are_recorded_and_retried_on_the_next_run(store) -> None:
    insert_corpus(store, PAGES)
    KGPipeline(store, CONFIG, Model(fail_marker="two independent"), FakeEmbedder()).run(["doc-m", "doc-n"])
    failed = [c for c in _chunks(store) if c["extraction"]["status"] == "failed"]
    assert len(failed) == 1 and "did not contain a JSON object" in failed[0]["extraction"]["error"]   # reason kept
    status = extraction_status(store, "default", "Default project")
    assert sum(d["failed"] for d in status["documents"]) == 1 and status["chunks_to_extract"] == 1
    retry = Model()
    KGPipeline(store, CONFIG, retry, FakeEmbedder()).run(["doc-m", "doc-n"])
    assert retry.calls == 1 and extraction_status(store, "default", "x")["chunks_to_extract"] == 0


def test_cli_status_project_selection_and_lock(monkeypatch, capsys, tmp_path) -> None:
    client = mongomock.MongoClient()
    database = client["cli"]
    store = MongoKnowledgeStore(database, tmp_path)
    insert_corpus(store, PAGES)
    monkeypatch.setattr(kg_cli, "connect_from_environment", lambda: (client, database))
    monkeypatch.setattr(kg_cli, "METADATA_FILE", tmp_path / "metadata.json")
    monkeypatch.setattr(kg_cli, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(kg_cli, "REPORT_DIR", tmp_path / "reports")
    monkeypatch.setattr(kg_cli, "_embedder", lambda config: None)
    seen_lock = []

    class Router:
        def __init__(self, *args):
            pass

        def text_model(self):
            model = Model()
            original = model.complete

            def complete(system, messages, schema):
                seen_lock.append(database["project_locks"].find_one({"_id": "default"}))
                return original(system, messages, schema)
            model.complete = complete
            return model

        def vision_model(self):
            return None
    monkeypatch.setattr(kg_cli, "ModelRouter", Router)
    monkeypatch.setattr(kg_cli, "client", None, raising=False)

    assert kg_cli.main(["--status"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["project"]["id"] == "default" and status["chunks_to_extract"] == 0     # not segmented yet
    assert kg_cli.main(["--all", "--project", "no-such-project"]) == 2                  # no silent fallback
    assert "no-such-project" in capsys.readouterr().err
    assert kg_cli.main(["--all", "--limit-chunks", "1"]) == 0
    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert summary["pass1"]["processed"] == 1 and summary["status"]["chunks_to_extract"] == 1
    assert "[1/1]" in captured.err and "about 0 min left" in captured.err               # per-chunk progress
    assert seen_lock and seen_lock[0]["operation"].startswith("concept-first extraction")  # held while extracting
    assert database["project_locks"].count_documents({}) == 0                            # released afterwards
    assert (tmp_path / "logs" / "kg_extraction.log").read_text(encoding="utf-8").count("extracting (") == 1


def test_ollama_requests_cap_the_answer_length() -> None:
    bodies = []

    def transport(url, body, timeout):
        bodies.append(body)
        return 200, {"message": {"content": "{}"}, "done_reason": "stop", "model": "m"}, "{}"
    OllamaModel("qwen2.5:7b", RuntimeConfig(), transport).complete("system", [{"role": "user", "content": "x"}], {})
    assert bodies[0]["options"]["num_predict"] == RuntimeConfig().ollama_num_predict == 2048
