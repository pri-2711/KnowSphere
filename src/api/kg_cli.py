"""Command line interface of the concept-first pipeline (model-based candidate extraction).

    python -m src.api.kg_cli --document "ICES-2023-74.pdf"
    python -m src.api.kg_cli --all
    python -m src.api.kg_cli --rebuild-only        # Pass 2 + validation + governance, no model calls
    python -m src.api.kg_cli --all --claims        # also extract claim candidates
    python -m src.api.kg_cli --all --visual --no-concepts   # figures only (Qwen2.5-VL + OCR)
    python -m src.api.kg_cli --status                # per document: chunks extracted, failed, pending
    python -m src.api.kg_cli --all --graph-every 20  # also rebuild the governed graph every 20 chunks
    add --project PROJECT_ID to work on a project other than the default one (see --status for project IDs)

Every chunk is saved when it is done: Ctrl+C stops after the current chunk and still builds the governed graph
from what was extracted; running the same command again continues with the remaining and failed chunks.
Progress lines also go to output/logs/kg_extraction.log.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timedelta

from src.config import LOG_DIR, METADATA_FILE, PROJECT_ROOT, REPORT_DIR, KGConfig
from src.contracts.interfaces import Embedder, LLMFatalError
from src.knowledge_repository.metadata import MetadataStore
from src.knowledge_repository.mongodb_store import MongoKnowledgeStore, connect_from_environment
from src.knowledge_repository.locks import ProjectLocks
from src.knowledge_repository.projects import DEFAULT_PROJECT, ProjectStore, migrate, project_filter
from src.model_runtime.router import ModelRouter
from src.orchestration.kg_pipeline import KGPipeline, extraction_status, logger


def _embedder(config: KGConfig) -> Embedder | None:
    if not config.enrichment.use_embeddings:
        return None
    from src.config import EMBEDDING_MODEL
    from src.model_runtime.embeddings import FastEmbedder
    return FastEmbedder(EMBEDDING_MODEL)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Concept-first knowledge graph pipeline")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--document", action="append", help="Document filename, ID or ID prefix (repeatable)")
    target.add_argument("--all", action="store_true", help="Every stored document")
    target.add_argument("--status", action="store_true",
                        help="Show per document how many chunks are extracted, failed and pending (no model)")
    target.add_argument("--rebuild-only", action="store_true",
                        help="Pass 2 + validation + claims + governance only (no model calls)")
    parser.add_argument("--limit-chunks", type=int, help="Send at most N chunks (or images) to a model in this run")
    parser.add_argument("--project", default=DEFAULT_PROJECT, help="Project ID (default: default)")
    parser.add_argument("--claims", action="store_true", help="Also extract claim candidates (text model)")
    parser.add_argument("--visual", action="store_true",
                        help="Also extract concepts from figures (vision model, grounded on caption and OCR)")
    parser.add_argument("--no-concepts", action="store_true", help="Skip Pass 1 concept extraction in this run")
    parser.add_argument("--graph-every", type=int, default=0, metavar="N",
                        help="Rebuild the governed graph after every N extracted chunks (no model; default: at the end)")
    args = parser.parse_args(argv)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stderr),
                                  logging.FileHandler(LOG_DIR / "kg_extraction.log", encoding="utf-8")], force=True)
    config = KGConfig()
    client = None
    try:
        client, database = connect_from_environment()
        store = MongoKnowledgeStore(database, PROJECT_ROOT)
        migrate(database)
        project = ProjectStore(database).get(args.project)     # an unknown project stops here (no fallback)
        metadata = MetadataStore(METADATA_FILE)
        if args.status:
            print(json.dumps(extraction_status(store, args.project, project["name"]), indent=2, default=str))
            return 0
        if args.rebuild_only:
            pipeline = KGPipeline(store, config, embedder=_embedder(config), metadata=metadata, report_dir=REPORT_DIR)
            print(json.dumps(pipeline.build_graph(args.project), indent=2, default=str))
            return 0
        from src.document_intelligence.pdf_extraction import ocr_image_file
        router = ModelRouter(config.llm, config.runtime)
        needs_text = args.claims or not args.no_concepts
        pipeline = KGPipeline(store, config, router.text_model() if needs_text else None, _embedder(config),
                              metadata, REPORT_DIR, vision=router.vision_model() if args.visual else None,
                              ocr=ocr_image_file)
        documents = pipeline.kg.all_documents(args.project) if args.all else \
            pipeline.kg.resolve_documents(args.document, args.project)

        names = {document["_id"]: document["filename"] for document in documents}
        print(f"Project '{project['name']}' (ID {project['_id']}): {len(documents)} document(s): "
              + ", ".join(names.values()), file=sys.stderr, flush=True)

        def progress(stage: str, done: int, total: int) -> None:
            if stage != "extracting":                     # Pass 1 reports per chunk below
                print(f"{stage}: {done}/{total}", file=sys.stderr, flush=True)

        timings: list[float] = []
        failed = [0]
        locks = ProjectLocks(database)

        def on_chunk(event: dict) -> None:
            pages = event["pages"][0] if event["pages"][0] == event["pages"][1] else f"{event['pages'][0]}-{event['pages'][1]}"
            where = f"[{event['index']}/{event['total']}] {names.get(event['document_id'], event['document_id'])} p. {pages}"
            if event["event"] == "start":
                logger.info("%s: extracting (%d characters)", where, event["characters"])
                return
            locks.touch(args.project)
            timings.append(event["seconds"])
            failed[0] += event["status"] != "extracted"
            mean = sum(timings) / len(timings)
            eta = datetime.now() + timedelta(seconds=mean * (event["total"] - event["index"]))
            outcome = (f"{event['concepts']} concepts, {event['relationships']} relationships"
                       if event["status"] == "extracted" else f"FAILED: {event['error']}")
            logger.info("%s: %s in %.0f s%s | %d failed so far | about %.0f min left (done ~%s)", where, outcome,
                        event["seconds"], f", {event['retries']} repair(s)" if event["retries"] else "", failed[0],
                        mean * (event["total"] - event["index"]) / 60, eta.strftime("%H:%M"))

        started = time.perf_counter()
        with locks.hold(args.project, "concept-first extraction (kg_cli)"):
            summary = pipeline.run(list(names), args.limit_chunks, progress, concepts=not args.no_concepts,
                                   claims=args.claims, visual=args.visual, on_chunk=on_chunk,
                                   graph_every=args.graph_every)
        summary["documents"] = list(names.values())
        summary["status"] = extraction_status(store, args.project, project["name"])
        print(json.dumps(summary, indent=2, default=str))
        if summary.get("interrupted"):
            print(f"\nInterrupted after {time.perf_counter() - started:.0f} s. Finished chunks are saved and the "
                  "governed graph was built from them; run the same command again to continue.", file=sys.stderr)
            return 130
        return 0
    except LLMFatalError as exc:
        print(f"\nModel setup problem, run stopped: {exc}\n"
              "Local Qwen: install Ollama, run 'ollama pull <model>' and keep 'ollama serve' running. "
              "Claude: set KM_LLM_PROVIDER=anthropic and ANTHROPIC_API_KEY in .env.", file=sys.stderr)
        return 3
    except Exception as exc:
        logger.exception("kg pipeline failed")
        print(f"KG pipeline failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    finally:
        if client is not None:
            client.close()


if __name__ == "__main__":
    raise SystemExit(main())
