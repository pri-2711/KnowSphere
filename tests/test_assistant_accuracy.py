"""Scientific accuracy and reliability of the Assistant's answers (src/retrieval/answering.py): the line format
and cut-off answers, the deterministic value-condition-unit-qualifier check on sentences from the real ECLSS
documents, the Ollama options per call, and the evaluation scoring (src/orchestration/assistant_eval.py).

Regression for real-model findings: "101 kPa (14.7 psia) for high frequency EVA operations" was shown although
BVAD p. 75 gives 57 kPa for high frequency EVA (both numbers were in the passage, so the old check passed it);
the crew-health answer was cut off in the middle of a JSON string and failed twice (1,058 s)."""

from __future__ import annotations

import json
from collections import Counter

import pytest
from test_assistant_answers import QUESTION, ScriptedModel, _with_model
from test_hybrid_retrieval import app  # noqa: F401  (fixture)

from src.contracts.interfaces import LLMResponse
from src.model_runtime.ollama import OllamaModel
from src.model_runtime.router import GatedText, ResourceGate
from src.orchestration.assistant_eval import score, value_relations
from src.retrieval.answering import BUDGET, Passage, check_quantities, parse_lines
from src.textutil import tokenize


def _p(pid: str, text: str) -> Passage:
    return Passage(pid, "unit", 0, len(text), text, Counter(tokenize(text)))


BVAD_75 = _p("P1", "The most recent recommendation for atmospheres that will enable high frequency EVA phases of a mission "
                   "is 57 kPa (8.2 psia) total pressure and 34% oxygen content (Norcross, 2013). Vehicles without expected "
                   "EVA (such as launch and transport vehicles) are still expected to operate with Earthlike atmospheres as "
                   "the ISS does and be pressurized at 101 kPa (14.7 psia) with 21% oxygen. A habitat that operates at 57 kPa "
                   "(8.2 psia) during high frequency EVA operations would also be required to operate at 101 kPa during other "
                   "phases because the majority of flight data experience is at these higher pressures. Landers and other "
                   "vehicles with intermediate requirements and any vehicle that supports a contingency EVA capability would "
                   "operate at 70.3 kPa (10.2 psia) and 26.5% oxygen (Norcross, 2013).")
OCHMO_11 = _p("P2", "To meet this challenge, in addition to transporting water from ground, the ISS utilizes a system that can "
                    "recycle up to 90% of the fluid captured from hygiene and other activities on the ISS from the atmosphere "
                    "into potable water.")
OCHMO_6 = _p("P3", "Total pressure is maintained between 26.2 kPa < pressure ≤ 103 kPa (3.8 psia < pressure ≤ 14.9 psia). "
                   "Nominally, the cabin atmosphere must contain at least 30% diluent gas. Normoxia target range is 145-155 mmHg.")
OCHMO_10 = _p("P4", "For example crew of 7 astronauts: a. Resting oxygen consumption - 0.771 kg/person/day b. Oxygen consumption "
                    "during exercise - additional 0.376 kg/person/exercise session c. Daily oxygen consumption (with exercise) - "
                    "1.083 kg/person/day")
OCHMO_4 = _p("P5", "Operating Limit: 18°C/75% humidity to 27°C/25% humidity [V2 6013] Crew Performance Environmental Zone "
                   "Operating Limit: 20°C - 25°C and 30-60% humidity")
ALL = [BVAD_75, OCHMO_11, OCHMO_6, OCHMO_10, OCHMO_4]


@pytest.mark.parametrize("statement, passage, problem", [
    # the statement the real model wrote: values moved to other conditions
    ("Different pressure set points are required: 101 kPa (14.7 psia) for high frequency EVA operations and 70.3 kPa "
     "(10.2 psia) for other phases.", BVAD_75, "goes with 57"),
    ("High frequency EVA phases call for 101 kPa total pressure.", BVAD_75, "goes with 57"),
    ("Resting oxygen consumption is 1.083 kg/person/day.", OCHMO_10, "goes with 0.771"),
    # qualifiers and units
    ("The ISS recycles more than 90% of the fluid captured into potable water.", OCHMO_11, "lower bound"),
    ("The ISS recycles 90% of the captured fluid.", OCHMO_11, "no bound"),
    ("The cabin atmosphere must contain at least 30 kPa diluent gas.", OCHMO_6, "different unit"),
    # correct statements pass
    ("High frequency EVA phases call for 57 kPa (8.2 psia) total pressure and 34% oxygen.", BVAD_75, None),
    ("A habitat at 57 kPa during high frequency EVA must operate at 101 kPa during other phases.", BVAD_75, None),
    ("A vehicle that supports a contingency EVA capability operates at 70.3 kPa (10.2 psia) and 26.5% oxygen.", BVAD_75, None),
    ("The ISS can recycle up to 90% of the captured fluid.", OCHMO_11, None),
    ("Total pressure is kept between 26.2 kPa and 103 kPa.", OCHMO_6, None),
    ("The cabin atmosphere must contain at least 30% diluent gas, and the normoxia target range is 145-155 mmHg.", OCHMO_6, None),
    ("Resting oxygen consumption is 0.771 kg per person per day.", OCHMO_10, None),
    ("Exercise adds 0.376 kg of oxygen per person per exercise session.", OCHMO_10, None),
    ("The crew performance zone is 20°C - 25°C with 30-60% humidity.", OCHMO_4, None),
])
def test_values_keep_the_condition_unit_and_qualifier_the_source_gives_them(statement, passage, problem) -> None:
    result = check_quantities(statement, [passage], ALL)
    if problem is None:
        assert result["problems"] == [], result
        assert result["values_checked"] >= 1
    else:
        assert result["problems"] and problem in result["problems"][0], result


def test_other_values_in_the_same_terms_are_reported_not_hidden() -> None:
    result = check_quantities("Daily oxygen consumption with exercise is 1.083 kg/person/day.", [OCHMO_10], ALL)
    assert not result["problems"] and {"value": "0.376", "unit": "kg/person/exercise", "passage": "P4"} in result["other_values"]


# ------------------------------------------------------------------------------------------ line format
def test_the_line_format_is_parsed_into_sections_tables_conflicts_and_gaps() -> None:
    data, error = parse_lines("STATUS: partial\n## Pressures\n- 57 kPa for high frequency EVA. [P1]\n"
                              "~ Habitats change set points between phases. [P1, P2]\n- 57 kPa for high frequency EVA. [P1]\n"
                              "| Phase | Pressure |\n|---|---|\n| High frequency EVA | 57 kPa | [P1]\n"
                              "CONFLICT: One page says up to 90%, another >90%. [P2] [P3]\nGAP: No cost data.\n")
    assert error is None and data["status"] == "partial" and data["repeated_lines"] == 1
    bullets, table = data["sections"]
    assert bullets["heading"] == "Pressures" and [p["basis"] for p in bullets["points"]] == ["source", "interpretation"]
    assert bullets["points"][1]["sources"] == ["P1", "P2"]
    assert table["columns"] == ["Phase", "Pressure"] and table["rows"][0] == {"cells": ["High frequency EVA", "57 kPa"],
                                                                             "sources": ["P1"]}
    assert data["conflicts"][0]["sources"] == ["P2", "P3"] and data["gaps"] == ["No cost data."]


def test_a_cut_off_answer_keeps_its_complete_lines_and_says_so() -> None:
    data, error = parse_lines("STATUS: answered\n- The ECLSS manages air and water quality. [P1]\n- It also mana", cut_off=True)
    assert error is None and data["status"] == "partial" and data["truncated"]
    assert [p["text"] for p in data["sections"][0]["points"]] == ["The ECLSS manages air and water quality. [P1]"]
    assert parse_lines("this is not the format")[1].startswith("the answer is not in the line format")


def test_cut_off_answer_reaches_the_page_as_partial_with_its_checked_statements(app) -> None:
    class CutOff(ScriptedModel):
        def complete(self, system, messages, schema, **options):
            self.prompts.append(messages[-1]["content"])
            self.options = options
            return LLMResponse("STATUS: answered\n- The Oxygen Generation System produces oxygen by electrolysis of "
                               "water. [P1]\n- Electrolysis splits wa", "max_tokens", self.model)
        supports_options = True

    model = CutOff("unused")
    answer = _with_model(app, model).research_answer("default", QUESTION)["answer"]
    assert answer["status"] == "partial" and answer["truncated"] and len(model.prompts) == 1
    assert len(answer["sections"][0]["points"]) == 1 and "output limit" in answer["gaps"][-1]
    assert model.options == {"options": {"num_predict": BUDGET["explanation"][1]}}


# ------------------------------------------------------------------------------------------ model runtime
def test_ollama_takes_per_call_options_plain_text_and_reports_its_timings() -> None:
    sent = {}

    def transport(url, body, timeout):
        sent.update(body)
        return 200, {"message": {"content": "STATUS: answered"}, "done_reason": "length", "prompt_eval_count": 1800,
                     "eval_count": 520, "load_duration": 59_000_000, "prompt_eval_duration": 64_000_000_000,
                     "eval_duration": 95_000_000_000}, ""

    model = GatedText(OllamaModel("qwen2.5:7b", transport=transport), ResourceGate())
    response = model.complete("system", [{"role": "user", "content": "q"}], None, options={"num_predict": 460})
    assert sent["format"] is None and sent["options"]["num_predict"] == 460 and sent["options"]["temperature"] == 0
    assert response.stop_reason == "max_tokens"
    assert response.usage == {"input_tokens": 1800, "output_tokens": 520, "load_ms": 59, "prompt_ms": 64000,
                              "generate_ms": 95000}
    model.complete("system", [{"role": "user", "content": "q"}], {"type": "object"})        # extraction calls: unchanged
    assert sent["format"] == {"type": "object"} and sent["options"]["num_predict"] == 2048


# ------------------------------------------------------------------------------------------ evaluation scoring
def test_value_relations_judge_the_clause_that_states_the_value() -> None:
    gold = {"value": "101", "with": ["without", "other phases"], "never_with": ["high frequency"]}
    assert value_relations("101 kPa (14.7 psia) for high frequency EVA operations and 70.3 kPa for other phases", gold) == ["wrong"]
    assert value_relations("57 kPa for high frequency EVA, and 101 kPa during other phases", gold) == ["correct"]
    upper = {"value": "3", "with": ["average"], "never_with": [], "qualifier": "upper"}
    assert value_relations("The average one-hour ppCO2 must be no more than 3 mmHg", upper) == ["correct"]
    assert value_relations("The average one-hour ppCO2 is 3 mmHg", upper) == ["wrong"]


def test_scoring_counts_facts_precision_citations_and_documents() -> None:
    item = {"id": "q", "category": "numerical", "question": "?", "relevant": [["bvad", 75]],
            "documents_required": ["bvad"], "documents_acceptable": [],
            "facts": [{"id": "57", "text": "", "pages": [["bvad", 75]], "match": [["57", "eva"]]},
                      {"id": "70", "text": "", "pages": [["bvad", 75]], "match": [["70.3", "lander"]]}],
            "values": [{"value": "101", "with": ["other phases"], "never_with": ["high frequency"]}]}
    answer = {"status": "answered", "removed": [], "timing": {},
              "sections": [{"columns": [], "rows": [], "points": [
                  {"text": "57 kPa for high frequency EVA (Life Support Baseline Values document).", "sources": ["P1"]},
                  {"text": "101 kPa for high frequency EVA.", "sources": ["P1"]},
                  {"text": "The habitat changes set points.", "sources": ["P2"]}]}],
              "conflicts": [], "citations": [{"passage": "P1", "document_id": "d-bvad", "page_number": 75},
                                             {"passage": "P2", "document_id": "d-bvad", "page_number": 3}]}
    scored = score(item, {"answer": answer, "passages": [{"document_id": "d-bvad", "page_number": 75}],
                          "documents": [{"document_id": "d-bvad"}], "took_ms": 1000}, {"d-bvad": "bvad"})
    assert (scored["facts_stated"], scored["correct"], scored["incorrect"], scored["unjudged"]) == (1, 1, 1, 1)
    assert scored["value_relations"] == {"correct": 0, "wrong": 1, "unpaired": 0}
    assert scored["fact_citations_correct"] == 1 and scored["citations_on_relevant_pages"] == 2
    assert scored["documents"]["recall"] == 1.0 and scored["documents"]["overview_recall"] == 1.0
    assert scored["evidence_page_recall"] == 1.0


def test_the_dataset_is_well_formed() -> None:
    from pathlib import Path
    data = json.loads((Path(__file__).resolve().parent.parent / "evaluation" / "datasets" / "eclss_assistant.json")
                      .read_text(encoding="utf-8"))
    categories = {q["category"] for q in data["questions"]}
    assert {"definition", "subsystems", "requirements", "numerical", "crew health", "cross-document",
            "source identification"} <= categories
    for q in data["questions"]:
        assert q["facts"] and all(f["match"] and f["pages"] for f in q["facts"]), q["id"]
        assert all(page[0] in data["documents"] for f in q["facts"] for page in f["pages"]), q["id"]


def test_the_page_shows_other_values_stated_values_and_documents() -> None:
    import shutil
    import subprocess
    from pathlib import Path

    from test_web_sphere import HELPERS
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    web = Path(__file__).resolve().parent.parent / "src" / "web"
    cite = {"n": 1, "passage": "P1", "content_unit_id": "u1", "quote": "q", "citation": "[BVAD, p. 75]",
            "document_title": "BVAD", "page_number": 75}
    answer = {"status": "answered", "model": "m", "passages_used": 2, "took_ms": 1000, "removed": [], "gaps": [],
              "conflicts": [], "citations": [cite, {**cite, "n": 2, "passage": "P2"}],
              "sections": [{"heading": "", "format": "bullets", "columns": [], "rows": [], "points": [
                  {"text": "Resting oxygen use is 0.771 kg/person/day.", "sources": ["P1"], "basis": "source",
                   "other_values": [{"value": "1.083", "unit": "kg/person/day", "passage": "P2"}]}]}]}
    research = {"abstained": False, "passages": [], "sentences": [], "conflicts": [], "calculations": [], "methods": [],
                "took_ms": 1, "claims": {}, "knowledge_base": {"claims": 0}, "relationships": [],
                "stated_values": [{"quote": "Resting oxygen consumption - 0.771 kg/person/day", "content_unit_id": "u1",
                                   "citation": "[OCHMO, p. 10]"}],
                "documents": [{"title": "OCHMO brief", "pages": [1, 4, 6], "more_pages": 2, "mentions": 40}]}
    script = (web / "types.js").read_text(encoding="utf-8") + "\nconst Types = globalThis.KnowledgeTypes;\n" + HELPERS \
        + (web / "sphere.js").read_text(encoding="utf-8") + f"""
const a = {json.dumps(answer)}, r = {json.dumps(research)};
console.log(JSON.stringify({{answer: Sphere.renderAnswer(a, r), page: Sphere.renderResearch({{...r, answer_pending: true}})}}));"""
    html = json.loads(subprocess.run([node, "-"], input=script, capture_output=True, text=True, encoding="utf-8",
                                     check=True).stdout)
    assert "other passages give 1.083 kg/person/day" in html["answer"] and ">[2]</button>" in html["answer"]
    assert "Values stated in the passages" in html["page"] and "0.771 kg/person/day" in html["page"]
    assert "Documents that discuss it" in html["page"] and "1, 4, 6 and 2 more" in html["page"]


def test_words_of_another_column_do_not_become_the_condition_of_a_value() -> None:
    """OCHMO p. 6 has three columns; its text puts the heading "Oxygen" of one column beside "must contain at least
    30% diluent" of another. The real model wrote "the oxygen fraction is at least 30%" from it."""
    raw = ("             Diluent Gas                                       Total pressure is maintained\n"
           "   Nominally, the cabin atmosphere                             between 26.2 kPa < pressure ≤\n"
           "                                           Oxygen   must contain at least 30% diluent        103 kPa\n"
           "        gas. Measurable oxygen            For all systems, the range of           14.9 psia).\n"
           "   absorption atelectasis occurs with      ambient dry-gas ppO2 is to be        spacesuit operations\n"
           "    fractions of oxygen above 50%. A        considered in the context of       may be exposed\n")
    page = Passage("P1", "unit", 0, len(raw), " ".join(raw.split()), Counter(tokenize(raw)), raw=raw)
    wrong = check_quantities("ECLSS keeps the oxygen fraction at least 30%.", [page], [page])
    assert wrong["problems"] and "goes with 50" in wrong["problems"][0]
    assert not check_quantities("The cabin atmosphere must contain at least 30% diluent gas.", [page], [page])["problems"]


def test_document_codes_the_model_writes_become_titles() -> None:
    from src.retrieval.answering import name_documents
    data = {"sections": [{"heading": "D1", "points": [{"text": "D2 gives 57 kPa; D10 is unknown."}], "rows": []}],
            "conflicts": [{"text": "D1 and D2 differ."}], "gaps": ["D2 has no cost."]}
    name_documents(data, {"OCHMO brief": "D1", "BVAD": "D2"})
    assert data["sections"][0]["heading"] == "OCHMO brief"
    assert data["sections"][0]["points"][0]["text"] == "BVAD gives 57 kPa; D10 is unknown."
    assert data["conflicts"][0]["text"] == "OCHMO brief and BVAD differ." and data["gaps"] == ["BVAD has no cost."]


def test_a_list_closed_by_one_citation_is_evidence_but_a_reference_list_is_not() -> None:
    from src.retrieval.answering import low_value
    mmsev = ("Current Parts of the MMSEV ECLSS: • Pressure Control System (PCS) - regulates cabin total pressure and "
             "constituent partial pressures • Air Revitalization System (ARS) - provides cabin air circulation and thermal "
             "control. Trace contaminant control, CO2 scrubbing, recuperates moisture, and atmospheric monitoring • Waste "
             "Control System (WCS) - collects and stores human metabolic waste and food and packaging waste • Potable Water "
             "System (PWS) - dispenses both hot and cool potable water for drink and meal preparations and hygiene For "
             "additional information: Stambaugh et al. (2013). Environmental Controls and Life Support System (ECLSS) "
             "Design for a Multi-Mission Space Exploration Vehicle (MMSEV). 43rd International Conference on "
             "Environmental Systems. https://doi.org/10.2514/6.2013-3428")
    bibliography = ("162 TM X-53957, Weidner, D. K. Space Environment Criteria Guidelines for Use in Space Vehicle "
                    "Development, NASA-MSFC, 10-17-69 163 * Sinclair, W. K., Radiation protection guidance, Proceedings "
                    "of the conference on radiation, pp. 12-19 164 Smith, A. B. Human factors, Vol. 3")
    assert low_value(mmsev) is None
    assert low_value(bibliography) == "references"


# ------------------------------------------------------------------------------------------ fixes from the second run
def test_not_exceed_is_an_upper_bound() -> None:
    source = _p("P1", "The rate of pressure change shall not exceed 13.5 psi/min for pressure changes greater than 1.0 psi.")
    assert not check_quantities("The rate of pressure change must not exceed 13.5 psi/min.", [source], [source])["problems"]
    assert check_quantities("The rate of pressure change is at least 13.5 psi/min.", [source], [source])["problems"]


def test_a_bound_the_layout_hides_is_weak_not_removed() -> None:
    source = _p("P1", "Total pressure is maintained between 26.2 kPa and, in another column, 103 kPa (3.8 psia).")
    result = check_quantities("Cabin pressure 26.2 kPa < pressure ≤ 103 kPa.", [source], [source])
    assert not result["problems"] and result["weak"] and "no bound was found" in result["weak"][0]


def test_numbers_in_document_titles_are_not_checked_as_values() -> None:
    from src.retrieval.answering import verify
    passage = _p("P1", "The most recent recommendation for high frequency EVA is 57 kPa (8.2 psia) total pressure.")
    data = {"sections": [{"heading": "", "format": "paragraph", "columns": [], "rows": [], "points": [
        {"text": "BVAD2-1-2022_For-Signature Smith.pdf recommends 57 kPa for high frequency EVA.", "sources": ["P1"],
         "basis": "source"}]}], "conflicts": [], "gaps": []}
    checked = verify(data, {"P1": passage}, {}, ["BVAD2-1-2022_For-Signature Smith.pdf"])
    assert checked["removed"] == [] and len(checked["sections"][0]["points"]) == 1


def test_the_evaluation_resumes_stops_on_low_memory_and_flags_slept_timings(app, tmp_path, monkeypatch) -> None:
    from src.orchestration import assistant_eval
    dataset = {"name": "t", "version": 1, "documents": {"a": "doc-a.pdf", "b": "doc-b.pdf"}, "questions": [
        {"id": "q1", "category": "numerical", "question": QUESTION, "relevant": [["a", 1]],
         "facts": [{"id": "f", "text": "", "pages": [["a", 1]], "match": [["electrolysis"]]}]},
        {"id": "q2", "category": "numerical", "question": QUESTION, "relevant": [["a", 1]],
         "facts": [{"id": "f", "text": "", "pages": [["a", 1]], "match": [["electrolysis"]]}]}]}
    path = tmp_path / "set.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")
    answer = "STATUS: answered\n- The Oxygen Generation System produces oxygen by electrolysis of water. [P1]\n"
    model = ScriptedModel(answer)
    _with_model(app, model)
    for store_doc in ("doc-a", "doc-b"):
        app.store.documents.update_one({"_id": store_doc}, {"$set": {"project_id": "default"}})
    out = tmp_path / "run"
    memory = iter([8.0, 0.5])                              # enough for q1, too little for q2
    monkeypatch.setattr(assistant_eval, "free_memory_gb", lambda: next(memory))
    first = assistant_eval.run(app, "default", path, out, progress=lambda line: None)
    assert [s["id"] for s in first["questions"]] == ["q1"] and not first["complete"]
    assert first["not_run"] == [{"id": "q2", "reason": "only 0.5 GB memory free"}]
    log = (out / "progress.log").read_text(encoding="utf-8")
    assert "q1: asking" in log and "q2: not started, only 0.5 GB memory free" in log
    monkeypatch.setattr(assistant_eval, "free_memory_gb", lambda: 8.0)
    again = assistant_eval.run(app, "default", path, out, resume=True, progress=lambda line: None)
    assert again["complete"] and len(model.prompts) == 2            # q1 came from its checkpoint, q2 was asked
    assert "q1: scored from the saved answer" in (out / "progress.log").read_text(encoding="utf-8")
    slept = {"answer": {"timing": {"output_tokens": 260, "generate_ms": 58_498_400}}}
    assert assistant_eval.timing_suspect(slept) and not assistant_eval.timing_suspect(
        {"answer": {"timing": {"output_tokens": 260, "generate_ms": 41_000}}})
    stopped = assistant_eval.run(app, "default", path, tmp_path / "short", max_minutes=0, progress=lambda line: None)
    assert stopped["questions"] == [] and all("maximum runtime" in s["reason"] for s in stopped["not_run"])
