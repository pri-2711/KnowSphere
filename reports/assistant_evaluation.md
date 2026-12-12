# Assistant evaluation on the ECLSS project

Dataset: `evaluation/datasets/eclss_assistant.json` (18 questions: definitions, subsystems, requirements,
numerical values and conditions, crew health, cross-document, source identification). Reference facts were written
from the cited pages of the four ECLSS documents; they have not been reviewed by a domain expert.

Model: qwen2.5:7b (Ollama, CPU, 8 logical cores, no GPU). Measured speed: about 28 tokens/s reading the prompt,
5.5 tokens/s writing. All runs below are real-model runs; the unit tests use fake models and are reported separately.

## Runs

| Run | Code | Questions answered | Failures | Fact recall | Value relations (scored) | Median time |
|---|---|---|---|---|---|---|
| v1 (JSON output) | first synthesis | 5 of the dataset's questions | 1 of 5 (cut off twice, 1,058 s) | 18.7 % | none stated | 119 s |
| v2 run 1 | line format, value check | 18 / 18 | 0 | 56.1 % | 15 correct, 0 wrong | 76 s |
| v2 run 2 | + column-aware check, D-code titles, MMSEV list kept | 16 / 18 (stopped: low memory) | 0 | 62.3 % | 21 correct, 0 wrong | 95 s (15 valid timings) |

Run 2 was paused for 16 hours by Windows standby (02-12 18:02 to 03-12 10:16; event log), then stopped by Claude
Code because the system was low on memory. `num-pressure` was answered across the sleep, so its time (58,545 s)
is excluded. `src-eclss` and `src-eva-atmosphere` were not run in run 2; run 1 answered both (document recall 1.0).

Run 2 details: 87 statements, 19 removed by the checks; output 238 tokens (median), prompt 1,909 tokens (median);
reading the prompt 48.8 s and writing 41.0 s (medians); retrieval 204 ms (median); no answer cut off.

## Automatic precision is not a measure of correctness

The scorer counts a statement as correct when it states a reference fact and relates no reference value wrongly; it
found 0 incorrect statements in run 2. Reading the answers found at least 7 statements that are wrong or misleading:

1. comp-subsystems: "Environmental Monitoring and Control" given as an ECLSS subsystem; BVAD p. 17 lists it as an
   external interface.
2. req-water: "recover >90% of water from hygiene and other activities" joins OCHMO p. 11 (up to 90% of fluid from
   hygiene) and p. 12 (the BPA recovers >90%).
3. cross-water-recovery: "can recycle approximately 2.5 L of potable water per crewmember per day"; 2.5 L is the
   hydration need (p. 11), not a recycling rate.
4. health-calcium: "UPA and WPA together form the Urine Processor Assembly"; they form the Water Recovery System.
5. num-pressure: the 26.2-103 kPa range said to "mitigate absorption atelectasis" (that is the purpose of the
   diluent gas).
6. num-oxygen: crew-of-7 totals (5.397 and 7.581 kg O2/day) given without "crew of 7" for a per-crewmember question;
   the per-person values (0.771, 1.083, 0.376) were missed; respiratory quotients listed among oxygen values.
7. num-temperature: "18°C - 27°C and 25-75% humidity" loses the source's pairing (18°C/75% to 27°C/25%).

Column-mixed text from multi-column pages is also copied into answers ("crew performance environmental waste ...
zone emergency response").

The second run also removed some correct statements because of three defects in the checks, fixed afterwards and
covered by tests (not yet re-measured with the model): numbers in document titles were checked as values; "not
exceed" was read as a lower bound; a bound separated from its value by the page layout removed a correct range.

## Semantic retrieval

Measured with vectors held in memory (nothing written to the database): evidence page recall 0.771 without and
0.781 with semantic retrieval (one question better, one worse); embedding the 3,348 passages took 826 s. Not
enabled.

## How to run

    python -m src.api.cli assistant-eval evaluation/datasets/eclss_assistant.json --out output/assistant_eval/NAME \
        --resume --max-minutes 60 --min-free-gb 1.5

Answers are saved per question (resume scores them again without the model), progress is logged with timestamps
in `progress.log`, no question starts after the maximum runtime or while memory is low, and a time distorted by
sleep is flagged and excluded. Keep the machine awake during a run.
