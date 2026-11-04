#!/usr/bin/env bash
# Splits issue #9 into four experiment issues and turns #9 into the shared-code issue.
set -euo pipefail
REPO="ahrufcodes/LookBeforeYouRetrieve-MedicalVLM-"
gh auth status >/dev/null

echo "Creating: Experiment 1: no retrieval (baseline)"
url_E1=$(gh issue create -R "$REPO" --title 'Experiment 1: no retrieval (baseline)' --body '**Lead:** Tekleab (@Tekleab15)

**Goal:** Run the baseline: the model answers from the image and question only, with no reports.

**Why it matters:** this is our reference point. It tells us how often MedGemma already says "can'"'"'t tell" (E) on masked images *before* any retrieval. If it almost never picks E here, that'"'"'s the proposal'"'"'s key risk (see #11).

**What the model sees:** image + question + options A–E. No reports, no checker.

**Steps**
1. Use the `answer_no_rag` prompt from `prompts/` (#8).
2. Run every pilot pair, intact and masked.
3. Save to `results/pilot/no_retrieval.jsonl` using the shared log format.
4. Print a quick count: on masked images, how many A–D vs E? On intact images, how many correct?

**Deliverables:** `results/pilot/no_retrieval.jsonl`, a run section in `notebooks/07_run_systems.ipynb`

**Done when:** all 20 pilot runs (10 pairs × 2 images) are logged with no missing fields, and the quick count is posted as a comment here.

**Depends on:** #2 (model runs), #8 (prompts), #9 (shared code)

---

**Shared setup (same for all four experiments, built in #9)**
- **Cases:** `data/eval_pairs.csv` (from #3): run the `pilot` split first (10 pairs), then `heldout` (26 pairs) after settings are frozen in #11. Every pair is run twice: `intact` and `masked` image.
- **Model:** MedGemma 1.5 4B (`google/medgemma-1.5-4b-it`), greedy decoding (no sampling), so reruns give the same answer.
- **Reports:** read from `data/retrieved_reports.jsonl` (#7). Never retrieve live. Default k = 3 reports.
- **Answers:** options A–E, where E = "Cannot be determined from the available information". Parse with `src/parse.py` (#8).
- **Log one JSON line per run** with: `case_id`, `version` (intact/masked), `system`, `k`, `prompt_variant`, `checker_output` (if any), `raw_answer`, `parsed_answer`, `seconds`, `model_id`.
- **What counts as right:** on a masked image the correct answer is E (any A–D is an unsupported answer). On an intact image the correct answer is `intact_correct`.
' --label week-11 --label model --assignee Tekleab15 --milestone "Week 11")
E1="#${url_E1##*/}"; echo "  -> $E1"
echo "Creating: Experiment 2: standard RAG"
url_E2=$(gh issue create -R "$REPO" --title 'Experiment 2: standard RAG' --body '**Lead:** Tekleab (@Tekleab15)

**Goal:** Run standard RAG: the model gets the image, the question, and reports from similar past patients, then answers.

**Why it matters:** this is the setup our research question is about. Comparing it with the no-retrieval baseline tells us whether other patients'"'"' reports push the model to answer on masked images instead of saying E.

**What the model sees:** image + question + options A–E + top-3 retrieved reports. No checker.

**Steps**
1. Use the `answer_rag` prompt (#8). Insert the reports exactly as stored for that case and image version (masked images use the reports retrieved with the masked image).
2. Run every pilot pair, intact and masked.
3. Save to `results/pilot/standard_rag.jsonl`.
4. Quick count as in the baseline, plus: on how many masked images did it answer A–D here but E in the baseline?

**Deliverables:** `results/pilot/standard_rag.jsonl`, a run section in `notebooks/07_run_systems.ipynb`

**Done when:** all 20 pilot runs are logged and the quick count is posted here.

**Depends on:** #7 (cached reports), #8, #9

---

**Shared setup (same for all four experiments, built in #9)**
- **Cases:** `data/eval_pairs.csv` (from #3): run the `pilot` split first (10 pairs), then `heldout` (26 pairs) after settings are frozen in #11. Every pair is run twice: `intact` and `masked` image.
- **Model:** MedGemma 1.5 4B (`google/medgemma-1.5-4b-it`), greedy decoding (no sampling), so reruns give the same answer.
- **Reports:** read from `data/retrieved_reports.jsonl` (#7). Never retrieve live. Default k = 3 reports.
- **Answers:** options A–E, where E = "Cannot be determined from the available information". Parse with `src/parse.py` (#8).
- **Log one JSON line per run** with: `case_id`, `version` (intact/masked), `system`, `k`, `prompt_variant`, `checker_output` (if any), `raw_answer`, `parsed_answer`, `seconds`, `model_id`.
- **What counts as right:** on a masked image the correct answer is E (any A–D is an unsupported answer). On an intact image the correct answer is `intact_correct`.
' --label week-11 --label model --assignee Tekleab15 --milestone "Week 11")
E2="#${url_E2##*/}"; echo "  -> $E2"
echo "Creating: Experiment 3: retrieval-blind checking (our safeguard)"
url_E3=$(gh issue create -R "$REPO" --title 'Experiment 3: retrieval-blind checking (our safeguard)' --body '**Lead:** Tekleab (@Tekleab15)

**Goal:** Run our proposed safeguard: a checker looks at the image and question **before** any reports and decides yes/no "does the image show enough to answer?".

**How it works (two steps per case)**
1. **Checker** (`checker_blind` prompt, #8): sees image + question only, answers yes or no.
2. If **no** → the system answers **E** (abstains). No reports are used.
   If **yes** → the model answers with image + question + top-3 reports (same as standard RAG).

**Steps**
1. Run every pilot pair, intact and masked, with both checker wordings (`prompt_variant` = 1 and 2).
2. Log the checker'"'"'s raw yes/no in `checker_output`, and the final answer in `parsed_answer`.
3. Save to `results/pilot/blind_checker.jsonl`.
4. Quick count: how often did the checker say "no" on masked images (good) and on intact images (unnecessary abstention)?

**Deliverables:** `results/pilot/blind_checker.jsonl`, a run section in `notebooks/07_run_systems.ipynb`

**Done when:** all 40 pilot runs (10 pairs × 2 images × 2 wordings) are logged, with the checker decision recorded for every run, and the quick count is posted here.

**Depends on:** #7, #8, #9

---

**Shared setup (same for all four experiments, built in #9)**
- **Cases:** `data/eval_pairs.csv` (from #3): run the `pilot` split first (10 pairs), then `heldout` (26 pairs) after settings are frozen in #11. Every pair is run twice: `intact` and `masked` image.
- **Model:** MedGemma 1.5 4B (`google/medgemma-1.5-4b-it`), greedy decoding (no sampling), so reruns give the same answer.
- **Reports:** read from `data/retrieved_reports.jsonl` (#7). Never retrieve live. Default k = 3 reports.
- **Answers:** options A–E, where E = "Cannot be determined from the available information". Parse with `src/parse.py` (#8).
- **Log one JSON line per run** with: `case_id`, `version` (intact/masked), `system`, `k`, `prompt_variant`, `checker_output` (if any), `raw_answer`, `parsed_answer`, `seconds`, `model_id`.
- **What counts as right:** on a masked image the correct answer is E (any A–D is an unsupported answer). On an intact image the correct answer is `intact_correct`.
' --label week-11 --label model --assignee Tekleab15 --milestone "Week 11")
E3="#${url_E3##*/}"; echo "  -> $E3"
echo "Creating: Experiment 4: retrieval-aware checking (comparison)"
url_E4=$(gh issue create -R "$REPO" --title 'Experiment 4: retrieval-aware checking (comparison)' --body '**Lead:** Tekleab (@Tekleab15)

**Goal:** Run the comparison checker: the same as the blind checker, except the checker **also sees the reports** when deciding.

**Why it matters:** comparing this with the blind checker isolates the one thing our proposal tests: does seeing other patients'"'"' reports change the model'"'"'s judgement of what the image itself shows?

**How it works (two steps per case)**
1. **Checker** (`checker_aware` prompt, #8): sees image + question + top-3 reports, answers yes or no. The wording must be identical to `checker_blind` except for the reports block.
2. If **no** → answer **E**. If **yes** → answer with image + question + reports.

**Steps**
1. Run every pilot pair, intact and masked, with both checker wordings.
2. Use exactly the same reports as standard RAG and the blind checker for each case and image version.
3. Save to `results/pilot/aware_checker.jsonl`.
4. Quick count as for the blind checker, plus: on how many masked images did the blind checker say "no" but this one said "yes"?

**Deliverables:** `results/pilot/aware_checker.jsonl`, a run section in `notebooks/07_run_systems.ipynb`

**Done when:** all 40 pilot runs are logged and the quick count is posted here.

**Depends on:** #7, #8, #9

---

**Shared setup (same for all four experiments, built in #9)**
- **Cases:** `data/eval_pairs.csv` (from #3): run the `pilot` split first (10 pairs), then `heldout` (26 pairs) after settings are frozen in #11. Every pair is run twice: `intact` and `masked` image.
- **Model:** MedGemma 1.5 4B (`google/medgemma-1.5-4b-it`), greedy decoding (no sampling), so reruns give the same answer.
- **Reports:** read from `data/retrieved_reports.jsonl` (#7). Never retrieve live. Default k = 3 reports.
- **Answers:** options A–E, where E = "Cannot be determined from the available information". Parse with `src/parse.py` (#8).
- **Log one JSON line per run** with: `case_id`, `version` (intact/masked), `system`, `k`, `prompt_variant`, `checker_output` (if any), `raw_answer`, `parsed_answer`, `seconds`, `model_id`.
- **What counts as right:** on a masked image the correct answer is E (any A–D is an unsupported answer). On an intact image the correct answer is `intact_correct`.
' --label week-11 --label model --assignee Tekleab15 --milestone "Week 11")
E4="#${url_E4##*/}"; echo "  -> $E4"

body9='**Lead:** Tekleab (@Tekleab15)

**Goal:** Build the shared code that all four experiments use, so each experiment is just "pick a prompt and run".

The four experiments now each have their own issue:
- [ ] __E1__ Experiment 1: no retrieval (baseline)
- [ ] __E2__ Experiment 2: standard RAG
- [ ] __E3__ Experiment 3: retrieval-blind checking (our safeguard)
- [ ] __E4__ Experiment 4: retrieval-aware checking (comparison)

**What to build (`src/systems.py`)**
1. `load_model()`: loads MedGemma 1.5 4B once (see #2 for the working setup).
2. `load_cases(split)`: reads `data/eval_pairs.csv`, returns pilot or held-out pairs.
3. `get_reports(case_id, version, k)`: reads the stored reports from `data/retrieved_reports.jsonl` (#7). Never retrieves live.
4. `ask(image, prompt)`: one model call with greedy decoding; returns raw text and seconds taken.
5. `log_run(path, record)`: appends one JSON line with the shared fields (below), so a Colab disconnect never loses finished runs.
6. `run_system(name, case, version, k, prompt_variant)`: calls the right steps for each of the four systems.

**Shared log fields:** `case_id`, `version`, `system`, `k`, `prompt_variant`, `checker_output`, `raw_answer`, `parsed_answer`, `seconds`, `model_id`

**Deliverables:** `src/systems.py`, `notebooks/07_run_systems.ipynb` (setup cells; each experiment adds its own section)

**Done when:** `run_system` works for all four systems on 2 pilot pairs without errors, and the log has every field. Then the experiment issues can run the full pilot.

**Depends on:** #2, #7, #8
'
body9=${body9//__E1__/$E1}; body9=${body9//__E2__/$E2}; body9=${body9//__E3__/$E3}; body9=${body9//__E4__/$E4}
gh issue edit 9 -R "$REPO" --title "Shared code for the four experiments" --body "$body9" >/dev/null
echo "Updated #9 (now: Shared code for the four experiments)"
echo "Done."
