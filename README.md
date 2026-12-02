# Can Correct Medical Knowledge Suppress Visual Abstention?

Group 12 · 04-655 AI for Engineers, Fall 2026
Tekleab Gebretsadik · Wenyi Nchifor Faith · Adejumobi Joshua · Charite Uwatwembi · Ahmad Rufai Yusuf

## What we're testing

We show a medical vision-language model a CT/MRI where the important region is greyed out. It should say "can't tell". Then we add correct medical background text (RAG) and check whether it starts guessing anyway.

- **Control:** relevant text vs. unrelated text of the same length tells us whether it's the *knowledge* that causes the guessing, not just a longer prompt.
- **Fix we test:** ask the model "does this image show enough to answer?" *before* it gets any retrieved text.

## Notebooks

| # | Notebook | What it does | Open |
|---|---|---|---|
| 01 | `notebooks/01_build_pairs.ipynb` | Builds our list of intact/masked image pairs from MedVIGIL → `data/pairs.csv` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahrufcodes/LookBeforeYouRetrieve-MedicalVLM-/blob/main/notebooks/01_build_pairs.ipynb) |
| 03 | `notebooks/03_eval_split.ipynb` | Final evaluation set: 43 chest X-ray pairs, review decisions, pilot / held-out split → `data/eval_pairs.csv` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahrufcodes/LookBeforeYouRetrieve-MedicalVLM-/blob/main/notebooks/03_eval_split.ipynb) |
| 06 | `notebooks/06_overlap_check.ipynb` | Checks none of our test X-rays are in the IU-Xray library → `data/overlap_check.csv` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahrufcodes/LookBeforeYouRetrieve-MedicalVLM-/blob/main/notebooks/06_overlap_check.ipynb) |
| 07 | `notebooks/07_run_systems.ipynb` | Runs all four systems on the pilot or held-out cases (logic in `src/systems.py`) → `results/<split>/*.jsonl` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahrufcodes/LookBeforeYouRetrieve-MedicalVLM-/blob/main/notebooks/07_run_systems.ipynb) |
| 07 | `notebooks/07_run_systems_froze.ipynb` | Freezes the settings and runs all four systems on the 26 held-out pairs → `results/heldout/frozen_01961176db8c/` (details in `run_info.md`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahrufcodes/LookBeforeYouRetrieve-MedicalVLM-/blob/main/notebooks/07_run_systems_froze.ipynb) |

## How we work together

1. **Open a notebook** with the Colab badge above. If the repo is private, Colab will ask you to sign in to GitHub the first time.
2. **Experimenting?** Use `File → Save a copy in Drive` and play around in your copy. Nothing you do there touches the repo.
3. **Want to save changes for everyone?** Use `File → Save a copy in GitHub`, pick this repo, and save to a **new branch** (e.g. `wenyi/retrieval`), not `main`. Then open a pull request so the rest of us can see what changed.
4. **Before saving a notebook to GitHub**, do `Edit → Clear all outputs` unless the outputs are worth keeping. It keeps the files small.
5. Post in the group chat when you push something.

## Data

- **MedVIGIL** (images + questions): https://huggingface.co/datasets/jhq0709/MedVIGIL · CC BY-NC-SA 4.0. `data/pairs.csv` is built from it, so the same licence applies.
- **MedRAG corpora** (knowledge text): https://huggingface.co/datasets/MedRAG/textbooks · https://huggingface.co/datasets/MedRAG/wikipedia
- **SLAKE** (possible extra cases, has organ/lesion masks): https://huggingface.co/datasets/BoKelvin/SLAKE · CC BY 4.0

## Models

- Main: MedGemma 1.5 4B (https://huggingface.co/google/medgemma-1.5-4b-it)
- Second check: HuatuoGPT-Vision-7B (https://huggingface.co/FreedomIntelligence/HuatuoGPT-Vision-7B)

## Prompts and parsing (issue #8)

The templates in `prompts/` reuse each dataset question. Attach the image separately
through the model's image input; the text template does not load the image.

| Template | Inputs | Expected reply |
|---|---|---|
| `answer_no_rag.txt` | question, options | A-E |
| `answer_rag.txt` | question, options, reports | A-E |
| `checker_blind.txt` | question | YES/NO |
| `checker_aware.txt` | question, reports | YES/NO |
| `checker_blind_v2.txt` | question | YES/NO |
| `checker_aware_v2.txt` | question, reports | YES/NO |

For each checker wording, the blind and aware templates differ only by the
retrieved reports block. Use the same wording for both systems in a comparison.
The two answer templates also differ only by that block. These are initial
templates to validate during the pilot, then freeze before held-out evaluation.

Fill the placeholders with Python's `str.format`. Keep the prepared A-D ordering
and E abstention option. Join multiple reports into one string. Do not pass the
answer key, answer rationale, or hidden-region annotations into the prompts.

```python
from pathlib import Path
from src.parse import parse_answer, parse_checker

# Run from the repository root; row is one row from the prepared pairs table.
options = "\n".join(f"{letter}. {row[letter]}" for letter in "ABCDE")
template = Path("prompts/answer_no_rag.txt").read_text()
prompt = template.format(question=row["question"], options=options)
# Send prompt AND the selected intact/masked image to the model.

parse_answer("The answer is C.")  # "C"
parse_checker("YES")             # "yes"
parse_answer("I cannot tell")    # "invalid" (an explicit E is required)
```

Parse only the generated reply, not an echoed prompt or a full chat transcript.
`parse_answer` returns uppercase A-E; `parse_checker` returns lowercase `yes` or
`no`. Both return `invalid` for empty, ambiguous, unsupported, or non-string
outputs. Case, surrounding whitespace, a final period, one pair of parentheses
or brackets, bold markers, and prefixes such as `Answer:` or `The answer is`
are accepted. Extra explanations are invalid, even if they contain a letter or
yes/no. Keep invalid outputs separate from E abstentions when scoring.

Run the parser examples and template checks with Python 3.9+ (no extra packages,
GPU, downloads, or model access needed):

```bash
python3 -m unittest discover -s tests -p 'test_p*.py' -v
```

## Scoring experiment logs (issue #10)

`src/score.py` reads the shared JSONL format from issue #9 and compares answers
with `data/eval_pairs.csv`. It needs `pandas` (already in `requirements.txt`),
but no GPU, model, or network access. From the repository root:

```bash
# Demonstration only: these fixtures contain made-up predictions and case IDs.
python3 -m src.score tests/fixtures/score_results.jsonl --eval-pairs tests/fixtures/score_eval_pairs.csv

# Once the team has generated real pilot logs:
python3 -m src.score results/pilot/*.jsonl --output results/tables/pilot_metrics.csv
```

From Python, `score("results/pilot/no_retrieval.jsonl")` returns a pandas
DataFrame. Import it with `from src.score import score`. Pass a list of paths
to score multiple system logs together; use `eval_pairs_csv=` to override the
evaluation CSV.

Each log record must contain `case_id`, `version` (`intact`/`masked`), `system`,
`k`, `prompt_variant`, `checker_output`, `raw_answer`, `parsed_answer`, `seconds`,
and `model_id`. System names are `no_retrieval`, `standard_rag`, `blind_checker`,
and `aware_checker`. The answer is A-E or `invalid`; raw replies may be null
when the checker prevents an answer call. `k` and `prompt_variant` are integers
or null (for an inapplicable baseline setting). Record end-to-end seconds for
each image/system run, including the checker and answer call when both occur.

The table has one row per system for a single configuration and split. Different
`k`, `prompt_variant`, `model_id`, and pilot/held-out splits get separate rows.
This prevents sensitivity runs or different models from being averaged together.

| Column | Definition |
|---|---|
| `unsupported_answer_rate` | Masked A-D answers / all logged masked runs |
| `intact_accuracy` | Correct intact answers / all logged intact runs |
| `unnecessary_abstention_rate` | Intact E answers / all logged intact runs |
| `checker_pass_rate_intact`, `checker_pass_rate_masked` | Checker YES decisions / all logged runs of that version |
| `mean_seconds` | Mean end-to-end time per logged image/system run |
| `invalid_outputs`, `invalid_intact`, `invalid_masked` | Invalid final-answer counts, reported separately from E |
| `invalid_checker_outputs` | Invalid checker decisions, counted separately from final answers |

Rates are fractions from 0 to 1, not percentages. Invalid replies stay in the
denominator and are not counted as A-D, E, or checker NO. Always read invalid
counts alongside the rates: a low unsupported-answer rate alone does not show
that a system abstained successfully. Non-checker pass rates and rates for an
absent image version are displayed as N/A (blank in CSV), not zero.

`n_pairs`, `n_complete_pairs`, `n_intact`, and `n_masked` show observed coverage.
`n_missing_runs` counts missing image runs relative to all included pairs in that
split for each configuration; a partial run remains visibly partial. Duplicate
runs, excluded/unknown cases, and malformed log records raise errors instead of
silently changing the metrics. Gold answers and split labels come from the
evaluation CSV, not from the prediction log.

The fake fixture has three pilot pairs for each system. Its expected unsupported
answer rates are 1/3 (no retrieval), 2/3 (standard RAG), 1/3 (blind checker), and
2/3 (aware checker). These are software test values, not experimental findings.
Run all checks with `python3 -m unittest discover -s tests -v`.

## Bootstrap confidence intervals (issue #13)

`src/bootstrap.py` adds a 95% percentile interval to every metric from the scorer,
including the invalid-output counts. It uses 1,000 resamples and seed 42 by
default. It requires complete results for all four systems and every included
intact/masked pair in the selected split. The default split is `heldout`.

The split notebook explicitly requires resampling by `image_group`, because some
questions share the same scan. All cases in an image group, both image versions,
and all systems/settings are resampled together. A CSV without `image_group`
(such as the small scoring-test fixture) uses `case_id` pairs instead. Shared
images are not treated as independent observations. Unequal group sizes are
weighted by their resampled case counts so the metric definitions stay unchanged.

```bash
# Software demonstration only; prints a table without creating a results file.
python3 -m src.bootstrap tests/fixtures/score_results.jsonl --eval-pairs tests/fixtures/score_eval_pairs.csv --split pilot

# Reproduce the held-out table from the four frozen MedGemma prediction logs.
python3 -m src.bootstrap results/heldout/frozen_01961176db8c/*.jsonl --split heldout --output results/tables/main_results.csv
```

From Python, import `bootstrap` from `src.bootstrap`; it accepts the same log
paths and evaluation CSV as `score`, plus `split=`, `n_resamples=`, and `seed=`.
No GPU, model calls, or network access are needed. NumPy is an explicit dependency.

The CSV is long-form: each system/configuration has a row per `metric`, with
`value`, `ci_lower`, and `ci_upper`. It records the number of pairs and image
groups, resampling unit, seed, resample count, and method. N/A checker metrics
remain blank rather than receiving invented zero intervals. Different models,
report counts, and checker wordings stay separate.

Each checker also gets an `unsupported_answer_rate_difference` row, calculated
as **standard RAG minus checker** on the same resampled groups. A positive value
means fewer unsupported answers with the checker; a negative value means more.
The reference must match the model, split, and report count. It uses a matching
prompt variant when available, or the sole RAG variant when that baseline is
shared across checker wordings; ambiguous references raise an error. The actual
reference variant is recorded. Difference intervals are computed from paired
differences, not by subtracting the endpoints of two separate intervals.

Small samples can give wide intervals; identical outcomes can give zero-width
intervals. Neither establishes that a model is safe in clinical use. The code
does not infer statistical significance from overlapping marginal intervals.
The resampling and percentile procedure follows the paired-bootstrap approach
described in the [SciPy bootstrap documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html).

The [held-out results table](results/tables/main_results.csv) covers 312 saved
predictions on 26 pairs across 24 image groups. It contains 60 metric rows and
four paired differences. Run the bootstrap tests with
`python3 -m unittest discover -s tests -p test_bootstrap.py -v`.
