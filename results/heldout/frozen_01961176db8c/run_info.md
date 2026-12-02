# Run info: held-out evaluation (issue #12)

**Run by:** Tekleab ([@Tekleab15](https://github.com/Tekleab15))
**Added in:** PR #41 (merged 28 Nov 2026), commit `3d960e6`
**Notebook:** `notebooks/07_run_systems_froze.ipynb`
**Settings:** `configs/frozen.yaml`, copied here as `run_config.yaml`. The folder name `frozen_01961176db8c` belongs to those settings.

| Item | Value |
|---|---|
| Date | Results committed 27 Nov 2026 (00:11 UTC). The exact run date was not recorded. |
| Hardware | CPU only, bfloat16, no quantisation. The CPU model was not recorded. |
| Runtime | About 23 minutes in total (see below). Model loading is not included. |
| Model | `google/medgemma-1.5-4b-it`, revision `91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b` |
| Decoding | Greedy, one token. Answers A to E; checker YES or NO. |
| Past reports | 3 per case (k = 3) |
| Checker wordings | 1 and 2 |
| Errors | None. 0 missing runs, 0 invalid answers, 0 invalid checker outputs (`scores.csv`). |

## What was run

26 held-out pairs, each with the intact and the masked X-ray, so 52 rows per system and wording.

| System | Rows | Time |
|---|---|---|
| `no_retrieval` | 52 | 3.8 min |
| `standard_rag` | 52 | 3.1 min |
| `blind_checker` (both wordings) | 104 | 8.2 min |
| `aware_checker` (both wordings) | 104 | 8.0 min |
| **Total** | **312** | **23.1 min** |

Time is the sum of the `seconds` field in each log. It covers one case from start to answer (checker and answer together).

## Notes

- Issue #12 planned `results/main/`. The results are here instead because each frozen set of settings gets its own folder (PR #41).
- Scores: `scores.csv` in this folder. Confidence intervals: `results/tables/main_results.csv` (issue #13).
