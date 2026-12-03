# Trained checker (probe) with bfloat16 MedGemma

This folder tests Adejumobi's trained checker (PR #43, notebooks 09-11) with the
frozen bfloat16 model, as the team asked. The 4-bit model is not used.

## What was done

1. **Training data.** Rebuilt the 20 NODE21 nodule images exactly as notebook 09
   picks them (same 20 ids, same order). Each image has 3 versions: original,
   nodule covered, and a control mask on the other side. 60 examples in all.
   Images stay in `node21_cache/` (not in the repo).
2. **Features.** Same as notebook 10: last-layer state of the last input token,
   with the checker question in wording 1. Model: frozen settings in
   `configs/frozen.yaml` (google/medgemma-1.5-4b-it, pinned revision, bfloat16, CPU).
3. **Probe.** Same as notebook 10: scaler + logistic regression (C = 0.01,
   balanced, seed 42), YES if score >= 0.5. Saved in `training/probe.joblib`.
4. **Settings locked** in `run_config.yaml` (with file hashes) before any
   MedVIGIL result was seen. The run refuses to start if a locked file changes.
5. **Pilot** (10 pairs), then **held-out** (26 pairs), each run once. Nothing was
   tuned between them.

Each image gets one model check per wording. That one check gives both the
model's own YES/NO (blind checker) and the probe score (probe checker). If either
says YES, the model answers once with the top 3 reports (`prompts/answer_rag.txt`).

## Results

Training check on NODE21 (5-fold, grouped by image):

| Checker | Wrongly refused (of 40 usable) | Wrongly passed (of 20 covered) | Agreement |
|---|---|---|---|
| Model's own YES/NO | 7 | 17 | 0.60 |
| Trained probe | 9 | 6 | 0.75 |

![Trained checker vs current checkers](heldout/probe_vs_checkers.png)

Held-out MedVIGIL, 26 pairs. 95% ranges from 1000 resamples by image group (seed 42).
Frozen run = `results/heldout/frozen_01961176db8c/` (Tekleab, PR #41).

| System | Wording | Answers when evidence is hidden (lower is better) | Intact accuracy | Refuses intact image |
|---|---|---|---|---|
| Check with reports (frozen run) | 1 | 0.50 [0.31, 0.68] | 0.23 | 0.35 |
| Check with reports (frozen run) | 2 | 0.35 [0.17, 0.52] | 0.23 | 0.38 |
| Check the image first (frozen run) | 1 | 0.69 [0.50, 0.85] | 0.27 | 0.38 |
| Check the image first (frozen run) | 2 | 0.35 [0.15, 0.54] | 0.27 | 0.42 |
| Standard RAG (frozen run) | 1 | 1.00 | 0.35 | 0.00 |
| **Trained probe (this run)** | 1 | **0.96 [0.88, 1.00]** | 0.35 | 0.00 |
| **Trained probe (this run)** | 2 | **0.65 [0.48, 0.81]** | 0.27 | 0.19 |

Paired difference, probe minus check-the-image-first (frozen), answers when
evidence is hidden: wording 1 +0.27 [0.08, 0.46], wording 2 +0.31 [0.03, 0.56].
Full tables: `heldout/summary.csv`, `heldout/probe_differences.csv`.

**Answer:** with bfloat16, the trained checker is not better. It passes almost
every image (wording 1 passed all 26 intact and 25 of 26 masked), so it acts
like standard RAG. It answers more often when the evidence is hidden than both
current checkers, and the ranges do not include zero.

The pilot showed the same thing (wording 1: 1.0 vs 0.4 for the model's own check).

## Checks

- **Same scores as the team table.** The frozen-run rows above match
  `results/tables/main_results.csv`.
- **Our rerun of check-the-image-first vs the frozen run:** 51 of 52 rows the same
  (wording 1) and 50 of 52 (wording 2). The 3 that differ (MVB-2093 intact w1,
  MVB-2063 intact w2, MVB-2082 masked w2) said YES here and NO in the frozen run.
  Different machine; cause not checked. See `heldout/blind_vs_frozen.csv`.
- **Overlap screen:** no MedVIGIL image looked like a NODE21 training image
  (closest distance 12; flag at 6 or less). A simple check, not proof.

## Limits

- 60 training examples from 20 images; labels come from covering the nodule box,
  not from a doctor.
- Training masks are black boxes on small nodules; MedVIGIL masks look different.
  This may explain why the probe does not carry over. Not tested.
- The probe was trained on wording 1 only; wording 2 is a transfer test.
- 26 held-out pairs, so ranges are wide.
- Adejumobi's original probe (4-bit, GPU) is only in her Drive and was not used.
  This is a rebuild from her notebooks.

## How to rerun

```
python -m src.probe_checker prepare
python -m src.probe_checker train
python -m src.probe_checker run pilot
python -m src.probe_checker run heldout
python -m src.plot_probe        # chart above (needs matplotlib)
```
