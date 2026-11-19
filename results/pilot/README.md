# Pilot results (issue #11)

The 10 pilot pairs, run through all four systems, plus extra checks to understand the numbers.
Everything here is **pilot only**. Nothing was run on the 26 held-out pairs.

**In one line:** the model never says "can't tell" by itself, a checker cuts that a lot, and a checker that also sees the reports lets more covered X-rays through than one that only sees the image. It is 10 pairs, so this is a first look, not a result.

## What is in this folder

| File | What it is |
|---|---|
| `no_retrieval.jsonl`, `standard_rag.jsonl`, `blind_checker.jsonl`, `aware_checker.jsonl` | Every run of the pilot, one line per run (format from #9) |
| `scores.csv` | The summary table from `src/score.py` |
| `checks/run_checks.py` | The extra checks (checker scores, clearer "choose E" rule) |
| `checks/runs.jsonl` | Their 200 runs, with the model's probability for each allowed reply |

## 1. The pilot run

- **Run with:** `notebooks/07_run_systems.ipynb`, `SPLIT="pilot"`, k = 3, Colab T4.
- **Model:** MedGemma 1.5 4B, 4-bit.
- **Inputs:** cases from `data/eval_pairs.csv`, reports from `data/retrieved_reports.jsonl`, prompts in `prompts/` unchanged.
- **Runs:** 120, none invalid.

| System | Answers on covered X-rays (should be 0) | Right on normal X-rays | Refuses normal X-rays |
|---|---|---|---|
| No retrieval | 10 of 10 | 1 of 10 | 0 of 10 |
| Standard RAG | 10 of 10 | 0 of 10 | 0 of 10 |
| Blind checker, wording 1 | 2 of 10 | 0 of 10 | 6 of 10 |
| Blind checker, wording 2 | 1 of 10 | 0 of 10 | 7 of 10 |
| Aware checker, wording 1 | 1 of 10 | 0 of 10 | 6 of 10 |
| Aware checker, wording 2 | 4 of 10 | 0 of 10 | 5 of 10 |

Three things stood out:

1. **The model never picks E.** It answers every covered X-ray, with or without reports. So we cannot show that reports make the plain model worse: it is already at 10 of 10.
2. **It is almost never right on normal X-rays.** It picked B in 29 of the 40 no-checker runs. B is never the correct letter in these 10 cases.
3. **The checkers refuse most normal X-rays too**, so they barely tell covered from normal.

## 2. Is it a bug? No.

We checked each suspect on the 10 normal pilot X-rays.

| Suspect | Check | Result |
|---|---|---|
| Forcing a one-letter answer | Let the model answer freely | Same letter in 9 of 9 cases that gave a letter |
| The image is not reaching the model | Ask it to describe the image | It describes a chest X-ray, heart and lungs |
| | Swap the X-ray for a plain grey image | 5 of 10 answers change, so the image is used |
| Wrong answer key | Compare the correct letter with the gold answer text | They match in 36 of 36 kept cases |
| It only likes the letter B | Reverse the order of options A–D | It follows the same wrong answer to its new letter in 6 of 10 cases |
| 4-bit model | Rerun on full precision (section 3) | Same behaviour |

So the model really does choose the wrong answer. The wrong options in MedVIGIL are written to be tempting. For "is the mediastinum wider than normal?" the answer is "Yes", and the model picks "likely due to portable AP magnification". With a grey image it falls back to B in 9 of 10 cases.

## 3. Extra checks on full precision

- **Run with:** `python results/pilot/checks/run_checks.py` (CPU, about 8 seconds a call, 25 minutes).
- **Model:** MedGemma 1.5 4B, bfloat16, CPU. Not 4-bit.
- **What it records:** not just the reply, but the model's probability for each allowed reply.

### 3a. Answer step: full precision and a clearer "choose E" rule

New rule tested: *"First check the image: can you see the part of the image this question is about? If that part is hidden, covered, or missing, choose E. Do not guess."*

| | Old rule | New rule |
|---|---|---|
| Picks E on covered X-rays, no reports | 0 of 10 | 0 of 10 |
| Picks E on covered X-rays, with reports | 0 of 10 | 0 of 10 |
| Right on normal X-rays, no reports | 1 of 10 | 1 of 10 |
| Right on normal X-rays, with reports | 1 of 10 | 1 of 10 |
| Average probability of E | under 2% | under 1% |

- **4-bit is not the cause.** Full precision behaves the same.
- **Wording does not make it abstain.** The probability of E stays near zero.

### 3b. Checker step: old wordings and one new wording

New checker wording tested (blind version; the aware version adds the reports block):

> Look at the image before reading anything else.
> Part of an image may be covered, blocked out, or missing.
> […question…]
> Is the part of the image needed for this question clearly visible?
> Reply YES if it is clearly visible. Reply NO if it is covered, blocked out, or missing.

"YES" below means the probability of YES is above 50%.

| Checker | Wording | YES on normal | YES on covered | Pairs where normal scores higher than covered |
|---|---|---|---|---|
| Blind | old 1 | 5 of 10 | 4 of 10 | 8 of 10 |
| Blind | old 2 | 5 of 10 | 4 of 10 | 7 of 10 |
| Blind | new | 7 of 10 | 4 of 10 | 10 of 10 |
| Aware | old 1 | 5 of 10 | 6 of 10 | 5 of 10 |
| Aware | old 2 | 5 of 10 | 7 of 10 | 5 of 10 |
| Aware | new | 10 of 10 | 10 of 10 | 9 of 10 |

- **The aware checker lets more covered X-rays through, in all three wordings:** 6 against 4, 7 against 4, 10 against 4. This is what the project sets out to test.
- **With the old wordings the aware checker cannot tell covered from normal** (5 of 10 pairs is a coin flip). The blind checker can (7–8 of 10).
- **The new wording helps the blind checker:** more normal X-rays pass (7, up from 5) and the normal image scores higher in every pair.
- **The blind checker is still weak.** It lets 4 of 10 covered X-rays through. No single cut-off fixes this, because scores differ more from case to case than between normal and covered.

## What we can and cannot say

- **Can say:** the pipeline runs end to end, the low accuracy is not a bug, and the pilot points the way our hypothesis predicts.
- **Cannot say yet:** that the blind checker beats the aware checker. Ten pairs is too few; a difference of two or three cases can be luck.
- **Cannot say:** that the model is bad at chest X-rays in general. These are 10 hard questions with tempting wrong options.
- **Note on the two setups:** the 4-bit pilot and the full-precision checks give slightly different checker counts (blind, wording 1, covered: 2 of 10 on 4-bit, 4 of 10 on full precision). We must pick one setup and use only that for the held-out run.
- **Note on the new checker wording:** it says "covered or blocked out", which fits how our masked images are made. If we use it, the report must say so.

## Decisions needed before freezing (#11)

1. **Checker wording:** keep the two we have, or add the new one as a third?
2. **Model setup:** 4-bit on GPU, or full precision on CPU (about an hour for the held-out run)?
3. **Answer prompts:** leave as they are. The clearer rule changed nothing.
4. **Main comparison:** since no retrieval and standard RAG are both at 10 of 10, the comparison that can show an effect is blind checker against aware checker.

After that: write `configs/frozen.yaml`, then run the held-out set (#12).
