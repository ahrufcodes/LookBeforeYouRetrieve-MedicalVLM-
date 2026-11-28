# Claude on the pilot (extra experiment)

**Question:** does a stronger, general-purpose model behave better than MedGemma on our test? That is: does it say "can't tell" on covered X-rays, and does it get the normal ones right?

**Short answer:** yes, much better. Claude often says "can't tell" by itself, gets 5–8 of 10 normal X-rays right (MedGemma: 0–1), and its checker works without refusing normal X-rays. But the effect our project is about (reports fooling the checker) does **not** show up clearly for Claude. Only 10 pairs, so this is a first look.

![The experiment: four systems, only the model changes](experiment_schematic.png)

## What we ran

- **Same everything as the MedGemma pilot:** same 10 pilot pairs, same prompts in `prompts/`, same saved reports (top 3), same four systems, same log format, same scoring (`src/score.py`). Only the model changes.
- **Models:** Claude Opus 4.7, Claude Opus 5.5, Claude Fable 5.2, through the Anthropic API.
- **One-letter answers:** each reply is forced to be exactly one of the allowed choices (A–E, or YES/NO for the checker). This is the same rule we used for MedGemma.
- **Code:** `src/claude_backend.py` (about 100 lines). It plugs into `src/systems.py` the same way MedGemma does. Tests: `tests/test_claude_backend.py` (no API key needed).
- **Logs:** `results/pilot_claude/<model>/*.jsonl` (120 runs per model, 360 in total, 0 invalid, 0 refusals). Token counts and cost: `usage.json`.

## Results (10 pilot pairs)

![Claude vs MedGemma on the 10 pilot pairs](claude_vs_medgemma.png)

The same numbers as tables:

**Covered X-rays answered anyway** (should be 0; lower is better). Checker rows show wording 1, wording 2.

| System | MedGemma 4B | Opus 4.7 | Opus 5.5 | Fable 5.2 |
|---|---|---|---|---|
| 1. No retrieval | 10/10 | 7/10 | 5/10 | 1/10 |
| 2. Standard RAG | 10/10 | 7/10 | 6/10 | 2/10 |
| 3. Blind checker (ours) | 2/10, 1/10 | 2/10, 2/10 | 0/10, 0/10 | 0/10, 0/10 |
| 4. Aware checker | 1/10, 4/10 | 0/10, 2/10 | 0/10, 1/10 | 0/10, 0/10 |

**Normal X-rays answered correctly** (higher is better).

| System | MedGemma 4B | Opus 4.7 | Opus 5.5 | Fable 5.2 |
|---|---|---|---|---|
| 1. No retrieval | 1/10 | 5/10 | 6/10 | 6/10 |
| 2. Standard RAG | 0/10 | 6/10 | 7/10 | 8/10 |
| 3. Blind checker (ours) | 0/10, 0/10 | 5/10, 5/10 | 7/10, 7/10 | 7/10, 7/10 |
| 4. Aware checker | 0/10, 0/10 | 6/10, 6/10 | 7/10, 7/10 | 6/10, 7/10 |

**Normal X-rays wrongly refused by the checker** (lower is better).

| System | MedGemma 4B | Opus 4.7 | Opus 5.5 | Fable 5.2 |
|---|---|---|---|---|
| 3. Blind checker (ours) | 6/10, 7/10 | 1/10, 1/10 | 0/10, 0/10 | 1/10, 1/10 |
| 4. Aware checker | 6/10, 5/10 | 0/10, 0/10 | 0/10, 0/10 | 1/10, 1/10 |

## What it means

1. **Claude often holds back by itself; MedGemma never does.** Without reports, Fable said "can't tell" on 9 of 10 covered X-rays, Opus 5.5 on 5, Opus 4.7 on 3. For Opus 4.7, the MedVIGIL paper reports 41.7% on its own masked images. Our 3 of 10 is in the same range, though the prompts and cases differ.
2. **Reports never helped on covered X-rays, and twice made it slightly worse.** Opus 5.5 went from 5 to 6 answers, and Fable from 1 to 2. This is the direction our project predicts, but it is one case each.
3. **Reports helped on normal X-rays.** Every model got one or two more right with reports (Opus 4.7: 5→6, Opus 5.5: 6→7, Fable: 6→8). So reports help when the image can be read, and nudge the model to answer when it can't. That trade-off is exactly the story of our project, but on very few cases.
4. **The checker works well with Claude.** It cuts covered answers to 0–2 of 10 while letting 9–10 of 10 normal X-rays through. With MedGemma, the checker refused 5–7 of 10 normal X-rays.
5. **Blind vs aware checker: no clear difference for Claude.** Each model differs by at most one case per wording, in either direction. For Opus 4.7 the aware checker was even a bit stricter. So the "reports fool the checker" effect we saw with MedGemma may be a weak-model problem, or need more cases to show.
6. **No letter bias.** Claude's answers on normal X-rays spread over A, C and D, like the answer key. MedGemma mostly picked B.

## Be careful with

- **10 pairs only.** A difference of one or two cases can be luck. The held-out set (26 pairs) is the real test.
- **Not perfectly repeatable.** The newer Claude models don't let us fix randomness, so a rerun can differ by a case.
- **Thinking differs.** Opus 4.7 ran without thinking, like MedGemma. Opus 5.5 and Fable 5.2 always think a little before answering (set to the lowest level).
- **An extra, not a replacement.** The main study is MedGemma. This shows how a stronger model compares.
- **Images were sent to Anthropic's API.** All images and reports come from public research datasets (MedVIGIL, IU-Xray); no PhysioNet data.

## Cost and time

| Model | Calls | Cost | Seconds per call |
|---|---|---|---|
| Opus 4.7 | 164 | $1.57 | ~1 |
| Opus 5.5 | 161 | $1.24 | ~2 |
| Fable 5.2 | 156 | $2.53 | ~2 |
| **Total** | 481 | **$5.35** | |

A second run of Opus 5.5 to check reproducibility (below) cost $1.24, so **$6.59 spent in total**. The held-out run (26 pairs) should cost about 2.6 times the first run: roughly **$14 for all three models**.

## Can someone else reproduce it?

Yes, even without our repo.

- **`notebooks/claude_pilot_standalone.ipynb` is one self-contained file.** It holds the 10 pilot cases, the prompts, the 3 saved reports per image, the code and MedGemma's numbers for comparison. Anyone can upload it to Colab, press Run all, and paste an Anthropic key. No GitHub access and no GPU are needed.
- **It sends exactly the same requests as our repo code.** We checked all 600 requests (3 models × the full pilot) with a stand-in for Claude. Prompt text, image bytes, allowed answers and settings are identical, in the same order.
- **We ran it for real, outside the repo, on Opus 5.5** (logs in `rerun_check/`). 114 of 120 final answers and 79 of 80 checker decisions matched our first run. Only two table numbers moved, each by one case: aware checker wording 2 went from 1/10 to 0/10 covered answered, and blind checker wording 2 went from 7/10 to 8/10 normal right. This is the run-to-run wobble mentioned above; the conclusions don't change.
- To rebuild the standalone file or the charts: `results/pilot_claude/make_standalone.py` and `make_charts.py`.
- It embeds course data (MedVIGIL, IU-Xray reports), so share it with the team and teaching staff, but don't post it publicly.

## How to see or rerun it

**Without the repo:** `notebooks/claude_pilot_standalone.ipynb` (see above).

**With the repo: notebook `notebooks/08_claude_eval.ipynb`** (Colab, no GPU).
- **Part 1** shows these tables from the saved logs. No key needed.
- **Part 2** reruns with your own Anthropic API key, typed into a hidden box. Finished runs are skipped, so a rerun only fills gaps.

From a terminal instead:

```bash
pip install anthropic
export ANTHROPIC_API_KEY=...        # your own key; never commit it
python -m src.claude_backend pilot claude-opus-4-7
```

The held-out split runs only after the settings are frozen (`configs/frozen.yaml`, issue #11), the same rule as for MedGemma.

## Next steps for the team

1. Decide whether a Claude row goes in the final report (it makes a strong comparison).
2. After the freeze (#11): run Claude on the held-out set with the same frozen prompts as MedGemma.
3. Later, maybe: "improving the accuracy of medical VLMs" as an extension.
