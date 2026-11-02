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
| 01 | `notebooks/01_build_pairs.ipynb` | Builds our list of intact/masked image pairs from MedVIGIL → `data/pairs.csv` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahrufcodes/AI-4-Eng/blob/main/notebooks/01_build_pairs.ipynb) |
| 03 | `notebooks/03_eval_split.ipynb` | Final evaluation set: 43 chest X-ray pairs, review decisions, pilot / held-out split → `data/eval_pairs.csv` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahrufcodes/AI-4-Eng/blob/main/notebooks/03_eval_split.ipynb) |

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
