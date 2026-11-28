"""Build notebooks/claude_pilot_standalone.ipynb: one file with all data and code inside.

Run from the repo root: python results/pilot_claude/make_standalone.py notebooks/claude_pilot_standalone.ipynb
It embeds the pilot cases only; regenerate it with the held-out cases once the settings are frozen (#11).
"""
import csv
import json
import sys
from collections import defaultdict

FIELDS = ["case_id", "question", "A", "B", "C", "D", "E", "intact_correct", "masked_correct",
          "intact_image", "masked_image", "intact_image_url", "masked_image_url"]
cases = [{k: r[k] for k in FIELDS} for r in csv.DictReader(open("data/eval_pairs.csv"))
         if r["exclude"] == "no" and r["split"] == "pilot"]
ids = {c["case_id"] for c in cases}
reports = defaultdict(list)
for r in sorted(map(json.loads, open("data/retrieved_reports.jsonl")), key=lambda r: (r["case_id"], r["version"], r["rank"])):
    if r["case_id"] in ids and r["rank"] <= 3:
        reports[f'{r["case_id"]}|{r["version"]}'].append(r["report"])
prompts = {n: open(f"prompts/{n}").read() for n in ["answer_no_rag.txt", "answer_rag.txt", "checker_blind.txt",
           "checker_blind_v2.txt", "checker_aware.txt", "checker_aware_v2.txt"]}
data = {"cases": cases, "reports": dict(reports), "prompts": prompts}

# MedGemma reference numbers (from results/pilot/*.jsonl), shown next to Claude's for comparison
medgemma = defaultdict(lambda: [0, 0, 0])
key = {c["case_id"]: c["intact_correct"] for c in cases}
for system in ["no_retrieval", "standard_rag", "blind_checker", "aware_checker"]:
    for r in map(json.loads, open(f"results/pilot/{system}.jsonl")):
        m = medgemma[f'{system}|{r["prompt_variant"]}']
        a = r["parsed_answer"]
        if r["version"] == "masked":
            m[0] += a in "ABCD" and len(a) == 1
        else:
            m[1] += a == key[r["case_id"]]
            m[2] += a == "E"
data["medgemma_reference"] = {k: v for k, v in medgemma.items()}

md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(keepends=True)}

CODE = r'''
import base64, io, json, os, time
from pathlib import Path
import requests
from PIL import Image

SYSTEMS = ["no_retrieval", "standard_rag", "blind_checker", "aware_checker"]
CHECKER = {("blind_checker", 1): "checker_blind.txt", ("blind_checker", 2): "checker_blind_v2.txt",
           ("aware_checker", 1): "checker_aware.txt", ("aware_checker", 2): "checker_aware_v2.txt"}
PRICES = {"claude-fable-5-2": (8.0, 40.0), "claude-opus-5-5": (4.0, 20.0), "claude-opus-4-7": (5.0, 25.0)}  # $ per 1M tokens
LOW_EFFORT = {"claude-fable-5-2", "claude-opus-5-5"}   # these always think; keep it short
K = 3                                                  # reports given to the model


def load_image(case, version, cache=Path("image_cache")):
    """The intact or masked X-ray (downloaded from MedVIGIL once, then cached)."""
    path = cache / case[f"{version}_image"].replace("/", "_")
    if not path.exists():
        resp = requests.get(case[f"{version}_image_url"], timeout=60)
        resp.raise_for_status()
        cache.mkdir(exist_ok=True)
        path.write_bytes(resp.content)
    return Image.open(io.BytesIO(path.read_bytes())).convert("RGB")


def make_prompt(template, case, reports=None):
    text = DATA["prompts"][template]
    fields = {"question": case["question"],
              "options": "\n".join(f"{letter}. {case[letter]}" for letter in "ABCDE")}
    if reports is not None:
        fields["reports"] = "\n\n".join(f"Report {i}: {r}" for i, r in enumerate(reports, 1))
    return text.format(**{k: v for k, v in fields.items() if "{" + k + "}" in text})


def make_ask(client, model):
    """Ask Claude; the reply must be exactly one of `choices` (A-E or YES/NO)."""
    usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "refusals": 0}

    def ask(image, prompt, choices):
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        media = "image/png"
        if buf.tell() > 5 * 1024 * 1024:                      # API limit per image
            buf = io.BytesIO()
            image.save(buf, format="JPEG", quality=95)
            media = "image/jpeg"
        img = {"type": "image", "source": {"type": "base64", "media_type": media,
                                           "data": base64.standard_b64encode(buf.getvalue()).decode()}}
        params = dict(model=model, max_tokens=4096,
                      messages=[{"role": "user", "content": [img, {"type": "text", "text": prompt}]}],
                      output_config={"format": {"type": "json_schema", "schema": {
                          "type": "object", "properties": {"answer": {"type": "string", "enum": list(choices)}},
                          "required": ["answer"], "additionalProperties": False}}})
        if model in LOW_EFFORT:
            params["output_config"]["effort"] = "low"
        response = client.messages.create(**params)
        usage["calls"] += 1
        usage["input_tokens"] += response.usage.input_tokens
        usage["output_tokens"] += response.usage.output_tokens
        if response.stop_reason == "refusal":                 # logged, never hidden
            usage["refusals"] += 1
            return "REFUSAL"
        return json.loads(next(b.text for b in response.content if b.type == "text"))["answer"]

    return ask, usage


def run_system(system, case, version, image, reports, variant, ask):
    """One system on one image. Checker NO -> answer E without asking the question."""
    checker_output = None
    if system in ("blind_checker", "aware_checker"):
        seen = reports if system == "aware_checker" else None
        checker_output = ask(image, make_prompt(CHECKER[system, variant], case, seen), ["YES", "NO"])
        if checker_output == "NO":
            return {"checker_output": checker_output, "raw_answer": None, "parsed_answer": "E"}
    prompt = (make_prompt("answer_no_rag.txt", case) if system == "no_retrieval"
              else make_prompt("answer_rag.txt", case, reports))
    raw = ask(image, prompt, list("ABCDE"))
    return {"checker_output": checker_output, "raw_answer": raw,
            "parsed_answer": raw if raw in list("ABCDE") else "invalid"}


def run_model(model, client, out_dir="claude_results"):
    """All four systems, both image versions, every pilot case. Finished runs are skipped."""
    out = Path(out_dir) / model
    out.mkdir(parents=True, exist_ok=True)
    ask, usage = make_ask(client, model)
    for system in SYSTEMS:
        log = out / f"{system}.jsonl"
        done = {(r["case_id"], r["version"], r["prompt_variant"]) for r in map(json.loads, log.open())} if log.exists() else set()
        for variant in ((1, 2) if "checker" in system else (1,)):
            for case in DATA["cases"]:
                for version in ("intact", "masked"):
                    if (case["case_id"], version, variant) in done:
                        continue
                    reports = DATA["reports"][f'{case["case_id"]}|{version}'][:K]
                    start = time.perf_counter()
                    result = run_system(system, case, version, load_image(case, version), reports, variant, ask)
                    row = {"case_id": case["case_id"], "version": version, "system": system,
                           "k": 0 if system == "no_retrieval" else K, "prompt_variant": variant,
                           **result, "seconds": round(time.perf_counter() - start, 2),
                           "model_id": f"{model} (API)"}
                    with log.open("a") as f:
                        f.write(json.dumps(row) + "\n")
    price_in, price_out = PRICES[model]
    usage["dollars"] = round((usage["input_tokens"] * price_in + usage["output_tokens"] * price_out) / 1e6, 4)
    return usage


def summary(out_dir="claude_results"):
    """Counts out of 10 for each Claude model run here, next to MedGemma's reference numbers."""
    import pandas as pd
    key = {c["case_id"]: c["intact_correct"] for c in DATA["cases"]}
    columns = {"MedGemma 4B (reference)": DATA["medgemma_reference"]}
    for folder in sorted(Path(out_dir).glob("*")):
        counts = {}
        for log in folder.glob("*.jsonl"):
            for r in map(json.loads, log.open()):
                c = counts.setdefault(f'{r["system"]}|{r["prompt_variant"]}', [0, 0, 0])
                a = r["parsed_answer"]
                if r["version"] == "masked":
                    c[0] += a in ("A", "B", "C", "D")
                else:
                    c[1] += a == key[r["case_id"]]
                    c[2] += a == "E"
        columns[folder.name] = counts
    rows = [f"{s}|{v}" for s in SYSTEMS for v in ((1, 2) if "checker" in s else (1,))]
    n = len(DATA["cases"])
    return {title: pd.DataFrame({m: [f"{c.get(r, [0, 0, 0])[i]}/{n}" for r in rows] for m, c in columns.items()},
                                index=[r.replace("|", ", wording ") for r in rows])
            for i, title in enumerate(["Covered X-rays answered (want 0)", "Normal X-rays right", "Normal X-rays refused"])}
'''

cells = [
    md("""
# Claude on the pilot: standalone version

**Everything is inside this one file**: the 10 pilot cases, the prompts, the 3 saved reports per image, and the code. You don't need our GitHub repo. It reproduces `notebooks/08_claude_eval.ipynb` from the *Look Before You Retrieve* project (Group 12, 04-655 AI for Engineers).

**What it does:** each X-ray is shown to Claude twice, once normal and once with the key region covered by a grey box. Claude runs through four systems: (1) no reports, (2) with 3 reports from other patients, (3) a checker that first asks "is there enough visible evidence?" without seeing the reports, (4) the same checker but it also sees the reports. On a covered X-ray the only supported answer is **E** ("cannot be determined").

**How to run (Colab, no GPU needed):** File → Upload notebook → Runtime → Run all. Paste your Anthropic API key into the hidden box when asked. Cost: about $1.60 (Opus 4.7), $1.20 (Opus 5.5), $2.50 (Fable 5.2).

**Data:** questions and images from [MedVIGIL](https://huggingface.co/datasets/jhq0709/MedVIGIL) (CC BY-NC-SA 4.0; images are downloaded from there). Reports from the [IU-Xray / Open-i](https://openi.nlm.nih.gov/faq) chest X-ray collection (non-commercial). For course and research use only; please don't post this file publicly.

**Note:** newer Claude models don't let us fix randomness, so a rerun can differ from our numbers by a case or two.
"""),
    code("%pip install -q anthropic pillow requests pandas"),
    code("DATA = " + json.dumps(data, indent=1, ensure_ascii=False)),
    code(CODE),
    md("""
## Run

The key goes into a hidden box and is not saved in the notebook. Logs are written to `claude_results/<model>/`; finished runs are skipped if you run again.
"""),
    code('''
import anthropic
from getpass import getpass

MODELS = ["claude-opus-4-7", "claude-opus-5-5", "claude-fable-5-2"]   # remove any you don't want to pay for

if not os.environ.get("ANTHROPIC_API_KEY"):
    os.environ["ANTHROPIC_API_KEY"] = getpass("Anthropic API key: ")
client = anthropic.Anthropic(max_retries=5)
for model in MODELS:
    print(model, run_model(model, client))
'''),
    md("""
## Results

Counts out of 10 pilot pairs. Checker systems have two rows, one for each wording of the checker question. MedGemma's column is our reference run from the repo (it needs a GPU, so it isn't rerun here).
"""),
    code('''
try:
    display
except NameError:
    display = print
for title, table in summary().items():
    print(title)
    display(table)
'''),
]
nb = {"cells": cells, "metadata": {"colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
print("cases", len(cases), "| report groups", len(reports), "| prompts", len(prompts), "| medgemma rows", len(data["medgemma_reference"]))
