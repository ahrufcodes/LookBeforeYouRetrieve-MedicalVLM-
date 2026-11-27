"""Run the four systems on our test cases (issues #9, #11, #12).

One model call = one forced choice: the model may only reply with one of the
allowed words (A-E for answers, YES/NO for the checker), so nothing comes back
"invalid". Each finished run is appended to a JSONL log in the format that
src/score.py reads, and runs already in the log are skipped, so a crashed or
disconnected session can simply be started again.
"""

import io
import json
import time
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

from .parse import parse_answer, parse_checker

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "google/medgemma-1.5-4b-it"
SYSTEMS = ["no_retrieval", "standard_rag", "blind_checker", "aware_checker"]
CHECKER_TEMPLATES = {  # (system, prompt_variant) -> template file
    ("blind_checker", 1): "checker_blind.txt", ("blind_checker", 2): "checker_blind_v2.txt",
    ("aware_checker", 1): "checker_aware.txt", ("aware_checker", 2): "checker_aware_v2.txt",
}


def load_model(model_id=MODEL_ID, revision=None, device=None):
    """Load a checkpoint revision. CPU: bfloat16; CUDA: 4-bit.

    The same revision is passed to the processor and model loaders. An explicit
    device keeps the selected setup fixed; None preserves automatic selection.
    Returns (model, processor, label), with the label recorded as model_id.
    """
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    if device not in (None, "cpu", "cuda"):
        raise ValueError("device must be None, 'cpu', or 'cuda'")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    if device == "cuda":
        quant = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float32,
        )
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, revision=revision, quantization_config=quant,
            torch_dtype=torch.float32, device_map={"": 0},
        )
        label = f"{model_id} (4-bit, GPU)"
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, revision=revision,
            torch_dtype=torch.bfloat16, device_map="cpu",
        )
        label = f"{model_id} (bfloat16, CPU)"
    return model.eval(), processor, label


def ask(model, processor, image, prompt, choices):
    """Show the model one image and one prompt; return which of `choices` it picks."""
    import torch

    first_token = {processor.tokenizer.encode(c, add_special_tokens=False)[0]: c for c in choices}
    assert len(first_token) == len(choices), "choices must start with different tokens"
    messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                             {"type": "text", "text": prompt}]}]
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
    ).to(model.device, dtype=model.dtype)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=1, do_sample=False, num_beams=1,
                             prefix_allowed_tokens_fn=lambda *_: list(first_token))
    return first_token[int(out[0, -1])]


def load_cases(split):
    """The kept cases of one split ("pilot" or "heldout") from data/eval_pairs.csv."""
    cases = pd.read_csv(ROOT / "data" / "eval_pairs.csv", dtype=str, keep_default_na=False)
    return cases[(cases.exclude == "no") & (cases.split == split)].to_dict("records")


def load_reports():
    """The saved reports (#7) as {(case_id, version): [report texts, closest first]}."""
    rows = pd.read_json(ROOT / "data" / "retrieved_reports.jsonl", lines=True)
    rows = rows.sort_values(["case_id", "version", "rank"])
    return rows.groupby(["case_id", "version"]).report.apply(list).to_dict()


def load_image(case, version):
    """The intact or masked X-ray of a case (downloaded once, then kept in image_cache/)."""
    path = ROOT / "image_cache" / case[f"{version}_image"].replace("/", "_")
    if not path.exists():
        resp = requests.get(case[f"{version}_image_url"], timeout=60)
        resp.raise_for_status()
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(resp.content)
    return Image.open(io.BytesIO(path.read_bytes())).convert("RGB")


def _prompt(template, case, reports=None):
    text = (ROOT / "prompts" / template).read_text()
    fields = {"question": case["question"],
              "options": "\n".join(f"{letter}. {case[letter]}" for letter in "ABCDE")}
    if reports is not None:
        fields["reports"] = "\n\n".join(f"Report {i}: {r}" for i, r in enumerate(reports, 1))
    return text.format(**{k: v for k, v in fields.items() if "{" + k + "}" in text})


def run_system(system, case, version, image, reports, k, prompt_variant, ask_fn):
    """Run one system on one image. `ask_fn(image, prompt, choices)` calls the model.

    Returns the log fields this run decides: checker_output, raw_answer, parsed_answer.
    """
    top_k = reports[:k]
    checker_output = None
    if system in ("blind_checker", "aware_checker"):
        template = CHECKER_TEMPLATES[system, prompt_variant]
        seen_by_checker = top_k if system == "aware_checker" else None
        checker_output = ask_fn(image, _prompt(template, case, seen_by_checker), ["YES", "NO"])
        if parse_checker(checker_output) == "no":        # not enough evidence: abstain
            return {"checker_output": checker_output, "raw_answer": None, "parsed_answer": "E"}
    if system == "no_retrieval":
        prompt = _prompt("answer_no_rag.txt", case)
    else:
        prompt = _prompt("answer_rag.txt", case, top_k)
    raw = ask_fn(image, prompt, list("ABCDE"))
    return {"checker_output": checker_output, "raw_answer": raw, "parsed_answer": parse_answer(raw)}


def run_all(split, out_dir, ask_fn, model_label, k=3,
            prompt_variants=(1, 2), *, systems_to_run=None):
    """Run selected systems on every case of a split, both image versions.

    Defaults to all four systems. Writes one log per system in `out_dir`;
    finished runs are skipped on a rerun with the same run keys.
    """
    selected = tuple(SYSTEMS if systems_to_run is None else systems_to_run)
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("Select one or more distinct systems.")
    if any(name not in SYSTEMS for name in selected):
        raise ValueError(f"Unknown system selection: {selected}")
    if split not in ("pilot", "heldout"):
        raise ValueError("split must be pilot or heldout")

    cases, reports = load_cases(split), load_reports()
    if not cases:
        raise ValueError(f"No included cases found for {split}.")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for system in selected:
        is_checker = system in ("blind_checker", "aware_checker")
        used_k = 0 if system == "no_retrieval" else k
        log = out_dir / f"{system}.jsonl"
        done = set()
        if log.exists():
            done = {(r["case_id"], r["version"], r["k"], r["prompt_variant"], r["model_id"])
                    for r in map(json.loads, log.read_text().splitlines()) if r}
        for variant in (prompt_variants if is_checker else (1,)):
            for case in cases:
                for version in ("intact", "masked"):
                    if (case["case_id"], version, used_k, variant, model_label) in done:
                        continue
                    start = time.perf_counter()
                    result = run_system(system, case, version, load_image(case, version),
                                        reports[case["case_id"], version], used_k, variant, ask_fn)
                    record = {"case_id": case["case_id"], "version": version, "system": system,
                              "k": used_k, "prompt_variant": variant, **result,
                              "seconds": round(time.perf_counter() - start, 2),
                              "model_id": model_label}
                    with log.open("a") as f:
                        f.write(json.dumps(record) + "\n")
        print(f"{system}: done -> {log}")
