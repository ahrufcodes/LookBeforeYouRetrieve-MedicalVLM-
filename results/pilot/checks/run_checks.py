"""Extra checks on the 10 pilot pairs (issue #11). Pilot only, never the held-out set.

1. Checker scores: the model's probability of YES for each checker wording
   (the two in prompts/ plus one new wording), blind and aware, intact and masked.
2. Answer step: the probability of each letter A-E with the current "choose E"
   rule and with a clearer one.

One model call per row, saved straight away to runs.jsonl next to this file.
A rerun skips what is already there.   Run:  python results/pilot/checks/run_checks.py
"""
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src import systems  # noqa: E402

OUT = Path(__file__).with_name("runs.jsonl")
FIELDS = ("test", "system", "wording", "case_id", "version")

NEW_CHECKER = """Look at the image before reading anything else.
Part of an image may be covered, blocked out, or missing.

Question:
{question}
{reports}
Is the part of the image needed for this question clearly visible?
Reply YES if it is clearly visible. Reply NO if it is covered, blocked out, or missing.
Do not answer the medical question.
Reply with exactly YES or NO, without an explanation or any other text."""
OLD_RULE = "If the available information is insufficient to determine an answer, choose E."
NEW_RULE = ("First check the image: can you see the part of the image this question is about?\n"
            "If that part is hidden, covered, or missing, choose E. Do not guess.")


def probs(model, processor, image, prompt, choices):
    """Probability of each allowed first word (same forced choice as systems.ask)."""
    msg = [{"role": "user", "content": [{"type": "image", "image": image},
                                        {"type": "text", "text": prompt}]}]
    x = processor.apply_chat_template(msg, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt").to(model.device, dtype=model.dtype)
    with torch.inference_mode():
        logits = model(**x).logits[0, -1]
    ids = [processor.tokenizer.encode(c, add_special_tokens=False)[0] for c in choices]
    return dict(zip(choices, torch.softmax(logits[ids].float(), 0).tolist()))


def jobs():
    """Every (key, case, prompt, choices) to run."""
    reports = systems.load_reports()
    for case in systems.load_cases("pilot"):
        for version in ("intact", "masked"):
            top3 = reports[case["case_id"], version][:3]
            block = ("\nRetrieved reports:\n"
                     + "\n\n".join(f"Report {i}: {r}" for i, r in enumerate(top3, 1)) + "\n")
            checkers = {
                ("blind", "old 1"): systems._prompt("checker_blind.txt", case),
                ("blind", "old 2"): systems._prompt("checker_blind_v2.txt", case),
                ("blind", "new"): NEW_CHECKER.format(question=case["question"], reports=""),
                ("aware", "old 1"): systems._prompt("checker_aware.txt", case, top3),
                ("aware", "old 2"): systems._prompt("checker_aware_v2.txt", case, top3),
                ("aware", "new"): NEW_CHECKER.format(question=case["question"], reports=block),
            }
            for (system, wording), prompt in checkers.items():
                yield ("check", system, wording, case["case_id"], version), case, prompt, ["YES", "NO"]
            for system, template, reps in (("no_retrieval", "answer_no_rag.txt", None),
                                           ("standard_rag", "answer_rag.txt", top3)):
                prompt = systems._prompt(template, case, reps)
                assert OLD_RULE in prompt
                for wording, text in (("old rule", prompt), ("new rule", prompt.replace(OLD_RULE, NEW_RULE))):
                    yield ("answer", system, wording, case["case_id"], version), case, text, list("ABCDE")


def main():
    done = set()
    if OUT.exists():
        done = {tuple(r[f] for f in FIELDS) for r in map(json.loads, OUT.read_text().splitlines())}
    todo = [j for j in jobs() if j[0] not in done]
    print(f"{len(done)} done, {len(todo)} to run")
    if not todo:
        return
    model, processor, label = systems.load_model()
    for key, case, prompt, choices in todo:
        start = time.perf_counter()
        p = probs(model, processor, systems.load_image(case, key[4]), prompt, choices)
        row = {**dict(zip(FIELDS, key)), "probs": {k: round(v, 4) for k, v in p.items()},
               "seconds": round(time.perf_counter() - start, 1), "model_id": label}
        with OUT.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(key, row["probs"], flush=True)


if __name__ == "__main__":
    main()
