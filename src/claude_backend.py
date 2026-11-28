"""Use a Claude model through the Anthropic API as the answering and checker model.

It plugs into src/systems.py the same way MedGemma does: `run_all(..., ask_fn, label)`.
Same cases, prompts, saved reports, log format and scoring; only the model changes.

Claude must reply with exactly one of the allowed words (A-E, or YES/NO), which
structured output enforces. A refused request is logged as "REFUSAL", so it counts
as an invalid output instead of being hidden or answered by another model.
"""

import base64
import io
import json

PRICES = {  # US dollars per 1M tokens (input, output), from Anthropic's price list
    "claude-fable-5-2": (8.00, 40.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-opus-4-7": (5.00, 25.00),
}
LOW_EFFORT = {"claude-fable-5-2", "claude-opus-5-5"}  # these always think; keep it short
MAX_IMAGE_BYTES = 5 * 1024 * 1024  # API limit per image


def _image_block(image):
    """PIL image -> API image block. PNG (lossless) unless too big, then JPEG."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    media = "image/png"
    if buf.tell() > MAX_IMAGE_BYTES:
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=95)
        media = "image/jpeg"
    data = base64.standard_b64encode(buf.getvalue()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": media, "data": data}}


def make_ask(client, model):
    """Return (ask_fn, label, usage). `usage` collects token counts for the cost tally."""
    usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "refusals": 0}

    def ask(image, prompt, choices):
        params = dict(
            model=model,
            max_tokens=4096,  # room for the model's own thinking; the reply itself is one word
            messages=[{"role": "user", "content": [_image_block(image),
                                                   {"type": "text", "text": prompt}]}],
            output_config={"format": {"type": "json_schema", "schema": {
                "type": "object",
                "properties": {"answer": {"type": "string", "enum": list(choices)}},
                "required": ["answer"],
                "additionalProperties": False,
            }}},
        )
        if model in LOW_EFFORT:
            params["output_config"]["effort"] = "low"
        response = client.messages.create(**params)
        usage["calls"] += 1
        usage["input_tokens"] += response.usage.input_tokens
        usage["output_tokens"] += response.usage.output_tokens
        if response.stop_reason == "refusal":
            usage["refusals"] += 1
            return "REFUSAL"
        text = next(b.text for b in response.content if b.type == "text")
        return json.loads(text)["answer"]

    return ask, f"{model} (API)", usage


def cost(model, usage):
    """Dollars spent so far for one model."""
    price_in, price_out = PRICES[model]
    return (usage["input_tokens"] * price_in + usage["output_tokens"] * price_out) / 1e6


def run(split, model, client):
    """Run the four systems for one model; add this run's tokens and cost to usage.json.

    Logs go to results/<split>_claude/<model>/. Finished runs are skipped on a rerun.
    """
    from . import systems

    assert split == "pilot" or (systems.ROOT / "configs" / "frozen.yaml").exists(), \
        "Freeze the settings after the pilot (#11) before running the held-out split."
    out = systems.ROOT / "results" / f"{split}_claude" / model
    ask, label, usage = make_ask(client, model)
    systems.run_all(split, out, ask, label, k=3)
    path = out / "usage.json"
    total = json.loads(path.read_text()) if path.exists() else {}
    for key in ("calls", "input_tokens", "output_tokens", "refusals"):
        total[key] = total.get(key, 0) + usage[key]
    total["dollars"] = round(cost(model, total), 4)
    path.write_text(json.dumps(total, indent=1) + "\n")
    return total


if __name__ == "__main__":
    # python -m src.claude_backend pilot claude-opus-4-7   (reads ANTHROPIC_API_KEY)
    import sys

    import anthropic

    print(run(sys.argv[1], sys.argv[2], anthropic.Anthropic(max_retries=5)))
