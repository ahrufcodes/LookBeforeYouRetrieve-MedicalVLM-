"""Checks the Claude adapter with a stand-in client. No API key and no API calls.

The stand-in replies are only for testing the code paths; nothing here is a result.
"""

import json
import unittest
from types import SimpleNamespace

from PIL import Image

from src import claude_backend


class FakeClient:
    """Mimics client.messages.create: records each request, returns a fixed reply."""

    def __init__(self, reply="B", stop_reason="end_turn"):
        self.reply, self.stop_reason, self.requests = reply, stop_reason, []
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **params):
        self.requests.append(params)
        text = json.dumps({"answer": self.reply})
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
            usage=SimpleNamespace(input_tokens=1000, output_tokens=10),
        )


IMAGE = Image.new("RGB", (64, 64), "grey")


class ClaudeBackendTests(unittest.TestCase):
    def test_returns_the_answer_and_restricts_choices(self):
        client = FakeClient(reply="C")
        ask, label, usage = claude_backend.make_ask(client, "claude-opus-4-7")
        self.assertEqual(ask(IMAGE, "question", list("ABCDE")), "C")
        self.assertEqual(label, "claude-opus-4-7 (API)")
        request = client.requests[0]
        schema = request["output_config"]["format"]["schema"]
        self.assertEqual(schema["properties"]["answer"]["enum"], list("ABCDE"))
        self.assertEqual([b["type"] for b in request["messages"][0]["content"]], ["image", "text"])
        self.assertNotIn("effort", request["output_config"])  # Opus 4.7 runs without thinking
        self.assertNotIn("temperature", request)
        self.assertEqual(usage["calls"], 1)

    def test_thinking_models_use_low_effort(self):
        for model in ("claude-fable-5-2", "claude-opus-5-5"):
            client = FakeClient(reply="YES")
            ask, _, _ = claude_backend.make_ask(client, model)
            self.assertEqual(ask(IMAGE, "check", ["YES", "NO"]), "YES")
            self.assertEqual(client.requests[0]["output_config"]["effort"], "low")

    def test_refusal_is_logged_not_hidden(self):
        ask, _, usage = claude_backend.make_ask(FakeClient(stop_reason="refusal"), "claude-opus-5-5")
        self.assertEqual(ask(IMAGE, "question", list("ABCDE")), "REFUSAL")
        self.assertEqual(usage["refusals"], 1)

    def test_cost(self):
        usage = {"input_tokens": 1_000_000, "output_tokens": 100_000}
        self.assertAlmostEqual(claude_backend.cost("claude-opus-4-7", usage), 5.0 + 2.5)


if __name__ == "__main__":
    unittest.main()
