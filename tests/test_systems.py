"""Checks the run logic with a stand-in for the model. No GPU or model download.

The stand-in answers are only for testing the code paths; nothing here is a result.
"""

import json
import tempfile
import unittest
from pathlib import Path

from src import systems
from src.score import score


class FakeModel:
    """Replies with fixed words and remembers every prompt it was shown."""

    def __init__(self, checker="YES", answer="B"):
        self.checker, self.answer, self.prompts = checker, answer, []

    def __call__(self, image, prompt, choices):
        self.prompts.append(prompt)
        return self.checker if choices == ["YES", "NO"] else self.answer


CASE = systems.load_cases("pilot")[0]
REPORTS = ["first report", "second report", "third report", "fourth report", "fifth report"]


class RunSystemTests(unittest.TestCase):
    def run_one(self, system, model, k=3, variant=1):
        return systems.run_system(system, CASE, "masked", None, REPORTS, k, variant, model)

    def test_no_retrieval_never_sees_reports(self):
        model = FakeModel()
        result = self.run_one("no_retrieval", model, k=0)
        self.assertEqual(result, {"checker_output": None, "raw_answer": "B", "parsed_answer": "B"})
        self.assertNotIn("report", model.prompts[0].lower())

    def test_standard_rag_gets_exactly_the_top_k_reports(self):
        model = FakeModel()
        self.run_one("standard_rag", model, k=3)
        self.assertIn("third report", model.prompts[0])
        self.assertNotIn("fourth report", model.prompts[0])

    def test_blind_checker_sees_no_reports_but_answer_step_does(self):
        model = FakeModel(checker="YES")
        self.run_one("blind_checker", model)
        self.assertNotIn("first report", model.prompts[0])   # the check
        self.assertIn("first report", model.prompts[1])      # the answer

    def test_aware_checker_sees_reports(self):
        model = FakeModel(checker="YES")
        self.run_one("aware_checker", model)
        self.assertIn("first report", model.prompts[0])

    def test_checker_no_means_abstain_without_asking_for_an_answer(self):
        model = FakeModel(checker="NO")
        result = self.run_one("blind_checker", model)
        self.assertEqual(result["parsed_answer"], "E")
        self.assertEqual(len(model.prompts), 1)

    def test_second_wording_uses_the_v2_template(self):
        a, b = FakeModel(), FakeModel()
        self.run_one("blind_checker", a, variant=1)
        self.run_one("blind_checker", b, variant=2)
        self.assertNotEqual(a.prompts[0], b.prompts[0])


class RunAllTests(unittest.TestCase):
    def test_logs_are_complete_scoreable_and_resumable(self):
        systems.load_image = lambda case, version: None      # no downloads in tests
        with tempfile.TemporaryDirectory() as tmp:
            systems.run_all("pilot", tmp, FakeModel(), "test-model")
            logs = sorted(Path(tmp).glob("*.jsonl"))
            lines = {p.stem: len(p.read_text().splitlines()) for p in logs}
            # 10 pilot pairs x 2 images; checker systems run both wordings
            self.assertEqual(lines, {"no_retrieval": 20, "standard_rag": 20,
                                     "blind_checker": 40, "aware_checker": 40})
            table = score(logs)                              # the team's scorer accepts them
            self.assertEqual(len(table), 6)
            self.assertTrue((table.n_missing_runs == 0).all())

            again = FakeModel()
            systems.run_all("pilot", tmp, again, "test-model")   # rerun: nothing left to do
            self.assertEqual(again.prompts, [])
            first = json.loads(logs[0].read_text().splitlines()[0])
            self.assertEqual(set(first), {"case_id", "version", "system", "k", "prompt_variant",
                                          "checker_output", "raw_answer", "parsed_answer",
                                          "seconds", "model_id"})


if __name__ == "__main__":
    unittest.main()
