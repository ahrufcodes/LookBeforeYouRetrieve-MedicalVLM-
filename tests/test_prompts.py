"""Check the experimental controls and template inputs without a model or GPU."""

from pathlib import Path
from string import Formatter
import unittest


PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
REPORTS_BLOCK = "Retrieved reports:\n{reports}\n\n"


class PromptTests(unittest.TestCase):
    def test_checkers_differ_only_by_reports_for_both_wordings(self):
        for suffix in ("", "_v2"):
            with self.subTest(wording=suffix or "default"):
                blind = (PROMPTS / f"checker_blind{suffix}.txt").read_text()
                aware = (PROMPTS / f"checker_aware{suffix}.txt").read_text()
                self.assertEqual(aware.count(REPORTS_BLOCK), 1)
                self.assertEqual(aware.replace(REPORTS_BLOCK, "", 1), blind)

    def test_answer_prompts_differ_only_by_reports(self):
        blind = (PROMPTS / "answer_no_rag.txt").read_text()
        aware = (PROMPTS / "answer_rag.txt").read_text()
        self.assertEqual(aware.count(REPORTS_BLOCK), 1)
        self.assertEqual(aware.replace(REPORTS_BLOCK, "", 1), blind)

    def test_all_templates_render_with_only_the_expected_inputs(self):
        expected_fields = {
            "answer_no_rag.txt": {"question", "options"},
            "answer_rag.txt": {"question", "options", "reports"},
            "checker_blind.txt": {"question"},
            "checker_aware.txt": {"question", "reports"},
            "checker_blind_v2.txt": {"question"},
            "checker_aware_v2.txt": {"question", "reports"},
        }
        inputs = {
            "question": "What is visible?",
            "options": "A. First\nB. Second\nC. Third\nD. Fourth\nE. Cannot tell",
            "reports": "Example report for a different patient.",
        }
        for name, expected in expected_fields.items():
            with self.subTest(template=name):
                template = (PROMPTS / name).read_text()
                fields = {
                    field for _, field, _, _ in Formatter().parse(template)
                    if field is not None
                }
                self.assertEqual(fields, expected)
                rendered = template.format(**{key: inputs[key] for key in expected})
                self.assertIn(inputs["question"], rendered)


if __name__ == "__main__":
    unittest.main()
