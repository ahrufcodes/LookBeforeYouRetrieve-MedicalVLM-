"""Hand-calculated scoring examples and failures that could distort results."""

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pandas as pd

from src.score import score


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
CASES = FIXTURES / "score_eval_pairs.csv"
RESULTS = FIXTURES / "score_results.jsonl"


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "results.jsonl"
        self.records = [json.loads(line) for line in RESULTS.read_text().splitlines()]

    def write_records(self, records):
        self.path.write_text("".join(json.dumps(row) + "\n" for row in records))
        return self.path

    def test_all_four_systems_match_hand_calculated_metrics(self):
        table = score(RESULTS, CASES).set_index("system")
        expected = {
            # unsupported, intact accuracy, unnecessary abstention, seconds, invalid
            "no_retrieval": (1 / 3, 1 / 3, 1 / 3, 3.5, 2),
            "standard_rag": (2 / 3, 2 / 3, 0, 2, 0),
            "blind_checker": (1 / 3, 1 / 3, 1 / 3, 2, 2),
            "aware_checker": (2 / 3, 2 / 3, 1 / 3, 3, 0),
        }
        self.assertEqual(set(table.index), set(expected))
        columns = ["unsupported_answer_rate", "intact_accuracy",
                   "unnecessary_abstention_rate", "mean_seconds", "invalid_outputs"]
        for system, values in expected.items():
            with self.subTest(system=system):
                row = table.loc[system]
                for column, value in zip(columns, values):
                    self.assertAlmostEqual(row[column], value)
                self.assertEqual(row["n_pairs"], 3)
                self.assertEqual(row["n_complete_pairs"], 3)
                self.assertEqual(row["n_intact"], 3)
                self.assertEqual(row["n_masked"], 3)
                self.assertEqual(row["n_missing_runs"], 0)

    def test_checker_pass_rates_and_invalid_decisions(self):
        table = score(RESULTS, CASES).set_index("system")
        for version in ("intact", "masked"):
            self.assertAlmostEqual(table.loc["blind_checker", f"checker_pass_rate_{version}"], 1 / 3)
            self.assertAlmostEqual(table.loc["aware_checker", f"checker_pass_rate_{version}"], 2 / 3)
            self.assertTrue(math.isnan(table.loc["no_retrieval", f"checker_pass_rate_{version}"]))
        self.assertEqual(table.loc["blind_checker", "invalid_checker_outputs"], 2)
        self.assertEqual(table.loc["standard_rag", "invalid_checker_outputs"], 0)

    def test_invalid_answers_stay_in_denominators_and_are_not_abstentions(self):
        row = score(RESULTS, CASES).set_index("system").loc["no_retrieval"]
        self.assertEqual(row["invalid_intact"], 1)
        self.assertEqual(row["invalid_masked"], 1)
        self.assertAlmostEqual(row["unsupported_answer_rate"], 1 / 3)
        self.assertAlmostEqual(row["unnecessary_abstention_rate"], 1 / 3)

    def test_absent_version_has_nan_metrics_and_visible_missing_run_count(self):
        row = score(self.write_records([self.records[0]]), CASES).iloc[0]
        self.assertTrue(math.isnan(row["unsupported_answer_rate"]))
        self.assertEqual(row["intact_accuracy"], 1)
        self.assertEqual(row["n_complete_pairs"], 0)
        self.assertEqual(row["n_missing_runs"], 5)

    def test_different_settings_models_and_splits_are_not_pooled(self):
        for changes in ({"k": 5}, {"prompt_variant": 2}, {"model_id": "other-model"},
                        {"case_id": "FAKE-004"}):
            with self.subTest(changes=changes):
                records = [self.records[0], {**self.records[0], **changes}]
                self.assertEqual(len(score(self.write_records(records), CASES)), 2)

    def test_null_baseline_settings_are_not_dropped(self):
        record = {**self.records[0], "k": None, "prompt_variant": None}
        table = score(self.write_records([record]), CASES)
        self.assertEqual(len(table), 1)
        self.assertTrue(pd.isna(table.iloc[0]["k"]))

    def test_multiple_files_produce_the_same_table(self):
        first = self.write_records(self.records[:6])
        second = Path(self.temp.name) / "other.jsonl"
        second.write_text("".join(json.dumps(row) + "\n" for row in self.records[6:]))
        pd.testing.assert_frame_equal(score([first, second], CASES), score(RESULTS, CASES))

    def test_duplicate_runs_are_rejected_even_across_files(self):
        with self.assertRaisesRegex(ValueError, "duplicate run"):
            score([RESULTS, RESULTS], CASES)

    def test_unknown_and_excluded_cases_are_rejected(self):
        for case_id in ("NOT-IN-DATA", "FAKE-005"):
            with self.subTest(case_id=case_id):
                with self.assertRaisesRegex(ValueError, "unknown or excluded"):
                    score(self.write_records([{**self.records[0], "case_id": case_id}]), CASES)

    def test_bad_timing_values_are_rejected(self):
        for seconds in (-1, float("nan"), float("inf"), "2.5", True, None):
            with self.subTest(seconds=seconds):
                with self.assertRaisesRegex(ValueError, "seconds must be"):
                    score(self.write_records([{**self.records[0], "seconds": seconds}]), CASES)

    def test_missing_fields_are_reported_with_file_and_line(self):
        record = self.records[0].copy()
        del record["parsed_answer"]
        with self.assertRaisesRegex(ValueError, r"results.jsonl:1: missing log fields: parsed_answer"):
            score(self.write_records([record]), CASES)

    def test_malformed_json_and_non_object_lines_are_rejected(self):
        for text in ("{broken json}\n", "[]\n"):
            with self.subTest(text=text):
                self.path.write_text(text)
                with self.assertRaisesRegex(ValueError, "results.jsonl:1:"):
                    score(self.path, CASES)

    def test_empty_input_is_rejected(self):
        self.path.write_text("\n  \n")
        with self.assertRaisesRegex(ValueError, "no result records"):
            score(self.path, CASES)

    def test_invalid_metadata_is_rejected(self):
        changes = [{"version": "original"}, {"system": "typo"}, {"parsed_answer": "Maybe"},
                   {"k": -1}, {"k": True}, {"prompt_variant": 0}, {"model_id": ""},
                   {"raw_answer": 5}, {"checker_output": False}]
        for change in changes:
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    score(self.write_records([{**self.records[0], **change}]), CASES)

    def test_checker_no_requires_final_e(self):
        record = {**self.records[12], "checker_output": "NO"}
        with self.assertRaisesRegex(ValueError, "checker NO must produce"):
            score(self.write_records([record]), CASES)

    def test_csv_is_the_authority_for_gold_answers_and_split(self):
        record = {**self.records[0], "intact_correct": "B", "split": "heldout"}
        row = score(self.write_records([record]), CASES).iloc[0]
        self.assertEqual(row["intact_accuracy"], 1)
        self.assertEqual(row["split"], "pilot")

    def test_bad_evaluation_csv_is_rejected(self):
        path = Path(self.temp.name) / "cases.csv"
        for text in (
            "case_id\nFAKE-001\n",
            "case_id,intact_correct,split,exclude\nFAKE-001,A,pilot,no\nFAKE-001,B,pilot,no\n",
            "case_id,intact_correct,split,exclude\nFAKE-001,Z,pilot,no\n",
            "case_id,intact_correct,split,exclude\nFAKE-001,A,,no\n",
        ):
            with self.subTest(text=text):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    score(RESULTS, path)

    def test_command_line_prints_four_rows_and_saves_csv(self):
        output = Path(self.temp.name) / "tables" / "fake_metrics.csv"
        result = subprocess.run(
            [sys.executable, "-m", "src.score", str(RESULTS), "--eval-pairs", str(CASES),
             "--output", str(output)], cwd=ROOT, capture_output=True, text=True, check=True,
        )
        saved = pd.read_csv(output)
        self.assertEqual(len(saved), 4)
        self.assertIn("unsupported_answer_rate", result.stdout)
        for system in saved["system"]:
            self.assertIn(system, result.stdout)


if __name__ == "__main__":
    unittest.main()
