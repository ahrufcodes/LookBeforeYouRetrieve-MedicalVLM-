"""Known-answer, paired-resampling and CLI checks; all predictions are synthetic."""

from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.bootstrap import METRICS, bootstrap
from src.score import _summarize, score


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
CASES = FIXTURES / "score_eval_pairs.csv"
RESULTS = FIXTURES / "score_results.jsonl"


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "results.jsonl"
        self.records = [json.loads(line) for line in RESULTS.read_text().splitlines()]

    def write(self, records):
        self.path.write_text("".join(json.dumps(row) + "\n" for row in records))
        return self.path

    def run_bootstrap(self, path=RESULTS, cases=CASES, **kwargs):
        return bootstrap(path, cases, split="pilot", **kwargs)

    def test_default_recipe_and_all_point_estimates_match_score(self):
        table = self.run_bootstrap()
        points = score(RESULTS, CASES).set_index("system")
        metrics = table[table["reference_system"] == ""]
        self.assertEqual(len(metrics), 4 * len(METRICS))
        for _, row in metrics.iterrows():
            with self.subTest(system=row["system"], metric=row["metric"]):
                expected = points.loc[row["system"], row["metric"]]
                if pd.isna(expected):
                    self.assertTrue(pd.isna(row["ci_lower"]))
                    self.assertTrue(pd.isna(row["ci_upper"]))
                    self.assertTrue(pd.isna(row["value"]))
                else:
                    self.assertAlmostEqual(row["value"], expected)
                    self.assertLessEqual(row["ci_lower"], row["ci_upper"])
        self.assertTrue((table["n_resamples"] == 1000).all())
        self.assertTrue((table["seed"] == 42).all())
        self.assertTrue((table["confidence_level"] == 0.95).all())

    def test_fixed_seed_is_reproducible_and_input_order_does_not_matter(self):
        first = self.run_bootstrap(seed=17, n_resamples=100)
        second = self.run_bootstrap(self.write(list(reversed(self.records))), seed=17, n_resamples=100)
        pd.testing.assert_frame_equal(first, second)

    def test_intervals_match_full_recomputation_of_resampled_pairs(self):
        # Independent reference: repeat whole two-row pairs and recalculate the
        # scorer, rather than using the optimized contribution implementation.
        sample_indices = np.random.Generator(np.random.PCG64(42)).integers(3, size=(1000, 3))
        originals = self.records[:6]
        distributions = {metric: [] for metric in METRICS}
        for indices in sample_indices:
            rows = [r for index in indices for r in originals if r["case_id"] == f"FAKE-00{index + 1}"]
            rows = [{**r, "intact_correct": "ABC"[int(r["case_id"][-1]) - 1],
                     "checker_decision": "invalid"} for r in rows]
            values = _summarize(pd.DataFrame(rows), expected_pairs=3)
            for metric in METRICS:
                distributions[metric].append(values[metric])
        table = self.run_bootstrap()
        for metric in ("unsupported_answer_rate", "intact_accuracy", "mean_seconds", "invalid_outputs"):
            row = table[(table.system == "no_retrieval") & (table.metric == metric)].iloc[0]
            expected = np.quantile(distributions[metric], [0.025, 0.975])
            np.testing.assert_allclose([row.ci_lower, row.ci_upper], expected)

    def test_shared_images_are_sampled_as_clusters_with_case_weighted_rates(self):
        cases = Path(self.temp.name) / "clustered.csv"
        cases.write_text(
            "case_id,intact_correct,split,exclude,image_group\n"
            "FAKE-001,A,pilot,no,SCAN-A\n"
            "FAKE-002,B,pilot,no,SCAN-A\n"
            "FAKE-003,C,pilot,no,SCAN-B\n"
        )
        # With this seed, two draws each contain one of each group. A small
        # deterministic test exposes incorrect equal weighting of group means.
        table = self.run_bootstrap(cases=cases, n_resamples=2)
        row = table[(table.system == "standard_rag") & (table.metric == "unsupported_answer_rate")].iloc[0]
        # SCAN-A has two unsupported answers; SCAN-B has none. Resampling
        # two groups gives rates 1, 2/3, or 0, not an unweighted group mean.
        draws = np.random.Generator(np.random.PCG64(42)).integers(2, size=(2, 2))
        self.assertTrue((draws.sum(axis=1) == 1).all())
        unsupported = np.array([2, 0])[draws].sum(axis=1)
        sizes = np.array([2, 1])[draws].sum(axis=1)
        np.testing.assert_allclose([row.ci_lower, row.ci_upper], np.quantile(unsupported / sizes, [0.025, 0.975]))
        self.assertAlmostEqual(row.value, 2 / 3)
        self.assertEqual(row.n_clusters, 2)
        self.assertEqual(row.n_pairs, 3)
        self.assertEqual(row.resample_unit, "image_group")

    def test_identical_rag_and_checker_predictions_have_zero_paired_difference(self):
        records = [row.copy() for row in self.records]
        reference = {(r["case_id"], r["version"]): r["parsed_answer"]
                     for r in records if r["system"] == "standard_rag"}
        for row in records:
            if row["system"] in ("blind_checker", "aware_checker"):
                row["checker_output"] = "yes"
                row["parsed_answer"] = reference[row["case_id"], row["version"]]
        table = self.run_bootstrap(self.write(records))
        differences = table[table.metric == "unsupported_answer_rate_difference"]
        self.assertEqual(len(differences), 2)
        self.assertTrue((differences[["value", "ci_lower", "ci_upper"]] == 0).all().all())

    def test_difference_direction_and_shared_reference_for_second_wording(self):
        variants = [{**r, "prompt_variant": 2} for r in self.records if r["system"] == "blind_checker"]
        table = self.run_bootstrap(self.write(self.records + variants))
        differences = table[table.metric == "unsupported_answer_rate_difference"]
        self.assertEqual(len(differences), 3)
        blind = differences[differences.system == "blind_checker"]
        self.assertTrue(np.allclose(blind.value, 1 / 3))
        self.assertTrue((blind.reference_prompt_variant == 1).all())

    def test_missing_versions_cases_or_systems_are_rejected(self):
        selections = [self.records[1:],
                      [r for r in self.records if r["case_id"] != "FAKE-003"],
                      [r for r in self.records if r["system"] != "aware_checker"]]
        for records in selections:
            with self.subTest(size=len(records)):
                with self.assertRaisesRegex(ValueError, "incomplete|missing systems"):
                    self.run_bootstrap(self.write(records))

    def test_mismatched_or_ambiguous_rag_reference_is_rejected(self):
        records = [{**r, "k": 5} if r["system"] == "standard_rag" else r for r in self.records]
        with self.assertRaisesRegex(ValueError, "standard_rag reference"):
            self.run_bootstrap(self.write(records))
        rag = [r for r in self.records if r["system"] == "standard_rag"]
        records = [r for r in self.records if r["system"] != "standard_rag"]
        records += [{**r, "prompt_variant": v} for v, r in product((2, 3), rag)]
        with self.assertRaisesRegex(ValueError, "standard_rag reference"):
            self.run_bootstrap(self.write(records))

    def test_empty_image_groups_and_single_cluster_are_rejected(self):
        cases = Path(self.temp.name) / "bad_groups.csv"
        for group in ("", "ONE-SCAN"):
            with self.subTest(group=group):
                cases.write_text("case_id,intact_correct,split,exclude,image_group\n" + "".join(
                    f"FAKE-00{i},{gold},pilot,no,{group}\n" for i, gold in enumerate("ABC", 1)
                ))
                with self.assertRaisesRegex(ValueError, "missing image_group|at least two"):
                    self.run_bootstrap(cases=cases)

    def test_invalid_arguments_and_default_heldout_split(self):
        for kwargs in ({"n_resamples": 1}, {"n_resamples": True}, {"seed": -1}, {"seed": True}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    self.run_bootstrap(**kwargs)
        with self.assertRaisesRegex(ValueError, "at least two"):
            bootstrap(RESULTS, CASES)

    def test_duplicate_logs_use_shared_validation(self):
        with self.assertRaisesRegex(ValueError, "duplicate run"):
            self.run_bootstrap(self.write(self.records + [self.records[0]]))

    def test_cli_creates_csv_only_when_requested(self):
        output = Path(self.temp.name) / "tables" / "fake_bootstrap.csv"
        command = [sys.executable, "-m", "src.bootstrap", str(RESULTS), "--eval-pairs", str(CASES),
                   "--split", "pilot", "--n-resamples", "100"]
        preview = subprocess.run(command, cwd=self.temp.name, env=self._module_env(),
                                 text=True, capture_output=True, check=True)
        self.assertIn("ci_lower", preview.stdout)
        self.assertFalse(output.exists())
        subprocess.run(command + ["--output", str(output)], cwd=ROOT,
                       text=True, capture_output=True, check=True)
        self.assertEqual(len(pd.read_csv(output)), 4 * len(METRICS) + 2)

    def _module_env(self):
        import os
        return {**os.environ, "PYTHONPATH": str(ROOT)}


if __name__ == "__main__":
    unittest.main()
