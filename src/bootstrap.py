"""Paired, image-group bootstrap confidence intervals for issue #13.

Uses the score.py definitions and validation. Resample whole image groups when
the evaluation CSV supplies image_group; otherwise resample whole case pairs.
No model calls are made. No results file is created unless --output is supplied.
"""

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Sequence, Union

import numpy as np
import pandas as pd

from .score import (
    CHECKERS, DEFAULT_CASES, GROUP_COLUMNS, SYSTEMS, PathLike,
    _load_cases, _read_logs, _summarize,
)


METRICS = (
    "unsupported_answer_rate", "intact_accuracy", "unnecessary_abstention_rate",
    "checker_pass_rate_intact", "checker_pass_rate_masked", "mean_seconds",
    "invalid_outputs", "invalid_intact", "invalid_masked", "invalid_checker_outputs",
)
COUNT_METRICS = {
    "invalid_outputs", "invalid_intact", "invalid_masked", "invalid_checker_outputs",
}


def _prepare(records: list, cases: dict, split: str) -> tuple:
    selected = {cid: row for cid, row in cases.items() if row["split"] == split}
    if not selected:
        raise ValueError(f"no included evaluation cases in split {split!r}")
    unit = "image_group" if "image_group" in next(iter(selected.values())) else "case_id"
    clusters = defaultdict(list)
    for cid, row in sorted(selected.items()):
        cluster = row[unit]
        if not cluster or not cluster.strip():
            raise ValueError(f"missing {unit} for {cid}")
        clusters[cluster].append(cid)
    if len(clusters) < 2:
        raise ValueError("bootstrap requires at least two independent image groups/pairs")

    grouped = defaultdict(list)
    for record in records:
        if record["split"] == split:
            key = tuple(record[field] for field in GROUP_COLUMNS)
            grouped[key].append(record)
    if not grouped:
        raise ValueError(f"no results for split {split!r}")
    for model in {key[3] for key in grouped}:
        present = {key[0] for key in grouped if key[3] == model}
        if present != SYSTEMS:
            raise ValueError(f"model {model!r}: missing systems {sorted(SYSTEMS - present)}")
    for key, group in grouped.items():
        observed = {(r["case_id"], r["version"]) for r in group}
        expected = {(cid, version) for cid in selected for version in ("intact", "masked")}
        missing = expected - observed
        if missing:
            raise ValueError(f"incomplete results for {key}: {len(missing)} image runs missing")
    return grouped, dict(sorted(clusters.items())), unit


def _distribution(group: list, clusters: dict, draws: np.ndarray) -> tuple:
    frame = pd.DataFrame(group)
    by_case = {
        cid: _summarize(pair, expected_pairs=1)
        for cid, pair in frame.groupby("case_id")
    }
    # Sum case contributions within each image group. Weight by the number of
    # resampled cases, not the number of groups, to preserve score.py's metrics.
    totals = np.array([
        [sum(by_case[cid][metric] for cid in members) for metric in METRICS]
        for members in clusters.values()
    ], dtype=float)
    sizes = np.array([len(members) for members in clusters.values()])
    sampled = totals[draws].sum(axis=1)
    denominator = sizes[draws].sum(axis=1)
    distribution = sampled / denominator[:, None]
    for index, metric in enumerate(METRICS):
        if metric in COUNT_METRICS:
            distribution[:, index] = sampled[:, index]
    return _summarize(frame, expected_pairs=len(by_case)), distribution


def _interval(values: np.ndarray) -> tuple:
    if np.isnan(values).all():
        return float("nan"), float("nan")
    lower, upper = np.quantile(values, [0.025, 0.975])
    return float(lower), float(upper)


def _reference(checker_key: tuple, grouped: dict) -> tuple:
    _, k, variant, model, split = checker_key
    candidates = [key for key in grouped
                  if key[0] == "standard_rag" and key[1] == k
                  and key[3] == model and key[4] == split]
    exact = [key for key in candidates if key[2] == variant]
    if exact:
        return exact[0]
    # A single RAG reference may be shared by both checker wordings; RAG has
    # no checker prompt. Record the actual reference variant in the output.
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(f"no unambiguous standard_rag reference for {checker_key}")


def bootstrap(
    results_jsonl: Union[PathLike, Sequence[PathLike]],
    eval_pairs_csv: PathLike = DEFAULT_CASES,
    *,
    split: str = "heldout",
    n_resamples: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Return long-form metric estimates and 95% percentile intervals.

    Require complete results for every included pair in the selected split and
    all four systems for each model. Share resampling indices across systems and
    configurations. Differences are standard RAG minus checker UAR, so positive
    values indicate fewer unsupported answers with the checker. A zero-width
    interval reflects no variation in these samples, not certainty in deployment.
    """
    if split not in ("pilot", "heldout"):
        raise ValueError("split must be pilot or heldout")
    if type(n_resamples) is not int or n_resamples < 2:
        raise ValueError("n_resamples must be an integer >= 2")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    cases = _load_cases(eval_pairs_csv)
    paths = [results_jsonl] if isinstance(results_jsonl, (str, Path)) else list(results_jsonl)
    records = _read_logs(paths, cases)
    grouped, clusters, unit = _prepare(records, cases, split)
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = rng.integers(len(clusters), size=(n_resamples, len(clusters)))
    computed = {key: _distribution(group, clusters, draws) for key, group in grouped.items()}
    metadata = {
        "n_pairs": sum(len(members) for members in clusters.values()),
        "n_clusters": len(clusters), "resample_unit": unit,
        "n_resamples": n_resamples, "seed": seed,
        "confidence_level": 0.95, "method": "percentile",
    }
    rows = []
    for key, (point, distribution) in computed.items():
        config = dict(zip(GROUP_COLUMNS, key))
        for index, metric in enumerate(METRICS):
            lower, upper = _interval(distribution[:, index])
            rows.append({
                **config, "metric": metric, "value": point[metric],
                "ci_lower": lower, "ci_upper": upper,
                "reference_system": "", "reference_prompt_variant": None, **metadata,
            })
        if key[0] in CHECKERS:
            reference = _reference(key, grouped)
            reference_point, reference_distribution = computed[reference]
            lower, upper = _interval(reference_distribution[:, 0] - distribution[:, 0])
            rows.append({
                **config, "metric": "unsupported_answer_rate_difference",
                "value": reference_point[METRICS[0]] - point[METRICS[0]],
                "ci_lower": lower, "ci_upper": upper,
                "reference_system": "standard_rag",
                "reference_prompt_variant": reference[2], **metadata,
            })
    table = pd.DataFrame(rows)
    for field in ("k", "prompt_variant", "reference_prompt_variant"):
        table[field] = table[field].astype("Int64")
    return table.sort_values(GROUP_COLUMNS + ["metric"], na_position="first").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_jsonl", nargs="+", type=Path)
    parser.add_argument("--eval-pairs", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--split", choices=("pilot", "heldout"), default="heldout")
    parser.add_argument("--n-resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="Save CSV; omit for a terminal preview only")
    args = parser.parse_args()
    try:
        table = bootstrap(args.results_jsonl, args.eval_pairs, split=args.split,
                          n_resamples=args.n_resamples, seed=args.seed)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.output, index=False)
    print(table.to_string(index=False, na_rep="N/A"))


if __name__ == "__main__":
    main()
