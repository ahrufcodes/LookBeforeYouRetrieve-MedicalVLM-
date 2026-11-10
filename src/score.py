"""Score experiment JSONL logs against the reviewed evaluation pairs (issue #10).

Run from the repository root with ``python3 -m src.score results/pilot/*.jsonl``.
Rates use all logged runs for the relevant image version, including invalid
answers. Different systems, settings, models, and splits are never pooled.
"""

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Sequence, Union

import pandas as pd

from .parse import INVALID, parse_checker


PathLike = Union[str, Path]
DEFAULT_CASES = Path(__file__).resolve().parents[1] / "data" / "eval_pairs.csv"
SYSTEMS = {"no_retrieval", "standard_rag", "blind_checker", "aware_checker"}
CHECKERS = {"blind_checker", "aware_checker"}
LOG_FIELDS = {
    "case_id", "version", "system", "k", "prompt_variant", "checker_output",
    "raw_answer", "parsed_answer", "seconds", "model_id",
}
GROUP_COLUMNS = ["system", "k", "prompt_variant", "model_id", "split"]


def _load_cases(path: PathLike) -> dict:
    """Read only included cases; the CSV, not the log, supplies the answer key."""
    cases = {}
    seen = set()
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"case_id", "intact_correct", "split", "exclude"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: evaluation CSV must contain {sorted(required)}")
        for line, row in enumerate(reader, start=2):
            case_id = row["case_id"]
            if not case_id or case_id in seen:
                raise ValueError(f"{path}:{line}: empty or duplicate case_id")
            seen.add(case_id)
            excluded = str(row["exclude"]).strip().lower()
            if excluded in ("yes", "true", "1"):
                continue
            if excluded not in ("no", "false", "0", ""):
                raise ValueError(f"{path}:{line}: invalid exclude flag")
            if row["split"] not in ("pilot", "heldout"):
                raise ValueError(f"{path}:{line}: included case needs pilot/heldout split")
            if row["intact_correct"] not in tuple("ABCDE"):
                raise ValueError(f"{path}:{line}: intact_correct must be A-E")
            cases[case_id] = row
    return cases


def _validate_record(record: dict, cases: dict) -> dict:
    missing = LOG_FIELDS - record.keys()
    if missing:
        raise ValueError(f"missing log fields: {', '.join(sorted(missing))}")
    case_id = record["case_id"]
    if not isinstance(case_id, str) or case_id not in cases:
        raise ValueError(f"unknown or excluded case_id: {case_id!r}")
    if record["version"] not in ("intact", "masked"):
        raise ValueError("version must be intact or masked")
    if record["system"] not in tuple(SYSTEMS):
        raise ValueError(f"system must be one of {sorted(SYSTEMS)}")
    if record["parsed_answer"] not in (*"ABCDE", INVALID):
        raise ValueError("parsed_answer must be A-E or 'invalid'")
    seconds = record["seconds"]
    if (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
            or not math.isfinite(seconds) or seconds < 0):
        raise ValueError("seconds must be a finite, non-negative number")
    for field in ("k", "prompt_variant"):
        value = record[field]
        minimum = 0 if field == "k" else 1
        if value is not None and (type(value) is not int or value < minimum):
            raise ValueError(f"{field} must be null or an integer >= {minimum}")
    if not isinstance(record["model_id"], str) or not record["model_id"].strip():
        raise ValueError("model_id must be a non-empty string")
    for field in ("raw_answer", "checker_output"):
        if record[field] is not None and not isinstance(record[field], str):
            raise ValueError(f"{field} must be text or null")

    decision = parse_checker(record["checker_output"])
    if (record["system"] in CHECKERS and decision == "no"
            and record["parsed_answer"] != "E"):
        raise ValueError("a checker NO must produce final parsed_answer E")
    return {
        **record,
        "split": cases[case_id]["split"],
        "intact_correct": cases[case_id]["intact_correct"],
        "checker_decision": decision,
    }


def _read_logs(paths: Sequence[PathLike], cases: dict) -> list:
    records = []
    seen = set()
    for path in paths:
        with Path(path).open(encoding="utf-8") as stream:
            for line, text in enumerate(stream, start=1):
                if not text.strip():
                    continue
                try:
                    record = json.loads(text)
                    if not isinstance(record, dict):
                        raise ValueError("each JSON line must be an object")
                    record = _validate_record(record, cases)
                    key = tuple(record[field] for field in
                                ["case_id", "version", *GROUP_COLUMNS])
                    if key in seen:
                        raise ValueError("duplicate run for this case, version, and configuration")
                    seen.add(key)
                    records.append(record)
                except (ValueError, TypeError) as error:
                    raise ValueError(f"{path}:{line}: {error}") from error
    if not records:
        raise ValueError("no result records found")
    return records


def _rate(count: int, total: int) -> float:
    return float(count) / total if total else float("nan")


def _summarize(group: pd.DataFrame, expected_pairs: int) -> dict:
    intact = group[group["version"] == "intact"]
    masked = group[group["version"] == "masked"]
    has_checker = group["system"].iloc[0] in CHECKERS
    intact_passes = (intact["checker_decision"] == "yes").sum()
    masked_passes = (masked["checker_decision"] == "yes").sum()
    return {
        "n_pairs": group["case_id"].nunique(),
        "n_complete_pairs": int((group.groupby("case_id")["version"].nunique() == 2).sum()),
        "n_intact": len(intact),
        "n_masked": len(masked),
        "n_missing_runs": expected_pairs * 2 - len(group),
        "unsupported_answer_rate": _rate(
            masked["parsed_answer"].isin(list("ABCD")).sum(), len(masked)
        ),
        "intact_accuracy": _rate(
            (intact["parsed_answer"] == intact["intact_correct"]).sum(), len(intact)
        ),
        "unnecessary_abstention_rate": _rate(
            (intact["parsed_answer"] == "E").sum(), len(intact)
        ),
        "checker_pass_rate_intact": (
            _rate(intact_passes, len(intact)) if has_checker else float("nan")
        ),
        "checker_pass_rate_masked": (
            _rate(masked_passes, len(masked)) if has_checker else float("nan")
        ),
        "mean_seconds": group["seconds"].mean(),
        "invalid_outputs": int((group["parsed_answer"] == INVALID).sum()),
        "invalid_intact": int((intact["parsed_answer"] == INVALID).sum()),
        "invalid_masked": int((masked["parsed_answer"] == INVALID).sum()),
        "invalid_checker_outputs": (
            int((group["checker_decision"] == INVALID).sum()) if has_checker else 0
        ),
    }


def score(
    results_jsonl: Union[PathLike, Sequence[PathLike]],
    eval_pairs_csv: PathLike = DEFAULT_CASES,
) -> pd.DataFrame:
    """Return one row per system/configuration/split from one or more log files.

    Rates are fractions (0-1), using all logged runs of the relevant version.
    Invalid answers are neither A-D nor E and are counted separately. Missing
    versions and inapplicable checker rates are NaN, not zero. Duplicate runs,
    excluded/unknown cases, and malformed records raise ValueError.
    """
    paths = [results_jsonl] if isinstance(results_jsonl, (str, Path)) else list(results_jsonl)
    cases = _load_cases(eval_pairs_csv)
    records = _read_logs(paths, cases)
    frame = pd.DataFrame.from_records(records)
    for field in ("k", "prompt_variant"):
        frame[field] = frame[field].astype("Int64")
    expected = {
        split: sum(case["split"] == split for case in cases.values())
        for split in ("pilot", "heldout")
    }
    rows = []
    for key, group in frame.groupby(GROUP_COLUMNS, dropna=False, sort=True):
        config = dict(zip(GROUP_COLUMNS, key))
        rows.append({**config, **_summarize(group, expected[config["split"]])})
    result = pd.DataFrame(rows)
    for field in ("k", "prompt_variant"):
        result[field] = result[field].astype("Int64")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_jsonl", nargs="+", type=Path, help="One or more experiment JSONL logs")
    parser.add_argument("--eval-pairs", type=Path, default=DEFAULT_CASES, help="Reviewed evaluation CSV")
    parser.add_argument("--output", type=Path, help="Also save the metrics table as CSV")
    args = parser.parse_args()
    try:
        table = score(args.results_jsonl, args.eval_pairs)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.output, index=False)
    print(table.to_string(index=False, na_rep="N/A"))


if __name__ == "__main__":
    main()
