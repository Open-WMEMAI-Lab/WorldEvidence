"""Read stored evaluations and recompute supported numerical summaries."""

import argparse
import csv
import json
import math
import shutil
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(value, expected):
    if not math.isclose(value, expected, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError(f"Measurement mismatch: {value} != {expected}")


def match_table(path, rows):
    with path.open(newline="") as stream:
        recorded = list(csv.reader(stream))
    if len(recorded) != len(rows) or recorded[0] != list(rows[0]):
        raise ValueError(f"Unexpected table shape: {path}")
    for expected, actual in zip(recorded[1:], rows[1:]):
        if len(expected) != len(actual):
            raise ValueError(f"Unexpected row width: {path}")
        for a, b in zip(expected, actual):
            if isinstance(b, (int, float)):
                check(float(a), b)
            elif a != b:
                raise ValueError(f"Unexpected row label: {a} != {b}")


def v12(source):
    jobs = read(source / "jobs.json")
    report = read(source / "summary.json")
    if len(jobs) != report["jobs"]:
        raise ValueError("Job count differs from the original evaluation")
    scopes = ("push_within", "lift_to_push")
    horizons = (16, 64)
    rows = [["method", "push_16_mm", "push_64_mm", "transfer_16_mm", "transfer_64_mm"]]
    for method in report["macro"]["push_within"]["16"]:
        values = []
        for scope in scopes:
            for horizon in horizons:
                selected = [j["metrics"][method]["mean_m"] for j in jobs
                            if j["scope"] == scope and j["horizon"] == horizon]
                measured = mean(selected)
                check(measured, report["macro"][scope][str(horizon)][method]["mean_m"])
                values.append(1000 * measured)
        rows.append([method, *values])
    match_table(source / "endpoint_error.csv", rows)
    return "endpoint_error.csv", rows


def v13(source):
    report = read(source / "summary.json")
    modes = ("random", "reactive", "greedy", "lookahead", "guarded")
    rows = [["task", "condition", *modes]]
    for task, conditions in report["totals"].items():
        for condition, stats in conditions.items():
            row = [task, condition]
            for mode in modes:
                selected = [r for r in report["records"] if r["task"] == task
                            and r["split"] == condition and r["mode"] == mode]
                if len(selected) != stats[mode]["n"]:
                    raise ValueError("Episode count differs")
                success = mean(r["success"] for r in selected)
                check(success, stats[mode]["success"])
                row.append(100 * success)
            rows.append(row)
    match_table(source / "goal_completion.csv", rows)
    return "goal_completion.csv", rows


def v14(source):
    report = read(source / "summary.json")
    if len(report["rows"]) != report["contexts"]:
        raise ValueError("Context count differs")
    rows = [["task", "condition", "contexts", "greedy_success_pct",
             "oracle_success_pct", "greedy_regret", "reactive_regret"]]
    for record in report["rows"]:
        predicted, actual = record["predicted_cost"], record["realized_cost"]
        greedy = min(range(len(predicted)), key=predicted.__getitem__)
        oracle = min(range(len(actual)), key=actual.__getitem__)
        if (greedy, oracle) != (record["greedy_index"], record["oracle_index"]):
            raise ValueError("Candidate ranking differs")
        check(actual[greedy] - actual[oracle], record["greedy_regret"])
        check(record["reactive_cost"] - actual[oracle], record["reactive_regret"])
    for task, conditions in report["groups"].items():
        for condition, stats in conditions.items():
            selected = [r for r in report["rows"] if r["task"] == task and r["split"] == condition]
            values = [mean(r[k] for r in selected) for k in
                      ("greedy_success", "oracle_success", "greedy_regret", "reactive_regret")]
            for measured, key in zip(values, ("greedy_success", "oracle_success",
                                               "mean_greedy_regret", "mean_reactive_regret")):
                check(measured, stats[key])
            rows.append([task, condition, len(selected), 100 * values[0], 100 * values[1],
                         values[2], values[3]])
    return "ranking.csv", rows


def v15(source):
    audit = read(source / "paired.json")
    rows = [["view", "comparator", "episodes", "mean_paired_delta"]]
    for view, comparators in audit["contrasts"].items():
        for method, record in comparators.items():
            value = mean(record["episode_deltas"])
            check(value, record["mean"])
            rows.append([view, method, len(record["episode_deltas"]), value])
    return "paired_contrasts.csv", rows


AGGREGATORS = {"V12": v12, "V13": v13, "V14": v14, "V15": v15}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=str.upper)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reaggregate", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    catalog = read(root / "config/eval/studies.json")
    studies = catalog["studies"] + catalog.get("supporting_studies", [])
    study = next((s for s in studies if s["id"] == args.study), None)
    if study is None:
        parser.error(f"Unknown study: {args.study}")
    source = (root / study["results"][0]).resolve()
    if not source.is_relative_to(root / "results"):
        parser.error("Measurement path lies outside results")
    if not source.is_dir():
        parser.error(f"No saved measurement directory: {source}")
    if args.output:
        target = args.output.resolve()
        if target.exists() or target.is_relative_to(root / "results"):
            parser.error("Choose a new output directory outside the saved results")
    if args.reaggregate:
        if args.study not in AGGREGATORS:
            parser.error("Numerical reaggregation is available for V12, V13, V14 and V15")
        if not args.output:
            parser.error("--reaggregate requires --output")
        filename, rows = AGGREGATORS[args.study](source)
        target.mkdir(parents=True)
        with (target / filename).open("w", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(rows)
        print(f"Reaggregated saved measurements: {target / filename}")
        return
    if args.output:
        shutil.copytree(source, target)
        print(f"Saved measurement copy: {target}")
    else:
        for path in sorted(source.rglob("*")):
            if path.is_file():
                print(path.relative_to(root))


if __name__ == "__main__":
    main()
