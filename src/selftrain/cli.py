"""Command line interface: ``selftrain <command> --help``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from selftrain.config import load_experiment, load_suite
from selftrain.quarantine import find_violations


def _suite(args: argparse.Namespace) -> None:
    from selftrain.experiments.runner import run_suite

    suite, configs = load_suite(args.config)
    run_suite(suite, configs, args.results, args.jobs, args.force)


def _run(args: argparse.Namespace) -> None:
    from selftrain.experiments.runner import run_self_training

    cfg = load_experiment(args.config)
    for seed in args.seeds:
        run_self_training(cfg, seed, args.results)


def _time(args: argparse.Namespace) -> None:
    from selftrain.experiments.timing import suite_hours, time_round

    suite, configs = load_suite(args.config)
    timing = time_round(next(iter(configs.values())))
    timing["suite_hours_one_process"] = suite_hours(suite, configs, timing)
    print(json.dumps(timing, indent=2))


def _tune(args: argparse.Namespace) -> None:
    from selftrain.experiments.tuning import grid_search

    rows = grid_search(load_experiment(args.config), args.seeds, args.lr, args.dropout, args.jobs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=1))
    for row in sorted(rows, key=lambda r: -r["cv_accuracy"]):
        print(f"lr={row['lr']:<8} dropout={row['dropout']:<5} cv={row['cv_accuracy']:.3f}")


def _report(args: argparse.Namespace) -> None:
    from selftrain.reporting.build import build_report

    build_report(args.results, args.document)


def _check(args: argparse.Namespace) -> None:
    violations = find_violations()
    if violations:
        sys.exit("Quarantine check FAILED\n  " + "\n  ".join(violations))
    print("Quarantine check passed: no training path reaches ground truth.")


def main() -> None:
    parser = argparse.ArgumentParser(prog="selftrain", description=__doc__)
    commands = parser.add_subparsers(required=True)

    suite = commands.add_parser("suite", help="run a suite over its seeds, with controls")
    suite.add_argument("config", type=Path)
    suite.add_argument("--results", type=Path, default=Path("results"))
    suite.add_argument("--jobs", type=int, default=1, help="parallel processes (CPU only)")
    suite.add_argument("--force", action="store_true", help="overwrite finished runs")
    suite.set_defaults(func=_suite)

    run = commands.add_parser("run", help="run one experiment")
    run.add_argument("config", type=Path)
    run.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    run.add_argument("--results", type=Path, default=Path("results"))
    run.set_defaults(func=_run)

    timing = commands.add_parser("time", help="time one round and estimate a suite")
    timing.add_argument("config", type=Path)
    timing.set_defaults(func=_time)

    tune = commands.add_parser("tune", help="cross-validate on the labelled seed only")
    tune.add_argument("config", type=Path)
    tune.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    tune.add_argument("--lr", type=float, nargs="+", default=[3e-4, 1e-3, 3e-3])
    tune.add_argument("--dropout", type=float, nargs="+", default=[0.0, 0.5])
    tune.add_argument("--jobs", type=int, default=1)
    tune.add_argument("--out", type=Path, default=Path("results/tuning/seed_cv.json"))
    tune.set_defaults(func=_tune)

    report = commands.add_parser("report", help="build tables, figures and the report")
    report.add_argument("--results", type=Path, default=Path("results"))
    report.add_argument("--document", type=Path, default=Path("docs/REPORT.md"))
    report.set_defaults(func=_report)

    check = commands.add_parser("check-quarantine", help="verify the ground-truth quarantine")
    check.set_defaults(func=_check)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
