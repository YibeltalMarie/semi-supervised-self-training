"""Loads raw run files into tidy tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from selftrain.experiments.runner import CONTROL_SUFFIX


def load_runs(results: Path) -> list[dict[str, Any]]:
    files = sorted((results / "raw").glob("*/seed_*.json"))
    if not files:
        raise SystemExit(f"No results under {results / 'raw'}: run a suite first")
    return [json.loads(f.read_text()) for f in files]


def rounds_frame(runs: list[dict[str, Any]]) -> pd.DataFrame:
    """One row per run and round. Per-class lists stay as lists; signals become columns."""
    rows = []
    for run in runs:
        acceptance = run["config"]["acceptance"]
        for record in run["rounds"]:
            row = {k: v for k, v in record.items() if k != "signals"}
            row |= {f"signal_{k}": v for k, v in record.get("signals", {}).items()}
            rows.append(
                {
                    "experiment": run["name"].removesuffix(CONTROL_SUFFIX),
                    "kind": run["kind"],
                    "tier": run["config"]["tier"],
                    "filter": run["config"]["filter"]["name"],
                    "tau": acceptance.get("tau"),
                    "k": acceptance.get("k"),
                    "seed": run["seed"],
                    **row,
                }
            )
    return pd.DataFrame(rows)


def self_training(frame: pd.DataFrame, tier: str | None = None) -> pd.DataFrame:
    chosen = frame[frame.kind == "self_training"]
    return chosen if tier is None else chosen[chosen.tier == tier]


def final_rounds(frame: pd.DataFrame) -> pd.DataFrame:
    """The last logged round of every run."""
    return frame.loc[frame.groupby(["experiment", "seed"])["round"].idxmax()]


def run_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per self-training run: gap averaged over rounds, and the final outcome."""
    rows = []
    for (experiment, seed), run in self_training(frame).groupby(["experiment", "seed"]):
        run = run.sort_values("round")
        first, last, loop = run.iloc[0], run.iloc[-1], run.iloc[1:]
        rows.append(
            {
                "experiment": experiment,
                "seed": seed,
                "tier": first.tier,
                "filter": first["filter"],
                "tau": first.tau,
                "round0": first.test_accuracy,
                "final": last.test_accuracy,
                "gain": last.test_accuracy - first.test_accuracy,
                "auroc_round1": loop.gap_auroc.iloc[0],
                "auroc_mean": loop.gap_auroc.mean(),
                "delta_round1": loop.gap_delta_acc.iloc[0],
                "delta_mean": loop.gap_delta_acc.mean(),
                "pseudo_round1": loop.pseudo_accuracy_accepted.iloc[0],
                "pseudo_final": last.pseudo_accuracy_accepted,
                "accepted_round1": loop.n_accepted.iloc[0],
                "accepted_final": last.n_accepted,
                "skew_entropy_round1": loop.skew_entropy.iloc[0],
                "skew_entropy_final": last.skew_entropy,
                "skew_entropy_mean": loop.skew_entropy.mean(),
                "skew_ratio_round1": loop.skew_ratio.iloc[0],
                "skew_ratio_final": last.skew_ratio,
            }
        )
    return pd.DataFrame(rows)
