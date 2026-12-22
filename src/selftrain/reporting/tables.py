"""Result tables. Every number is a mean ± sample standard deviation over seeds."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from selftrain.data.raw import dataset_info
from selftrain.reporting.load import final_rounds, run_summary, self_training

FILTER_ORDER = [
    "random", "confidence", "margin", "entropy",
    "consistency", "ensemble", "learned", "cotraining",
]  # fmt: skip
SIGNALS = {
    "signal_prediction_agreement": "Prediction agreement between rounds",
    "signal_mean_confidence": "Mean confidence on the pool",
    "signal_confidence_drift": "Confidence drift between rounds",
    "signal_mean_margin": "Mean margin on the pool",
    "signal_accepted_class_entropy": "Entropy of accepted class distribution",
    "signal_pool_class_entropy": "Entropy of predicted class distribution",
    "signal_acceptance_rate": "Acceptance rate",
}
MAIN = "tau_medium"
RECALL_DROP = 0.10  # criterion B2 in docs/PREDICTIONS.md


def pct(values) -> str:
    """Percentages with one decimal."""
    return spread(100 * np.asarray(values, dtype=float), "{:.1f}")


def points(values) -> str:
    """Signed percentage points."""
    return spread(100 * np.asarray(values, dtype=float), "{:+.1f}")


def spread(values, fmt: str = "{:.3f}") -> str:
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return "–"
    sd = np.std(values, ddof=1) if len(values) > 1 else float("nan")
    return f"{fmt.format(values.mean())} ± {fmt.replace('+', '').format(sd)}"


def count(values) -> str:
    return spread(values, "{:,.0f}")


def _by_seed(frame: pd.DataFrame, column: str) -> pd.Series:
    return frame.set_index("seed")[column].sort_index()


def _experiments(frame: pd.DataFrame, tier: str) -> list[str]:
    subset = self_training(frame, tier).drop_duplicates("experiment")
    if tier == "core":
        return list(subset.sort_values("tau").experiment)
    return sorted(subset.experiment, key=lambda e: FILTER_ORDER.index(e.removeprefix("topk_")))


def core_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    """R-CTL-2: round 0, self-training and the matched control side by side."""
    rows = []
    for name in _experiments(frame, "core"):
        run = frame[(frame.experiment == name) & (frame.kind == "self_training")]
        control = frame[(frame.experiment == name) & (frame.kind == "control")]
        base = _by_seed(run[run["round"] == 0], "test_accuracy")
        final = _by_seed(final_rounds(run), "test_accuracy")
        real = _by_seed(control, "test_accuracy")
        rows.append(
            {
                "tau": f"{run.tau.iloc[0]:g}",
                "M added": count(final_rounds(run).n_accepted),
                "Round 0 (%)": pct(base),
                "Self-training (%)": pct(final),
                "Control, M real labels (%)": pct(real),
                "Self-training − round 0": points(final - base),
                "Control − self-training": points(real - final),
            }
        )
    return pd.DataFrame(rows)


def per_round(frame: pd.DataFrame, experiment: str = MAIN) -> pd.DataFrame:
    run = self_training(frame)
    run = run[run.experiment == experiment]
    columns: dict[str, tuple[str, Callable]] = {
        "Test acc. (%)": ("test_accuracy", pct),
        "Pseudo-label acc., accepted (%)": ("pseudo_accuracy_accepted", pct),
        "Pseudo-label acc., pool (%)": ("pseudo_accuracy_pool", pct),
        "Δacc (points)": ("gap_delta_acc", points),
        "AUROC": ("gap_auroc", spread),
        "Accepted": ("n_accepted", count),
        "Mean confidence (%)": ("signal_mean_confidence", pct),
        "Class entropy of accepted": ("skew_entropy", spread),
    }
    return pd.DataFrame(
        [
            {"Round": r} | {title: fmt(g[col]) for title, (col, fmt) in columns.items()}
            for r, g in run.groupby("round")
        ]
    )


def threshold_sweep(frame: pd.DataFrame) -> pd.DataFrame:
    """R-FAIL-1/2, with the two break criteria fixed in docs/PREDICTIONS.md."""
    summary = run_summary(frame)
    rows = []
    for name in _experiments(frame, "core"):
        s = summary[summary.experiment == name]
        run = self_training(frame)
        run = run[run.experiment == name]
        first = np.array(run[run["round"] == 0].test_recall_per_class.tolist()).mean(axis=0)
        last = np.array(final_rounds(run).test_recall_per_class.tolist()).mean(axis=0)
        change = last - first
        worst = int(change.argmin())
        verdict = [
            label
            for label, broken in (("B1", s.gain.mean() <= 0), ("B2", change.min() <= -RECALL_DROP))
            if broken
        ]
        rows.append(
            {
                "tau": f"{s.tau.iloc[0]:g}",
                "Accepted, round 1": count(s.accepted_round1),
                "Accepted, final": count(s.accepted_final),
                "Pseudo acc., round 1 (%)": pct(s.pseudo_round1),
                "Pseudo acc., final (%)": pct(s.pseudo_final),
                "Mean Δacc (points)": points(s.delta_mean),
                "Final test acc. (%)": pct(s.final),
                "Gain (points)": points(s.gain),
                "Worst class change": f"{class_names(frame)[worst]} {100 * change[worst]:+.1f}",
                "Breaks": ", ".join(verdict) or "no",
            }
        )
    return pd.DataFrame(rows)


def class_names(frame: pd.DataFrame) -> tuple[str, ...]:
    return dataset_info("fashion_mnist").class_names


def class_skew(frame: pd.DataFrame, experiment: str = MAIN) -> pd.DataFrame:
    """R-EVD-2: acceptance, label quality and recall per class."""
    run = self_training(frame)
    run = run[run.experiment == experiment]
    base, first, last = run[run["round"] == 0], run[run["round"] == 1], final_rounds(run)
    control = frame[(frame.experiment == experiment) & (frame.kind == "control")]
    rows = []
    for c, name in enumerate(class_names(frame)):

        def column(part: pd.DataFrame, field: str, c: int = c) -> list[float]:
            return [np.nan if row[c] is None else row[c] for row in part[field]]

        rows.append(
            {
                "Class": name,
                "Accepted, round 1": count(column(first, "accepted_per_class")),
                "Accepted, final": count(column(last, "accepted_per_class")),
                "Accepted-label acc., final (%)": pct(column(last, "accepted_accuracy_per_class")),
                "Recall, round 0 (%)": pct(column(base, "test_recall_per_class")),
                "Recall, final (%)": pct(column(last, "test_recall_per_class")),
                "Recall, control (%)": pct(column(control, "test_recall_per_class")),
            }
        )
    return pd.DataFrame(rows)


def error_fate(frame: pd.DataFrame) -> pd.DataFrame:
    """R-EVD-1: what happens to wrong labels that were, or were not, trained on."""
    rows = []
    for name in [*_experiments(frame, "core"), *_experiments(frame, "extension")]:
        run = self_training(frame)
        means = run[run.experiment == name].groupby("seed").mean(numeric_only=True)
        rows.append(
            {
                "Run": name,
                "Repeated if accepted (%)": pct(means.error_accepted_repeat),
                "Repeated if rejected (%)": pct(means.error_rejected_repeat),
                "Confidence shift if accepted": points(means.error_accepted_shift),
                "Confidence shift if rejected": points(means.error_rejected_shift),
            }
        )
    return pd.DataFrame(rows)


def filter_shootout(frame: pd.DataFrame) -> pd.DataFrame:
    """R-EXT-1: every filter at the same budget; differences are paired by seed."""
    summary = run_summary(frame)
    summary = summary[summary.tier == "extension"]
    reference = _by_seed(summary[summary["filter"] == "confidence"], "final")
    rows = []
    for name in _experiments(frame, "extension"):
        s = summary[summary.experiment == name]
        rows.append(
            {
                "Filter": s["filter"].iloc[0],
                "AUROC, round 1": spread(s.auroc_round1),
                "AUROC, mean": spread(s.auroc_mean),
                "Mean Δacc (points)": points(s.delta_mean),
                "Pseudo acc., final (%)": pct(s.pseudo_final),
                "Class entropy, round 1": spread(s.skew_entropy_round1),
                "Class entropy, final": spread(s.skew_entropy_final),
                "Final test acc. (%)": pct(s.final),
                "Gain (points)": points(s.gain),
                "vs confidence (points)": "reference"
                if s["filter"].iloc[0] == "confidence"
                else points(_by_seed(s, "final") - reference),
            }
        )
    return pd.DataFrame(rows)


def shootout_control(frame: pd.DataFrame) -> pd.DataFrame:
    control = frame[(frame.kind == "control") & (frame.tier == "extension")]
    base = self_training(frame, "extension")
    base = base[(base["round"] == 0) & (base["filter"] == "confidence")]
    return pd.DataFrame(
        [
            {"Reference": "Round 0", "Test acc. (%)": pct(base.test_accuracy)},
            {
                "Reference": f"Control: seed + {int(control.n_real_labels_added.iloc[0]):,} real",
                "Test acc. (%)": pct(control.test_accuracy),
            },
        ]
    )


def round_changes(frame: pd.DataFrame) -> pd.DataFrame:
    """Per round: the gap of the labels that went in and the accuracy change that came out."""
    runs = self_training(frame).sort_values(["experiment", "seed", "round"]).copy()
    runs["accuracy_change"] = runs.groupby(["experiment", "seed"]).test_accuracy.diff()
    return runs[runs["round"] > 0]


def gap_vs_outcome(frame: pd.DataFrame) -> pd.DataFrame:
    """R-EXT-3: correlation of measured gap with outcome, at run and at round level."""
    summary, changes = run_summary(frame), round_changes(frame)
    shootout, sweep = summary[summary.tier == "extension"], summary[summary.tier == "core"]
    no_random = shootout[shootout["filter"] != "random"]
    first = changes[changes["round"] == 1]
    later = changes[changes["round"] > 1]
    cases = [
        ("Runs, shootout", "mean AUROC", shootout.auroc_mean, shootout.gain),
        ("Runs, shootout", "mean Δacc", shootout.delta_mean, shootout.gain),
        ("Runs, shootout without random", "mean Δacc", no_random.delta_mean, no_random.gain),
        ("Runs, threshold sweep", "mean Δacc", sweep.delta_mean, sweep.gain),
        ("Runs, threshold sweep", "mean AUROC", sweep.auroc_mean, sweep.gain),
        ("Runs, all", "mean Δacc", summary.delta_mean, summary.gain),
        ("Round 1, all", "Δacc", first.gap_delta_acc, first.accuracy_change),
        ("Rounds 2+, all", "Δacc", later.gap_delta_acc, later.accuracy_change),
    ]
    rows = []
    for level, gap, x, y in cases:
        keep = x.notna() & y.notna()
        x, y = x[keep].astype(float), y[keep].astype(float)
        rows.append(
            {
                "Sample": level,
                "Gap measure": gap,
                "n": len(x),
                "Spearman": f"{spearmanr(x, y).statistic:+.2f}",
                "Pearson": f"{pearsonr(x, y).statistic:+.2f}",
            }
        )
    return pd.DataFrame(rows)


def gap_sign(frame: pd.DataFrame) -> pd.DataFrame:
    """H1, first half: does accuracy rise only in rounds with a positive gap?"""
    changes = round_changes(frame)
    bands = pd.cut(
        changes.gap_delta_acc.astype(float),
        [-np.inf, 0.005, 0.05, 0.10, np.inf],
        labels=["about zero (≤ 0.5)", "0.5 to 5", "5 to 10", "above 10"],
    )
    rows = []
    for band, g in changes.groupby(bands, observed=True):
        rows.append(
            {
                "Δacc of the round (points)": band,
                "Rounds": len(g),
                "Rounds where accuracy rose": f"{(g.accuracy_change > 0).mean():.0%}",
                "Mean accuracy change": f"{100 * g.accuracy_change.mean():+.2f}",
                "…in round 1": f"{100 * g[g['round'] == 1].accuracy_change.mean():+.2f}",
                "…in later rounds": f"{100 * g[g['round'] > 1].accuracy_change.mean():+.2f}",
            }
        )
    return pd.DataFrame(rows)


def purity_vs_coverage(frame: pd.DataFrame) -> pd.DataFrame:
    """EXPLORATORY, added after seeing the results: does purity or class coverage of the
    accepted set go with the final gain? Coverage is the entropy of its class distribution."""
    summary = run_summary(frame)
    shootout, sweep = summary[summary.tier == "extension"], summary[summary.tier == "core"]
    samples = [
        ("Shootout", shootout),
        ("Shootout without consistency", shootout[shootout["filter"] != "consistency"]),
        ("Threshold sweep", sweep),
        ("All runs", summary),
        ("All runs without consistency", summary[summary["filter"] != "consistency"]),
    ]
    return pd.DataFrame(
        [
            {
                "Sample": name,
                "n": len(s),
                "Purity (mean Δacc) and gain": f"{spearmanr(s.delta_mean, s.gain).statistic:+.2f}",
                "Coverage (mean class entropy) and gain": (
                    f"{spearmanr(s.skew_entropy_mean, s.gain).statistic:+.2f}"
                ),
            }
            for name, s in samples
        ]
    )


def _within_run(runs: pd.DataFrame, column: str, target: str) -> list[float]:
    """Spearman correlation over the rounds of each run (skipping constant signals)."""
    values = []
    for _, g in runs.groupby(["experiment", "seed"]):
        g = g[[column, target]].dropna().astype(float)
        if len(g) >= 5 and (g.std() > 1e-12).all():
            values.append(float(spearmanr(g[column], g[target]).statistic))
    return values


def signal_correlations(frame: pd.DataFrame) -> pd.DataFrame:
    """R-EXT-4: label-free signals against pseudo-label accuracy, after the fact.

    Test accuracy is a second, exploratory target: the two turned out to move apart.
    """
    runs = self_training(frame)
    runs = runs[runs["round"] > 0]
    targets = {
        "pseudo-label acc.": "pseudo_accuracy_accepted",
        "test acc. (exploratory)": "test_accuracy",
    }
    rows = []
    for column, title in SIGNALS.items():
        row = {"Signal": title}
        for label, target in targets.items():
            within = _within_run(runs, column, target)
            row[f"Within-run Spearman with {label}"] = spread(within, "{:+.2f}")
            row[f"Positive runs, {label}"] = f"{sum(w > 0 for w in within)}/{len(within)}"
        rows.append(row)
    return pd.DataFrame(rows)


def stagnation_rule(frame: pd.DataFrame) -> pd.DataFrame:
    """What the pre-specified, label-free stagnation rule would have done."""
    rows = []
    for name in [*_experiments(frame, "core"), *_experiments(frame, "extension")]:
        run = self_training(frame)
        stops, at_stop, final, best = [], [], [], []
        for _, g in run[run.experiment == name].groupby("seed"):
            g = g.sort_values("round")
            flagged = g[g.stagnated]
            chosen = flagged.iloc[0] if len(flagged) else g.iloc[-1]
            stops.append(int(chosen["round"]) if len(flagged) else None)
            at_stop.append(chosen.test_accuracy)
            final.append(g.iloc[-1].test_accuracy)
            best.append(g.test_accuracy.max())
        rows.append(
            {
                "Run": name,
                "Stop round per seed": ", ".join("cap" if s is None else str(s) for s in stops),
                "Test acc. at stop (%)": pct(at_stop),
                "Test acc. at cap (%)": pct(final),
                "Best round in hindsight (%)": pct(best),
            }
        )
    return pd.DataFrame(rows)


def per_seed(frame: pd.DataFrame) -> pd.DataFrame:
    """Section 5.4: the individual values behind every mean."""
    finals = final_rounds(frame[frame.kind == "control"]).copy()
    finals["experiment"] += " (control)"
    finals = pd.concat([final_rounds(self_training(frame)), finals])
    table = finals.pivot(index="experiment", columns="seed", values="test_accuracy")
    table = (100 * table).map("{:.2f}".format)
    table.columns = [f"Seed {s}, final test acc. (%)" for s in table.columns]
    base = self_training(frame)
    base = base[(base["round"] == 0) & (base.experiment == MAIN)].set_index("seed")
    row = [f"{100 * v:.2f}" for v in base.test_accuracy.sort_index()]
    head = pd.DataFrame([row], columns=table.columns, index=["round 0 (shared by all runs)"])
    return pd.concat([head, table]).rename_axis("Run").reset_index()


CORE_TABLES = {
    "core_comparison": core_comparison,
    "per_round": per_round,
    "threshold_sweep": threshold_sweep,
    "class_skew": class_skew,
    "error_fate": error_fate,
    "stagnation_rule": stagnation_rule,
    "per_seed": per_seed,
}
EXTENSION_TABLES = {
    "filter_shootout": filter_shootout,
    "shootout_control": shootout_control,
    "gap_vs_outcome": gap_vs_outcome,
    "gap_sign": gap_sign,
    "purity_vs_coverage": purity_vs_coverage,
    "signal_correlations": signal_correlations,
}


def to_markdown(table: pd.DataFrame) -> str:
    def line(cells) -> str:
        return "| " + " | ".join(str(c) for c in cells) + " |"

    header = [line(table.columns), line(["---"] + ["---:"] * (len(table.columns) - 1))]
    return "\n".join(header + [line(row) for row in table.itertuples(index=False)])
