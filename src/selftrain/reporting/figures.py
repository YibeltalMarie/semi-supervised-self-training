"""Figures drawn from the raw logs. Colour follows the entity in every figure."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from selftrain.reporting.load import final_rounds, run_summary, self_training
from selftrain.reporting.tables import FILTER_ORDER, MAIN, _experiments, class_names

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
TAU_RAMP = ["#84b9f3", "#257de0", "#0e3d7e"]  # ordinal: light to dark with rising tau

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "legend.labelcolor": MUTED,
        "lines.linewidth": 2,
        "savefig.dpi": 170,
        "savefig.bbox": "tight",
    }
)


def _band(ax: Axes, frame: pd.DataFrame, column: str, color: str, label: str, scale=100) -> None:
    """Mean over seeds with a ±1 SD band."""
    grouped = frame.dropna(subset=[column]).groupby("round")[column]
    mean, sd = scale * grouped.mean().astype(float), scale * grouped.std().astype(float)
    ax.plot(mean.index, mean, color=color, label=label, marker="o", markersize=4)
    ax.fill_between(mean.index, mean - sd, mean + sd, color=color, alpha=0.15, linewidth=0)


def _main(frame: pd.DataFrame) -> pd.DataFrame:
    return self_training(frame)[lambda f: f.experiment == MAIN]


def two_curves(frame: pd.DataFrame) -> plt.Figure:
    run = _main(frame)
    control = frame[(frame.experiment == MAIN) & (frame.kind == "control")].test_accuracy
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    _band(ax, run, "test_accuracy", BLUE, "Test accuracy")
    _band(ax, run, "pseudo_accuracy_accepted", ORANGE, "Pseudo-label accuracy, accepted")
    _band(ax, run, "pseudo_accuracy_pool", AQUA, "Pseudo-label accuracy, whole pool")
    ax.axhline(100 * control.mean(), color=GREY, linestyle="--", linewidth=1.5)
    ax.annotate(
        "control: same M, real labels",
        (run["round"].max(), 100 * control.mean()),
        xytext=(0, 4), textcoords="offset points", ha="right", color=MUTED, fontsize=9,
    )  # fmt: skip
    ax.set(xlabel="Round", ylabel="Accuracy (%)", title="Measure both curves (tau = 0.95)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=3, fontsize=9)
    return fig


def confirmation_bias(frame: pd.DataFrame) -> plt.Figure:
    run = _main(frame)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4))
    _band(left, run, "signal_mean_confidence", BLUE, "Mean confidence on the pool")
    _band(left, run, "pseudo_accuracy_accepted", ORANGE, "Accuracy of accepted labels")
    _band(left, run, "pseudo_accuracy_pool", AQUA, "Accuracy of all pool labels")
    left.set(xlabel="Round", ylabel="%", title="Confidence against correctness")
    _band(right, run, "error_accepted_repeat", ORANGE, "Error was accepted")
    _band(right, run, "error_rejected_repeat", GREY, "Error was rejected")
    right.set(
        xlabel="Round", ylabel="Same wrong label again (%)", title="Errors that were trained on"
    )
    for ax in (left, right):
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=9)
    return fig


def class_skew(frame: pd.DataFrame) -> plt.Figure:
    run = _main(frame)
    names, y = class_names(frame), np.arange(10)
    stack = lambda part, col: np.array(part[col].tolist(), dtype=float)  # noqa: E731
    first, last = run[run["round"] == 1], final_rounds(run)
    base = run[run["round"] == 0]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
    for offset, part, color, label in (
        (-0.2, first, "#84b9f3", "Round 1"),
        (0.2, last, BLUE, "Final round"),
    ):
        values = stack(part, "accepted_per_class")
        left.barh(
            y + offset, values.mean(0), 0.36, xerr=values.std(0, ddof=1), color=color,
            label=label, error_kw={"ecolor": MUTED, "elinewidth": 1},
        )  # fmt: skip
    left.set(yticks=y, xlabel="Accepted pseudo-labels", title="Acceptance per predicted class")
    left.set_yticklabels(names, color=INK)
    left.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=2, fontsize=9)
    left.invert_yaxis()
    change = 100 * (stack(last, "test_recall_per_class") - stack(base, "test_recall_per_class"))
    mean = change.mean(0)
    right.barh(
        y, mean, 0.5, xerr=change.std(0, ddof=1), color=np.where(mean < 0, "#ec4647", BLUE),
        error_kw={"ecolor": MUTED, "elinewidth": 1},
    )  # fmt: skip
    right.axvline(0, color=MUTED, linewidth=1)
    right.set(
        xlabel="Change in test recall, final − round 0 (points)", title="Who gains, who loses"
    )
    for ax in (left, right):
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def threshold_sweep(frame: pd.DataFrame) -> plt.Figure:
    names = _experiments(frame, "core")
    ramp = matplotlib.colors.LinearSegmentedColormap.from_list("tau", TAU_RAMP)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9))
    panels = [
        ("test_accuracy", "Test accuracy (%)", 100),
        ("gap_delta_acc", "Measured gap Δacc (points)", 100),
        ("signal_acceptance_rate", "Share of the pool accepted (%)", 100),
    ]
    for ax, (column, title, scale) in zip(axes, panels, strict=True):
        for i, name in enumerate(names):
            run = self_training(frame)[lambda f, name=name: f.experiment == name]
            color = ramp(i / max(1, len(names) - 1))
            _band(ax, run, column, color, f"tau = {run.tau.iloc[0]:g}", scale)
        ax.set(xlabel="Round", title=title)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=len(names), fontsize=9)
    return fig


def filter_shootout(frame: pd.DataFrame) -> plt.Figure:
    summary = run_summary(frame)[lambda f: f.tier == "extension"]
    control = frame[(frame.kind == "control") & (frame.tier == "extension")].test_accuracy
    order = [f for f in FILTER_ORDER if f in set(summary["filter"])]
    order.sort(key=lambda f: summary[summary["filter"] == f].final.mean(), reverse=True)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, column, scale in ((left, "auroc_mean", 1), (right, "final", 100)):
        for i, name in enumerate(order):
            values = scale * summary[summary["filter"] == name][column]
            ax.scatter(values, [i] * len(values), s=26, color="#9dc8f7", zorder=2)
            ax.scatter(
                values.mean(), i, s=80, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3
            )
    left.set_yticks(range(len(order)), order, color=INK)
    left.invert_yaxis()
    left.set(xlabel="AUROC, mean over rounds", title="How well the filter verifies")
    left.axvline(0.5, color=GREY, linestyle="--", linewidth=1.5)
    base = 100 * summary.groupby("seed").round0.first().mean()
    right.axvline(base, color=GREY, linestyle="--", linewidth=1.5)
    right.axvline(100 * control.mean(), color=GREY, linestyle="--", linewidth=1.5)
    for x, text in ((base, "round 0"), (100 * control.mean(), "control")):
        right.annotate(
            text, (x, 0.0), xycoords=("data", "axes fraction"), xytext=(4, 5),
            textcoords="offset points", color=MUTED, fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )  # fmt: skip
    right.set(xlabel="Final test accuracy (%)", title="What it buys, same 20,000 per round")
    right.margins(x=0.1)
    fig.text(0.01, -0.02, "Large dot: mean. Small dots: the three seeds.", color=MUTED, fontsize=9)
    fig.tight_layout()
    return fig


def gap_vs_outcome(frame: pd.DataFrame) -> plt.Figure:
    summary = run_summary(frame)
    groups = [
        (summary["filter"] == "random", AQUA, "s", "Random, k = 20,000"),
        (
            (summary.tier == "extension") & (summary["filter"] != "random"),
            BLUE, "o", "Seven real filters, k = 20,000",
        ),
        (summary.tier == "core", ORANGE, "D", "Threshold sweep"),
    ]  # fmt: skip
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    for ax, column, scale in ((left, "delta_mean", 100), (right, "skew_entropy_mean", 1)):
        for mask, color, marker, label in groups:
            s = summary[mask]
            ax.scatter(
                scale * s[column], 100 * s.gain, s=50, color=color, marker=marker,
                edgecolor="white", linewidth=1, label=label,
            )  # fmt: skip
        ax.axhline(0, color=MUTED, linewidth=1)
    left.set(
        xlabel="Purity: mean measured gap Δacc (points)",
        ylabel="Final gain over round 0 (points)",
        title="H1: larger gap, larger gain?",
    )
    right.set(
        xlabel="Coverage: mean class entropy of the accepted set",
        title="Exploratory: class coverage",
    )
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncols=3, fontsize=9)
    fig.tight_layout()
    return fig


def early_warning(frame: pd.DataFrame) -> plt.Figure:
    runs = self_training(frame)[lambda f: f["round"] > 0]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), sharey=True)
    panels = [
        ("signal_prediction_agreement", "Prediction agreement (%)", 100),
        ("signal_mean_confidence", "Mean confidence (%)", 100),
        ("signal_accepted_class_entropy", "Entropy of accepted classes", 1),
    ]
    for ax, (column, label, scale) in zip(axes, panels, strict=True):
        for tier, color, marker, name in (
            ("extension", BLUE, "o", "Filter shootout"),
            ("core", ORANGE, "D", "Threshold sweep"),
        ):
            part = runs[runs.tier == tier].dropna(subset=[column])
            ax.scatter(
                scale * part[column].astype(float),
                100 * part.pseudo_accuracy_accepted.astype(float),
                s=26, color=color, marker=marker, edgecolor="white", linewidth=0.5, label=name,
            )  # fmt: skip
        ax.set(xlabel=label)
    axes[0].set(ylabel="Accuracy of accepted labels (%)")
    axes[0].set_title("Label-free signals against the hidden truth, every round of every run")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=2, fontsize=9)
    fig.tight_layout()
    return fig


CORE_FIGURES = {
    "two_curves": two_curves,
    "confirmation_bias": confirmation_bias,
    "class_skew": class_skew,
    "threshold_sweep": threshold_sweep,
}
EXTENSION_FIGURES = {
    "filter_shootout": filter_shootout,
    "gap_vs_outcome": gap_vs_outcome,
    "early_warning": early_warning,
}


def save(figure: plt.Figure, path: Path) -> None:
    figure.savefig(path, facecolor="white")
    plt.close(figure)
