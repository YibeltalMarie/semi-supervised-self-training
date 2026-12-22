"""Runs experiments over seeds and stores raw results.

Layout: ``<results>/raw/<experiment>/seed_<s>.json``. A file is written only when its run is
complete, and existing files are skipped, so an interrupted suite resumes where it stopped.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import torch

from selftrain.config import ExperimentConfig, SuiteConfig
from selftrain.controls.real_label_control import run_control
from selftrain.data.raw import dataset_info, download
from selftrain.data.splits import Split, make_split
from selftrain.experiments.provenance import provenance
from selftrain.filters.acceptance import build_acceptance
from selftrain.filters.base import FilterContext
from selftrain.filters.registry import build_filter
from selftrain.loop.controller import self_train
from selftrain.measurement.recorder import Recorder
from selftrain.models.networks import resolve_device
from selftrain.training.trainer import Trainer

CONTROL_SUFFIX = "__control"


def result_path(results: Path, name: str, seed: int) -> Path:
    return results / "raw" / name / f"seed_{seed}.json"


def setup_run(cfg: ExperimentConfig, seed: int) -> tuple[Split, Trainer, torch.device]:
    torch.set_num_threads(cfg.runtime.num_threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    device = resolve_device(cfg.runtime.device)
    trainer = Trainer(cfg.model, cfg.train, dataset_info(cfg.data.dataset), device)
    return make_split(cfg.data, seed), trainer, device


def run_self_training(cfg: ExperimentConfig, seed: int, results: Path) -> None:
    started = time.perf_counter()
    split, trainer, device = setup_run(cfg, seed)
    meta = provenance(device)
    acceptance = build_acceptance(cfg.acceptance)
    filter_ = build_filter(cfg.filter, FilterContext(split, trainer, acceptance, seed))
    recorder = Recorder.load(cfg.data, split.pool_indices, cfg.train.eval_batch_size)

    rounds = []
    for state in self_train(split, trainer, filter_, acceptance, cfg.stopping, seed):
        # One-way street: the record goes to the log and never back into the loop.
        rounds.append(recorder.record(state))
        _log(cfg.name, seed, rounds[-1])
    _save(cfg, seed, results, cfg.name, "self_training", rounds, split, meta, started)


def run_matched_control(cfg: ExperimentConfig, seed: int, results: Path) -> None:
    """Control whose M equals the accepted count of the finished run ``cfg.name``."""
    started = time.perf_counter()
    reference = json.loads(result_path(results, cfg.name, seed).read_text())
    last = reference["rounds"][-1]
    split, trainer, device = setup_run(cfg, seed)
    meta = provenance(device)
    row = run_control(cfg.data, split, trainer, last["n_accepted"], last["round"], seed)
    _log(cfg.name + CONTROL_SUFFIX, seed, row)
    _save(cfg, seed, results, cfg.name + CONTROL_SUFFIX, "control", [row], split, meta, started)


def run_suite(
    suite: SuiteConfig,
    configs: dict[str, ExperimentConfig],
    results: Path,
    jobs: int = 1,
    force: bool = False,
) -> None:
    """Run every experiment, then the controls that depend on their accepted counts."""
    for name, root in {(c.data.dataset, c.data.root) for c in configs.values()}:
        download(name, root)
    runs = [(cfg, seed) for seed in suite.seeds for cfg in configs.values()]
    controls = [(configs[name], seed) for seed in suite.seeds for name in suite.controls_for]
    _run_all(run_self_training, runs, "", results, jobs, force)
    _run_all(run_matched_control, controls, CONTROL_SUFFIX, results, jobs, force)


def _run_all(
    task: Callable[[ExperimentConfig, int, Path], None],
    items: list[tuple[ExperimentConfig, int]],
    suffix: str,
    results: Path,
    jobs: int,
    force: bool,
) -> None:
    pending = [
        (cfg, seed)
        for cfg, seed in items
        if force or not _is_current(cfg, result_path(results, cfg.name + suffix, seed))
    ]
    print(f"{len(pending)} of {len(items)} runs to do{' (controls)' if suffix else ''}", flush=True)
    if jobs == 1:
        for cfg, seed in pending:
            task(cfg, seed, results)
        return
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
        for future in as_completed([pool.submit(task, c, s, results) for c, s in pending]):
            future.result()


def _is_current(cfg: ExperimentConfig, path: Path) -> bool:
    """True if ``path`` holds a result for exactly this configuration."""
    if not path.exists():
        return False
    if json.loads(path.read_text())["config"] != cfg.model_dump(mode="json"):
        raise RuntimeError(
            f"{path} was produced by a different configuration. "
            "Use --force to overwrite it, or another --results directory."
        )
    return True


def _save(
    cfg: ExperimentConfig,
    seed: int,
    results: Path,
    name: str,
    kind: str,
    rounds: list[dict[str, Any]],
    split: Split,
    meta: dict[str, Any],
    started: float,
) -> None:
    payload = {
        "name": name,
        "kind": kind,
        "seed": seed,
        "provenance": meta | {"wall_seconds": round(time.perf_counter() - started, 1)},
        "split": {
            "seed_size": len(split.labelled),
            "pool_size": len(split.pool_images),
            "seed_indices": split.seed_indices.tolist(),
        },
        "config": cfg.model_dump(mode="json"),
        "rounds": rounds,
    }
    path = result_path(results, name, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(payload, indent=1))
    partial.replace(path)


def _log(name: str, seed: int, row: dict[str, Any]) -> None:
    # Progress only. Accuracies are deliberately not printed while a suite is running, so
    # that nobody is tempted to adjust a setting half-way through (R-QUA-2).
    accepted = row.get("n_accepted", row.get("n_real_labels_added", 0))
    print(f"[{name} seed={seed}] round {row['round']}: M={accepted}", flush=True)
