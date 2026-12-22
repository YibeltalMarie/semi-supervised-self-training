"""R-QUA-1: structure and behaviour both show that ground truth stays out of training."""

import dataclasses

import torch

from selftrain.config import FilterConfig, StoppingConfig
from selftrain.data.splits import Split
from selftrain.filters.acceptance import TopK
from selftrain.filters.registry import build_filter
from selftrain.loop.controller import self_train
from selftrain.measurement.oracle import Oracle
from selftrain.measurement.recorder import Recorder
from selftrain.quarantine import find_violations


def test_source_code_has_no_violation():
    assert find_violations() == []


def test_checker_catches_direct_and_indirect_leaks(tmp_path):
    files = {
        "loop/controller.py": "from selftrain.helpers import x\n",
        "helpers.py": "def f():\n    from selftrain.measurement.oracle import Oracle\n",
        "measurement/oracle.py": "",
        "filters/cheat.py": "from selftrain.data import raw\nraw.read_labels\n",
        "data/raw.py": "def read_labels(): ...\n",
    }
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
    report = "\n".join(find_violations(tmp_path))
    assert "loop.controller -> helpers -> measurement.oracle" in report
    assert "helpers imports the Oracle" in report
    assert "filters.cheat uses read_labels" in report


def test_split_exposes_only_seed_labels():
    names = {f.name for f in dataclasses.fields(Split)}
    assert names == {"labelled", "pool_images", "seed_indices", "pool_indices", "num_classes"}


def test_scrambled_ground_truth_changes_no_decision(cfg, split, trainer, ctx):
    """Corrupt every withheld label: measurements must move, decisions must not."""
    truth = Oracle.load(cfg.data, split.pool_indices)
    scrambled = Oracle(
        (truth.pool_labels + 1) % 10, truth.test_images, (truth.test_labels + 1) % 10
    )
    outcomes = []
    for oracle in (truth, scrambled):
        recorder = Recorder(oracle, 1000)
        filter_ = build_filter(FilterConfig(name="learned"), ctx)
        states, rows = [], []
        for state in self_train(
            split, trainer, filter_, TopK(100), StoppingConfig(max_rounds=2), seed=0
        ):
            rows.append(recorder.record(state))
            states.append(state)
        outcomes.append((states, rows))
    (states_a, rows_a), (states_b, rows_b) = outcomes
    for a, b in zip(states_a[1:], states_b[1:], strict=True):
        assert torch.equal(a.accepted, b.accepted)
        assert torch.equal(a.proposals.probs, b.proposals.probs)
        assert a.stagnated == b.stagnated
    assert rows_a[-1]["test_accuracy"] != rows_b[-1]["test_accuracy"]
