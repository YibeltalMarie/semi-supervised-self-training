import json

import pytest

from selftrain.config import SuiteConfig
from selftrain.experiments.runner import run_suite


@pytest.fixture
def suite(cfg):
    cfg = cfg.model_copy(update={"stopping": cfg.stopping.model_copy(update={"max_rounds": 2})})
    return SuiteConfig(name="t", seeds=[0], experiments=[], controls_for=["smoke"]), {"smoke": cfg}


def test_suite_logs_required_metrics_matches_control_and_resumes(suite, tmp_path):
    run_suite(*suite, tmp_path)
    run_file = tmp_path / "raw/smoke/seed_0.json"
    run = json.loads(run_file.read_text())
    last = run["rounds"][-1]
    # C-8: the four measurements the assignment requires every round.
    for key in ("test_accuracy", "pseudo_accuracy_accepted", "n_accepted", "accepted_per_class"):
        assert last[key] is not None
    assert sum(last["accepted_per_class"]) == last["n_accepted"]
    assert last["training_size"] == 100 + last["n_accepted"]

    control = json.loads((tmp_path / "raw/smoke__control/seed_0.json").read_text())
    assert control["rounds"][0]["n_real_labels_added"] == last["n_accepted"]

    modified = run_file.stat().st_mtime_ns
    run_suite(*suite, tmp_path)
    assert run_file.stat().st_mtime_ns == modified

    changed = suite[1]["smoke"].model_copy(update={"description": "edited"})
    with pytest.raises(RuntimeError, match="different configuration"):
        run_suite(suite[0], {"smoke": changed}, tmp_path)
