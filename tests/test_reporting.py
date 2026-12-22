from selftrain.config import SuiteConfig
from selftrain.experiments.runner import run_suite
from selftrain.reporting.build import build_report, fill_tables
from selftrain.reporting.tables import pct, points


def test_mean_and_spread_formatting():
    assert pct([0.5, 0.6, 0.7]) == "60.0 ± 10.0"
    assert points([0.01, 0.03, None]) == "+2.0 ± 1.4"


def test_tables_are_replaced_between_markers_only():
    text = "a\n<!-- table:x -->\nold\n<!-- end -->\nb\n<!-- table:y -->\nkeep\n<!-- end -->\n"
    out = fill_tables(text, {"x": "new"})
    assert "new" in out and "old" not in out and "keep" in out
    assert fill_tables(out, {"x": "new"}) == out


def test_core_report_builds_from_raw_logs(cfg, tmp_path):
    acceptance = cfg.acceptance.model_copy(update={"tau": 0.3})
    stopping = cfg.stopping.model_copy(update={"max_rounds": 2})
    run = cfg.model_copy(
        update={
            "name": "tau_medium", "tier": "core", "acceptance": acceptance, "stopping": stopping
        }
    )  # fmt: skip
    suite = SuiteConfig(name="t", seeds=[0, 1], experiments=[], controls_for=["tau_medium"])
    run_suite(suite, {"tau_medium": run}, tmp_path)
    build_report(tmp_path, tmp_path / "absent.md")
    assert (tmp_path / "tables/core_comparison.csv").exists()
    assert (tmp_path / "figures/two_curves.png").stat().st_size > 0
