# Requirements traceability

Every T1 and T2 requirement of SRS-ST-001 and where it is met.

| ID | Where | How it is verified |
|---|---|---|
| R-DAT-1 | `data/splits.py` | `test_split_is_balanced_disjoint_and_deterministic`; `split` block of each raw file |
| R-DAT-2 | Report §3 "Seed size" | Section present |
| R-MOD-1 | `models/networks.py`, `Trainer.fit` | No weight file is ever loaded |
| R-LOOP-1 | `loop/controller.py` | Four marked steps; `test_rounds_and_training_set_sizes` |
| R-LOOP-2 | `assert_seed_retained`, run every round | `test_missing_seed_is_detected` |
| R-LOOP-3 | Report §3 "Restart from scratch" | Section present |
| R-FLT-1 | `filters/softmax.py`, `filters/acceptance.py` | `test_default_filter_accepts_only_above_tau` |
| R-FLT-2 | Report §3 "What goes back in" | Section present |
| R-STP-1 | `loop/stopping.py` | Takes `Signals` only; `test_stagnation_rule_waits_for_patience` |
| R-QUA-1 | `quarantine.py`, `measurement/oracle.py` | `selftrain check-quarantine`; `tests/test_quarantine.py` |
| R-QUA-2 | `experiments/tuning.py`, `configs/base.yaml` | Git history; tuning module is inside the import check |
| R-MET-1 to 3 | `measurement/recorder.py` | `test_suite_logs_required_metrics_matches_control_and_resumes` |
| R-SEED-1 | `configs/suites/*.yaml` | `test_every_suite_loads_and_uses_three_seeds` |
| R-CTL-1 | `controls/real_label_control.py` | M is read from the compared run; asserted in `test_runner.py` |
| R-CTL-2 | Report §4 | One table |
| R-FAIL-1 | `configs/core/tau_*.yaml` | `test_threshold_sweep_changes_only_tau` |
| R-FAIL-2 | Report §5 | Criterion B2, fixed in advance, is met at tau = 0.95 and 0.999 |
| R-PRED-1 | `docs/PREDICTIONS.md` | Its commit comes before the start time of every raw file |
| R-EVD-1, 2 | Report §6 | Figures and tables from the logs |
| R-DOC-1, 2 | Report §2 | Section present |
| R-DOC-3 | Report §3, last paragraph | Section present |
| R-EXT-1 | `configs/extension/`, report §7 | `test_shootout_changes_only_the_filter` |
| R-EXT-2 | `gap_delta_acc`, `gap_auroc` in every raw file | `test_auroc_matches_the_pairwise_definition_including_ties` |
| R-EXT-3 | Report §7, H1 | Scatter plot and correlation table |
| R-EXT-4 | `loop/signals.py`, report §8 | Correlation table |
| R-EXT-5 | `filters/learned.py` | In the shootout |
| R-EXT-6 | `CoTrainingFilter` in `filters/multi_model.py` | In the shootout |
| NFR-REP-1 | `experiments/provenance.py`, `requirements.txt` | `test_loop_is_reproducible` |
| NFR-REP-2, NFR-INT-2 | `reporting/` | Tables and figures built from `results/raw` only |
| NFR-COM-1 | `selftrain time` | `results/timing/round_timing.json` (on CPU; repeat on the T4) |
| NFR-PRE-1 | `notebooks/demo.ipynb`, part 1 | Runs from saved results |

T3 (R-STR-1 to 4) is not implemented yet.
