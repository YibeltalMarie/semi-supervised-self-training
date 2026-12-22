# Measuring the Gap

A self-training system written from scratch in PyTorch. An image classifier labels its own unlabelled
data, decides which labels to trust, and retrains. The study measures how good that *decision* is, not
only how accurate the model ends up.

Built to specification SRS-ST-001 for the iCog Labs "Teaching Itself" assignment. The core (T1) and
extension (T2) tiers are complete; stretch (T3) is not started.

## Result in one table

Fashion-MNIST, 100 labels, three seeds, mean ± SD:

| | Test accuracy |
|---|---:|
| Round 0: 100 real labels | 70.5 ± 0.3 % |
| Self-training, confidence > 0.95 | 73.2 ± 0.6 % |
| Control: same number of labels, all real | 87.4 ± 0.1 % |

The central hypothesis, that a filter with a larger measured gap gives a better model, was **not**
supported. At an equal budget the strongest filters ended below round 0, because they starved the hard
classes. See the [report](docs/REPORT.md).

## Quick start

Python 3.10 or newer (3.12+ for the exact pins).

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e . --no-deps
pytest                                                # offline, about a minute
selftrain check-quarantine
```

On Colab, or to use library versions you already have, run `pip install -e ".[dev]"` instead.

## Reproduce

```bash
selftrain report                                      # tables and figures from the saved logs
selftrain time configs/suites/core.yaml               # time one round first
selftrain suite configs/suites/core.yaml      --results my_results --jobs 2
selftrain suite configs/suites/extension.yaml --results my_results --jobs 2
selftrain report --results my_results --document none
```

The dataset (30 MB) downloads on first use and its checksum is verified. On two CPU cores the core suite
takes about 15 minutes and the extension about an hour. On a GPU use `--jobs 1`. Finished runs are
skipped, so an interrupted suite resumes. A different device or library version changes the digits.

`notebooks/demo.ipynb` is the live demo. Part 1 needs neither a GPU nor a network.

## Layout

```text
configs/            one YAML file per experiment; suites/ group them with seeds and controls
src/selftrain/
  data/             raw files, labelled seed and unlabelled pool
  models/           small CNN and MLP
  training/         Trainer.fit, the only place weights change
  filters/          eight verifiers and the two acceptance rules
  loop/             the self-training loop, label-free signals, stopping rule
  measurement/      the Oracle and every metric that needs it
  controls/         the real-label baseline
  experiments/      runner, provenance, timing, seed-only tuning
  reporting/        tables and figures from raw logs
  quarantine.py     static check that training code cannot reach ground truth
tests/              unit tests and a behavioural leak test
results/raw/        one JSON file per run: config, provenance, every round
results/tables/     generated CSV
results/figures/    generated PNG
docs/               report, predictions, decisions, architecture, traceability, mentor Q&A
presentation/       slides, built from the results by scripts/build_slides.py
```

## Documents

- [Report](docs/REPORT.md)
- [Predictions, committed before the runs](docs/PREDICTIONS.md)
- [Design decisions](docs/DECISIONS.md)
- [Architecture and quarantine](docs/ARCHITECTURE.md)
- [Requirements traceability](docs/TRACEABILITY.md)
- [Mentor questions and answers](docs/MENTOR_QA.md)

## Authorship

The code, experiments and first drafts of the documents, predictions included, were produced with
Claude (Anthropic). Whoever presents the work should review it and be able to defend it.
