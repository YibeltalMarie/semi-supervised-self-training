# Architecture

```mermaid
flowchart LR
  subgraph training path
    S[data.splits<br/>seed + unlabelled pool] --> L[loop.controller]
    T[training.trainer] --> L
    F[filters.*] --> L
    A[filters.acceptance] --> L
  end
  L -- yields RoundState --> R[experiments.runner]
  R --> M[measurement.recorder]
  O[(measurement.oracle<br/>withheld labels)] --> M
  O --> C[controls<br/>real-label baseline]
  M --> J[(results/raw/*.json)]
  C --> J
  J --> P[reporting<br/>tables, figures]
```

| Component in the specification | Module |
|---|---|
| Data module | `selftrain.data` (`raw` reads files, `splits` builds the seed and pool) |
| Model | `selftrain.models.networks` |
| Trainer | `selftrain.training.trainer.Trainer.fit`, the only place weights change |
| Filter interface | `selftrain.filters.base.Filter` and `selftrain.filters.acceptance` |
| Loop controller | `selftrain.loop.controller.self_train` |
| Oracle | `selftrain.measurement.oracle` |
| Metrics module | `selftrain.measurement` |
| Experiment runner | `selftrain.experiments.runner` |
| Reporting module | `selftrain.reporting` |

## How the quarantine is enforced

1. **No channel in.** `Split` has no field for pool or test labels, and no filter hook has a
   parameter that could carry one.
2. **No channel back.** `self_train` is a Python generator. It yields each finished round and
   receives nothing, so the caller's measurements cannot influence the next round.
3. **Checked imports.** `selftrain check-quarantine` parses the source and follows every import
   chain. It fails if a training-path module reaches the Oracle, even indirectly or from inside
   a function, and if anything but `data.splits` and the Oracle uses `read_labels`.
4. **Checked behaviour.** A test corrupts every withheld label and asserts that predictions,
   accepted sets and stopping signals are identical while the measured accuracy changes.

`data.splits` has to read the training labels once in order to label the seed. It plays the
annotator, and drops everything else.

`controls` is the declared exception: it trains on real pool labels because that is what a
control is. Nothing on the training path imports it.

## Adding a filter

Subclass `Filter`, implement `score` (higher = more trusted), add one line to
`filters/registry.py`, allow the name in `FilterConfig`, and add a config file. Use `prepare`
or `after_commit` if the verifier needs its own model.

## Adding a dataset (for the CIFAR-10 stretch goal)

Extend `_INFO`, `read_images` and `read_labels` in `data/raw.py` and allow the name in
`DataConfig`. The network takes its input shape from `DatasetInfo`.
