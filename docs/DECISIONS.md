# Design decisions

These close the open decisions in Section 11 of the specification. All were made before any
pool or test result existed; Git history shows the order.

| ID | Decision | Why |
|---|---|---|
| OD-1 | Fashion-MNIST, checksum-verified | Small enough for the compute budget, yet it has genuinely confusable classes (shirt, T-shirt, pullover, coat). MNIST would leave too few errors to study. |
| OD-2 | 100 labels, 10 per class | See "Seed size" in the report. |
| OD-3 | CNN: 5×5 conv (16, stride 2), 3×3 conv (32), pool, 128 units, 207k parameters | Width and stride were set by timing a round, not by accuracy. |
| OD-4 | tau = 0.95; sweep 0.5 / 0.95 / 0.999 | 0.95 is the conventional value. The sweep runs from "almost no filter" to "almost nothing passes". |
| OD-5 | Fixed cap of 8 rounds; a label-free stagnation check is evaluated and logged every round | The cap uses no information at all. Letting the check end runs would give seeds curves of different length, so it is logged and judged afterwards. Set `enforce_stagnation: true` to make it stop the loop. |
| OD-6 | Hard labels, equal weights, union with the seed | The setting that exposes the filter most clearly: soft labels or weights would let confidence act a second time, after the filter. It is also the setting in Lee (2013). |
| OD-7 | Restart from scratch each round | A continued model starts from weights that already encode its earlier errors. Restarting means that a round's result depends only on that round's data. |

## Further choices

- **Fixed step budget (600).** Every model gets the same number of updates whatever the size of
  its training set. With a fixed number of epochs, larger accepted sets would also mean longer
  training.
- **Accepted set rebuilt each round.** The whole pool is relabelled and refiltered, so a label
  can leave the training set if the model changes its mind.
- **No training augmentation.** It keeps the baseline simple and makes the consistency filter
  meaningful: its invariances are knowledge the generator does not have.
- **k = 20,000 in the shootout.** A third of the pool: large enough that filters must
  disagree, small enough that a clean subset of that size should exist.
- **A random filter in the shootout.** It has zero gap by construction and shows what the loop
  does when verification adds nothing.
- **Learning rate and dropout.** Chosen by 5-fold cross-validation on the labelled seed alone
  (`selftrain tune`, output in `results/tuning/seed_cv.json`). The candidates differ by about
  3 points on 300 held-out predictions, so this is a mild preference, not a strong one.
- **Class-balanced seed.** Ten labels per class uses the knowledge that classes are equally
  frequent. The loop itself never uses that prior.
- **float64 softmax.** Overfitted networks reach a probability of exactly 1.0 in float32, which
  would leave top-k choosing between thousands of ties.
