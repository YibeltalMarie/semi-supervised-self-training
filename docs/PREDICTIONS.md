# Predictions, written before the experiments

R-PRED-1. This file is committed **before** any self-training run exists on Fashion-MNIST.
The commit that adds it precedes the commit that adds `results/raw`, and every raw result
stores its own start time and the Git commit it ran from. The file is not edited afterwards;
outcomes are discussed in `docs/REPORT.md`.

Known when writing: the code, the timing of one round, and cross-validation accuracy on the
labelled seed. Unknown: every pool, test, sweep and shootout result.

## What counts as "breaks"

Fixed here so that the definition cannot be fitted to the outcome.

- **B1, no benefit (primary):** mean final test accuracy is not above the round-0 mean.
- **B2, class collapse (secondary):** mean final recall of some class is at least 10 points
  below its round-0 value.

If no setting of the sweep meets B1 or B2, the sweep is extended to more extreme thresholds
(R-FAIL-2), and the extension is reported as an extension.

## Threshold sweep (tau = 0.5, 0.95, 0.999)

| | Lowering tau to 0.5 | Raising tau to 0.999 |
|---|---|---|
| Accepted | Over 90 % of the pool | Under half of what tau = 0.95 accepts in round 1 |
| Pseudo-label accuracy | Close to pool accuracy | Highest of the three |
| Measured gap (delta-acc) | Under 3 points: almost no filter | Largest of the three |
| Class skew | Small, because nearly everything enters | Largest, because hard classes rarely clear the bar |
| Final test accuracy | About round 0 (within 1.5 points): the model relearns its own error rate | Above tau = 0.5 but below tau = 0.95: clean labels, but easy and few |

**P1.** tau = 0.5 is the setting that breaks, by B1.
**P2.** tau = 0.95 gives the best final accuracy.
**P3.** In every setting, mean confidence rises over rounds, and acceptance therefore grows
even though tau is fixed.
**P4.** Pseudo-label accuracy of the accepted set falls between round 1 and the last round.
**P5.** The matched real-label control beats self-training in every setting by at least 5 points.

## Filter shootout (every filter accepts 20,000 per round)

**P6 (H2).** Ensemble agreement and augmentation consistency have a higher round-1 AUROC than
confidence, because each brings evidence that one softmax vector does not contain.
**P7.** Confidence, margin and entropy are within 0.02 AUROC of one another.
**P8.** Random acceptance has AUROC 0.5, gap 0, and the lowest final accuracy.
**P9.** The learned verifier does not beat confidence by a clear margin: about 100 training
rows are too few.
**P10 (H1).** Across runs, a larger mean gap goes with a larger final gain (rank correlation
above 0.5).

## Label-free signals

**P11 (H4).** Round-to-round prediction agreement tracks pseudo-label accuracy better than mean
confidence does; mean confidence points the wrong way (rises while accuracy falls).
