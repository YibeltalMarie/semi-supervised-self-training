# Measuring the Gap: a self-training system with measured verification quality

Specification SRS-ST-001. Dataset: Fashion-MNIST. All values are mean ± sample standard deviation
over seeds 0, 1 and 2. Tables are written into this file from `results/raw` by `selftrain report`;
none is typed by hand. With three seeds, no claim of statistical significance is made.

## 1. Summary

A small CNN starts with 100 labelled images, labels the other 59,900 itself, keeps the labels it
trusts, and retrains from scratch, eight times.

1. **Self-training helped a little; real labels helped a lot.** At tau = 0.95 accuracy rose from
   70.5 % to 73.2 %. The same number of *real* labels gives 87.4 %. More data was available; the
   quality of the labels was the limit.
2. **The central hypothesis (H1) is not supported.** Filters with a large measured gap did not
   produce larger gains. At an equal budget of 20,000 labels per round, seven real filters all
   finished *below* round 0, while accepting labels at random (gap zero) gained 2.3 points.
3. **The reason visible in the logs is class coverage.** The filters delivered labels that were
   about 95 % correct, but almost none for the hard classes. A clean set that leaves out Shirt and
   Coat teaches the model that they do not exist.
4. **The failure case broke at the opposite end from my prediction.** Low tau was harmless. High
   tau drove Shirt recall to zero in two of three seeds while overall accuracy kept rising.

Points 1, 2 and 4 are measured. Point 3 is an explanation found after seeing the results; it fits
them but has not been tested by an experiment of its own (Section 10).

## 2. The loop

```text
model = train(labelled_seed)                      # round 0 baseline
for round in 1..R:
    preds, scores = model.predict(pool)           # GENERATE
    accepted      = filter(preds, scores)         # VERIFY   (model-visible information only)
    data          = labelled_seed + accepted      # COMMIT   (the real seed is always kept)
    model         = train(data)                   # DISTILL  (from scratch)
    log(round, metrics(model, preds, accepted))   # reads the Oracle; training never does
    if stop_rule(model_visible_state): break      # label-free
```

Code: `src/selftrain/loop/controller.py`, with the four steps marked.

**The condition for self-improvement.** The assignment's condition is that *verifying must be
easier than generating*: the filter must pick a subset that is cleaner than the model's average
output. Otherwise it returns a random sample of what the model already believes. This study
measures that directly, as Δacc (accuracy of accepted labels minus accuracy of all pool labels)
and as AUROC (how well the score ranks right above wrong). The results in Section 7 suggest that
the condition is incomplete: the cleaner subset must also still *cover* the classes.

## 3. Design choices

**Seed size.** One hundred labels, ten per class, leave a model that is right about 70 % of the
time. That is good enough for its labels to carry information and bad enough for about 17,000 of
its pool labels to be wrong, so the filter has real work to do. With many more labels little would
be left to gain; with far fewer the first pseudo-labels would be mostly noise. Ten per class also
means that a class which stops receiving pseudo-labels is left with ten examples against thousands.

**Restart from scratch.** `train()` starts from a new random initialisation each round. A continued
model would begin from weights that already hold its earlier errors, so confirmation bias could come
from the weights or from the labels. Restarting leaves the labels as the only carrier.

**What goes back in.** Hard labels with equal weight. Soft labels or weighting would let confidence
act a second time after the filter and blur what the filter itself does.

**Stopping.** A fixed cap of eight rounds, which uses no information at all. A label-free stagnation
check is evaluated every round and reported in Section 8.

**Hyperparameters.** Learning rate and dropout were picked by cross-validation on the labelled seeds
alone (`results/tuning/seed_cv.json`). tau and k were fixed in advance. Every model gets the same 600
optimisation steps. Further choices are in [DECISIONS.md](DECISIONS.md).

**Why the model sees neither accuracy.** *Test accuracy* needs the test labels and *pseudo-label
accuracy* needs the withheld pool labels. The model has neither. What it does see is its own
confidence, its loss on the seed, agreement between its predictions, and how many labels it accepts
per class. Slide 22 of the deck asks why "only the first" (test accuracy) is visible to the model,
while slide 17 lists both as visible only to the experimenter. This report follows slide 17: test
accuracy is visible to *us* in an ordinary project, because a labelled test set normally exists.
Pseudo-label accuracy usually is not, since a real pool has no labels. Here we can measure it only
because we hid labels that we already had.

## 4. Does self-training help, or does data help?

The control trains on the seed plus M randomly drawn **real** labels, with M equal to the number of
pseudo-labels accepted in the last round of the run it is compared with. It shares that round's
initialisation and step budget. The two runs therefore differ in whether the added labels are real,
and in which images were added: the control draws at random, the filter does not.

<!-- table:core_comparison -->
| tau | M added | Round 0 (%) | Self-training (%) | Control, M real labels (%) | Self-training − round 0 | Control − self-training |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 | 59,545 ± 55 | 70.5 ± 0.3 | 72.5 ± 0.1 | 87.5 ± 0.4 | +2.0 ± 0.4 | +15.0 ± 0.4 |
| 0.95 | 53,661 ± 892 | 70.5 ± 0.3 | 73.2 ± 0.6 | 87.4 ± 0.1 | +2.7 ± 0.9 | +14.1 ± 0.5 |
| 0.999 | 47,153 ± 958 | 70.5 ± 0.3 | 73.3 ± 1.9 | 87.7 ± 0.2 | +2.8 ± 2.2 | +14.4 ± 1.9 |
<!-- end -->

Self-training beats round 0 at every threshold, by 2 to 3 points. The control beats self-training by
14 to 15 points. So extra images do help, and pseudo-labels recover only about one sixth of what the
same number of real labels would give.

<!-- table:per_round -->
| Round | Test acc. (%) | Pseudo-label acc., accepted (%) | Pseudo-label acc., pool (%) | Δacc (points) | AUROC | Accepted | Mean confidence (%) | Class entropy of accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 70.5 ± 0.3 | – | – | – | – | – | – | – |
| 1 | 71.5 ± 0.5 | 79.9 ± 1.0 | 71.1 ± 0.2 | +8.8 ± 0.8 | 0.797 ± 0.019 | 46,144 ± 794 | 94.0 ± 0.4 | 0.981 ± 0.007 |
| 2 | 72.0 ± 0.4 | 79.5 ± 0.4 | 72.0 ± 0.1 | +7.6 ± 0.4 | 0.796 ± 0.016 | 48,092 ± 414 | 94.8 ± 0.2 | 0.977 ± 0.012 |
| 3 | 72.3 ± 0.5 | 78.2 ± 0.9 | 72.6 ± 0.5 | +5.6 ± 0.6 | 0.787 ± 0.012 | 51,048 ± 857 | 96.2 ± 0.4 | 0.979 ± 0.012 |
| 4 | 72.6 ± 0.3 | 77.8 ± 1.0 | 72.9 ± 0.6 | +5.0 ± 0.6 | 0.788 ± 0.006 | 51,983 ± 803 | 96.6 ± 0.3 | 0.979 ± 0.014 |
| 5 | 72.7 ± 0.5 | 77.6 ± 0.9 | 73.1 ± 0.6 | +4.5 ± 0.4 | 0.782 ± 0.011 | 52,778 ± 712 | 97.0 ± 0.3 | 0.979 ± 0.015 |
| 6 | 73.0 ± 0.5 | 77.5 ± 1.1 | 73.3 ± 0.7 | +4.3 ± 0.7 | 0.780 ± 0.003 | 53,137 ± 1,035 | 97.1 ± 0.4 | 0.977 ± 0.016 |
| 7 | 73.2 ± 0.6 | 77.7 ± 1.0 | 73.4 ± 0.8 | +4.3 ± 0.4 | 0.786 ± 0.009 | 53,234 ± 750 | 97.2 ± 0.3 | 0.975 ± 0.019 |
| 8 | 73.2 ± 0.6 | 77.6 ± 1.0 | 73.6 ± 0.8 | +4.0 ± 0.5 | 0.777 ± 0.010 | 53,661 ± 892 | 97.4 ± 0.4 | 0.974 ± 0.020 |
<!-- end -->

![Test accuracy and pseudo-label accuracy per round](../results/figures/two_curves.png)

In each row, the pseudo-labels are those that went *into* that round and test accuracy is what came
*out*. The two curves move in opposite directions: test accuracy climbs while the accuracy of the
accepted labels falls from 79.9 % to 77.6 %.

## 5. Failure case: the acceptance threshold

One variable (tau), three settings, everything else fixed; a unit test checks that the three configs
differ in nothing else. "Breaks" was defined beforehand in [PREDICTIONS.md](PREDICTIONS.md):
**B1**, final accuracy not above round 0; **B2**, some class loses at least 10 points of recall.

<!-- table:threshold_sweep -->
| tau | Accepted, round 1 | Accepted, final | Pseudo acc., round 1 (%) | Pseudo acc., final (%) | Mean Δacc (points) | Final test acc. (%) | Gain (points) | Worst class change | Breaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 | 59,033 ± 137 | 59,545 ± 55 | 71.8 ± 0.3 | 73.3 ± 0.3 | +0.5 ± 0.0 | 72.5 ± 0.1 | +2.0 ± 0.4 | Shirt -5.1 | no |
| 0.95 | 46,144 ± 794 | 53,661 ± 892 | 79.9 ± 1.0 | 77.6 ± 1.0 | +5.5 ± 0.5 | 73.2 ± 0.6 | +2.7 ± 0.9 | Shirt -10.9 | B2 |
| 0.999 | 32,598 ± 1,003 | 47,153 ± 958 | 88.5 ± 1.7 | 81.4 ± 1.5 | +10.9 ± 0.7 | 73.3 ± 1.9 | +2.8 ± 2.2 | Shirt -22.9 | B2 |
<!-- end -->

![Threshold sweep](../results/figures/threshold_sweep.png)

**No setting breaks by B1. tau = 0.95 and tau = 0.999 break by B2, and Shirt is the class that goes.**

The mechanism, at tau = 0.999:

- After round 0 the model already finds Shirt hardest: recall is 20 to 32 %.
- In round 1 it accepts only 307 to 1,016 Shirt labels, against thousands for the easy classes.
- The retrained model sees few shirts and becomes less willing to predict one, so fewer clear the
  bar in the next round.
- In seeds 0 and 1 no Shirt label is accepted from round 3 on, and Shirt recall is below 0.1 % from
  that round. In seed 2 it falls more slowly, from 22 % to 6 %.

This is the spiral on slide 13. Overall accuracy *rises* during all of it, from 70.5 % to 73.3 %, so
anyone watching only that number would call the run a success. At tau = 0.95 the same thing happens
fully in seed 0 only; seeds 1 and 2 lose 3 and 9 points, so that verdict rests on fewer data.

At tau = 0.5 almost everything is accepted. There is hardly any filter, but there is also hardly any
selection against hard classes, and Shirt loses 5 points instead of 23.

The network is so overconfident that 0.999 is not strict: it still accepts over half of the pool in
round 1, where accepted labels are 88.5 % correct.

### Predictions against outcomes

| | Prediction | Outcome |
|---|---|---|
| P1 | tau = 0.5 breaks, by B1 | **Wrong.** It gained 2.0 points. The high settings broke instead, by B2 |
| P2 | tau = 0.95 is best | **Not supported.** 73.2 % against 73.3 % at 0.999, well within the spread |
| P3 | Confidence and acceptance rise in every setting | **Right** |
| P4 | Accuracy of accepted labels falls over rounds | **Right at 0.95 and 0.999, wrong at 0.5** (71.8 % to 73.3 %) |
| P5 | The control wins by at least 5 points everywhere | **Right**, by 14 to 15 |
| Low tau | Over 90 % accepted; gap under 3 points; final within 1.5 points of round 0 | First two right, last one **wrong** (+2.0) |
| High tau | Under half as many accepted as at 0.95 in round 1; largest gap; most skew; accuracy below 0.95 | Gap and skew right; acceptance **wrong** (71 %); accuracy **wrong** (a tie) |

I expected low tau to teach the model only its own error rate. It did better than that. One reading
is that the unlabelled *images* carry information even when their labels are the model's own: fitting
60,000 images forces a smoother decision rule than fitting 100. This was not tested separately.

## 6. Confirmation bias and class skew in these runs

![Confidence against correctness](../results/figures/confirmation_bias.png)

**Confirmation bias.** At tau = 0.95, mean confidence rises from 94.0 % to 97.4 % while accepted labels
become less accurate. Confidence on *wrong* pool labels rises too, from 87 % to 94 %.

The table follows every wrong label for one round. "Repeated" means that the retrained model gives the
same image the same wrong label again.

<!-- table:error_fate -->
| Run | Repeated if accepted (%) | Repeated if rejected (%) | Confidence shift if accepted | Confidence shift if rejected |
| --- | ---: | ---: | ---: | ---: |
| tau_low | 93.1 ± 0.4 | 47.3 ± 0.6 | -2.5 ± 0.2 | -3.4 ± 0.5 |
| tau_medium | 99.4 ± 0.1 | 71.0 ± 0.6 | -1.2 ± 0.1 | -10.0 ± 0.6 |
| tau_high | 99.9 ± 0.0 | 79.9 ± 0.9 | -0.1 ± 0.0 | -9.6 ± 0.7 |
| topk_random | 93.7 ± 0.3 | 89.9 ± 0.4 | -1.0 ± 0.4 | -3.9 ± 0.3 |
| topk_confidence | 100.0 ± 0.0 | 71.3 ± 2.3 | -0.0 ± 0.0 | -13.6 ± 2.4 |
| topk_margin | 100.0 ± 0.0 | 69.8 ± 2.9 | -0.0 ± 0.0 | -14.2 ± 1.0 |
| topk_entropy | 100.0 ± 0.0 | 69.8 ± 4.5 | -0.0 ± 0.0 | -14.1 ± 1.7 |
| topk_consistency | 99.5 ± 0.0 | 72.1 ± 2.0 | +3.2 ± 1.2 | -16.3 ± 2.3 |
| topk_ensemble | 100.0 ± 0.0 | 69.9 ± 3.6 | -0.0 ± 0.0 | -14.7 ± 2.4 |
| topk_learned | 99.9 ± 0.2 | 65.2 ± 2.9 | +2.7 ± 3.5 | -18.6 ± 6.9 |
| topk_cotraining | 100.0 ± 0.0 | 67.5 ± 3.1 | +0.4 ± 0.4 | -16.1 ± 2.4 |
<!-- end -->

Under a confidence filter the comparison is unfair, because accepted errors were the more confident
ones to begin with. The random filter removes that problem: chance decided which errors were trained
on. There, 93.7 % of trained-on errors came back against 89.9 % of the others, and confidence in them
held up better. The difference is about 4 points and has the same sign in all three seeds. So training
on an error does entrench it, but most errors would have come back anyway.

![Class skew](../results/figures/class_skew.png)

<!-- table:class_skew -->
| Class | Accepted, round 1 | Accepted, final | Accepted-label acc., final (%) | Recall, round 0 (%) | Recall, final (%) | Recall, control (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T-shirt/top | 4,308 ± 674 | 5,029 ± 664 | 79.4 ± 1.6 | 66.8 ± 8.5 | 68.1 ± 6.9 | 85.3 ± 1.7 |
| Trouser | 5,914 ± 75 | 5,900 ± 227 | 95.6 ± 3.1 | 94.9 ± 0.9 | 94.3 ± 0.3 | 96.9 ± 0.6 |
| Pullover | 4,896 ± 951 | 6,488 ± 694 | 54.8 ± 8.5 | 58.9 ± 5.7 | 66.3 ± 4.7 | 79.9 ± 2.4 |
| Dress | 4,905 ± 936 | 6,426 ± 755 | 72.8 ± 6.1 | 75.2 ± 6.2 | 81.7 ± 4.1 | 89.6 ± 0.4 |
| Coat | 3,813 ± 904 | 5,660 ± 2,019 | 57.3 ± 9.1 | 51.9 ± 2.5 | 58.7 ± 9.6 | 80.4 ± 0.7 |
| Sandal | 4,502 ± 186 | 5,142 ± 339 | 91.9 ± 3.6 | 78.1 ± 3.9 | 83.7 ± 7.9 | 96.5 ± 0.3 |
| Shirt | 1,855 ± 719 | 1,587 ± 1,417 | 37.4 ± 13.2 | 24.9 ± 6.1 | 14.0 ± 14.5 | 56.6 ± 2.0 |
| Sneaker | 5,005 ± 487 | 5,421 ± 485 | 83.5 ± 8.7 | 77.9 ± 4.7 | 79.2 ± 4.7 | 95.6 ± 1.2 |
| Bag | 4,451 ± 333 | 5,428 ± 227 | 95.2 ± 1.3 | 80.1 ± 4.6 | 89.5 ± 4.4 | 97.4 ± 0.2 |
| Ankle boot | 6,495 ± 305 | 6,579 ± 356 | 86.5 ± 3.7 | 96.7 ± 1.1 | 96.7 ± 1.0 | 95.5 ± 0.3 |
<!-- end -->

**Class skew.** At tau = 0.95 Shirt gets 1,587 accepted labels in the last round and only 37 % of
them are right; Trouser gets 5,900 at 96 %. The entropy of the whole class distribution hardly moves
(0.981 to 0.974), because one class out of ten can vanish without changing it much. Look at the worst
class, not only at an average.

---

# Extension results (T2)

## 7. Filter shootout at an equal budget

Every filter accepts exactly 20,000 labels per round, so only *which* labels are chosen differs.

<!-- table:filter_shootout -->
| Filter | AUROC, round 1 | AUROC, mean | Mean Δacc (points) | Pseudo acc., final (%) | Class entropy, round 1 | Class entropy, final | Final test acc. (%) | Gain (points) | vs confidence (points) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| random | 0.499 ± 0.001 | 0.500 ± 0.000 | -0.0 ± 0.1 | 73.2 ± 0.6 | 0.993 ± 0.003 | 0.989 ± 0.010 | 72.8 ± 0.5 | +2.3 ± 0.8 | +7.9 ± 3.5 |
| confidence | 0.797 ± 0.019 | 0.814 ± 0.018 | +27.6 ± 1.1 | 95.4 ± 2.1 | 0.868 ± 0.023 | 0.698 ± 0.024 | 64.9 ± 4.0 | -5.6 ± 4.3 | reference |
| margin | 0.796 ± 0.020 | 0.806 ± 0.016 | +27.1 ± 1.4 | 94.9 ± 3.4 | 0.868 ± 0.023 | 0.698 ± 0.029 | 66.9 ± 3.1 | -3.6 ± 3.4 | +2.0 ± 1.6 |
| entropy | 0.798 ± 0.019 | 0.812 ± 0.020 | +26.9 ± 1.6 | 94.8 ± 3.2 | 0.868 ± 0.023 | 0.694 ± 0.023 | 65.2 ± 1.2 | -5.3 ± 1.5 | +0.3 ± 3.3 |
| consistency | 0.669 ± 0.008 | 0.573 ± 0.023 | +7.4 ± 3.0 | 31.4 ± 5.2 | 0.858 ± 0.019 | 0.074 ± 0.128 | 15.8 ± 9.9 | -54.7 ± 10.2 | -49.1 ± 6.0 |
| ensemble | 0.810 ± 0.030 | 0.822 ± 0.017 | +27.0 ± 2.7 | 95.7 ± 2.5 | 0.872 ± 0.031 | 0.725 ± 0.036 | 66.6 ± 2.8 | -3.9 ± 3.1 | +1.7 ± 1.2 |
| learned | 0.789 ± 0.026 | 0.808 ± 0.037 | +25.7 ± 3.0 | 94.4 ± 1.2 | 0.869 ± 0.021 | 0.772 ± 0.040 | 64.6 ± 0.5 | -5.9 ± 0.6 | -0.3 ± 3.9 |
| cotraining | 0.781 ± 0.018 | 0.805 ± 0.010 | +26.8 ± 0.5 | 93.5 ± 0.8 | 0.859 ± 0.009 | 0.722 ± 0.021 | 64.3 ± 1.2 | -6.2 ± 1.5 | -0.6 ± 2.8 |
<!-- end -->

<!-- table:shootout_control -->
| Reference | Test acc. (%) |
| --- | ---: |
| Round 0 | 70.5 ± 0.3 |
| Control: seed + 20,000 real | 87.2 ± 0.5 |
<!-- end -->

![Filter shootout](../results/figures/filter_shootout.png)

- **Random acceptance is the only filter that ends above round 0.** The others collect far cleaner
  labels (about 95 % correct against 73 %) and still make the model worse.
- **What they lack is coverage.** Class entropy of the accepted set falls to about 0.7, against 0.99
  for random. With confidence filtering in seed 0, Coat and Shirt receive nothing from round 2 and
  Pullover nothing from round 4.
- **Confidence, margin and entropy are nearly the same filter** in round 1 (AUROC 0.796 to 0.798).
- **The learned verifier and co-training do not beat confidence.** The verifier has 100 training
  rows. The co-training peer is an MLP that is trained on the same 100 labels.
- **Augmentation consistency collapsed**, to one class in two seeds. This was checked for a bug, and
  the augmentation does what it should. The models are trained *without* augmentation, so a mirrored
  boot is a shape they have never seen: on mirrored images the seed-0 baseline calls almost nothing
  an ankle boot (`scripts/diagnose_consistency.py`). The score then measures which classes survive the augmentation, not which labels are right.
  This is a fault of my design choice and says nothing about methods that train with augmentation.

### Does the measured gap predict the outcome? (H1)

<!-- table:gap_vs_outcome -->
| Sample | Gap measure | n | Spearman | Pearson |
| --- | ---: | ---: | ---: | ---: |
| Runs, shootout | mean AUROC | 24 | -0.02 | +0.39 |
| Runs, shootout | mean Δacc | 24 | -0.25 | +0.37 |
| Runs, shootout without random | mean Δacc | 21 | +0.12 | +0.95 |
| Runs, threshold sweep | mean Δacc | 9 | +0.12 | +0.21 |
| Runs, threshold sweep | mean AUROC | 9 | -0.63 | -0.49 |
| Runs, all | mean Δacc | 33 | -0.56 | +0.05 |
| Round 1, all | Δacc | 33 | -0.34 | -0.16 |
| Rounds 2+, all | Δacc | 231 | +0.03 | +0.17 |
<!-- end -->

<!-- table:gap_sign -->
| Δacc of the round (points) | Rounds | Rounds where accuracy rose | Mean accuracy change | …in round 1 | …in later rounds |
| --- | ---: | ---: | ---: | ---: | ---: |
| about zero (≤ 0.5) | 45 | 71% | -1.33 | +0.80 | -1.48 |
| 0.5 to 5 | 23 | 74% | -0.50 | +0.84 | -0.71 |
| 5 to 10 | 30 | 67% | -1.44 | +0.97 | -1.71 |
| above 10 | 166 | 40% | -0.67 | +0.53 | -0.88 |
<!-- end -->

![Gap against outcome](../results/figures/gap_vs_outcome.png)

Both halves of H1 fail here. Accuracy rose in 71 % of the rounds with a gap of about zero, and in
40 % of the rounds with a gap above ten points. Across the shootout runs the rank correlation of
gap with gain is close to zero or negative. (Leaving out random, the Pearson value of +0.95 comes from
the three collapsed consistency runs; the rank correlation is +0.12.)

**Exploratory, chosen after seeing the results:** class coverage goes with the gain much better.

<!-- table:purity_vs_coverage -->
| Sample | n | Purity (mean Δacc) and gain | Coverage (mean class entropy) and gain |
| --- | ---: | ---: | ---: |
| Shootout | 24 | -0.25 | +0.76 |
| Shootout without consistency | 21 | -0.62 | +0.64 |
| Threshold sweep | 9 | +0.12 | +0.10 |
| All runs | 33 | -0.56 | +0.86 |
| All runs without consistency | 30 | -0.80 | +0.82 |
<!-- end -->

Two cautions. Coverage explains nothing *within* the threshold sweep. And across experiments it is
tangled up with the number of labels accepted, 20,000 against about 50,000. The proper test is to
force coverage and see whether the filters recover (R-STR-3, class-balanced quotas).

## 8. A label-free early warning? (H4)

<!-- table:signal_correlations -->
| Signal | Within-run Spearman with pseudo-label acc. | Positive runs, pseudo-label acc. | Within-run Spearman with test acc. (exploratory) | Positive runs, test acc. (exploratory) |
| --- | ---: | ---: | ---: | ---: |
| Prediction agreement between rounds | +0.05 ± 0.59 | 20/33 | +0.36 ± 0.53 | 25/33 |
| Mean confidence on the pool | +0.17 ± 0.78 | 22/33 | +0.70 ± 0.39 | 31/33 |
| Confidence drift between rounds | -0.09 ± 0.54 | 13/33 | -0.08 ± 0.52 | 13/33 |
| Mean margin on the pool | +0.15 ± 0.78 | 22/33 | +0.68 ± 0.43 | 31/33 |
| Entropy of accepted class distribution | +0.16 ± 0.76 | 19/33 | +0.43 ± 0.66 | 25/33 |
| Entropy of predicted class distribution | +0.11 ± 0.64 | 19/33 | +0.03 ± 0.68 | 20/33 |
| Acceptance rate | -0.34 ± 0.82 | 3/9 | +0.75 ± 0.60 | 8/9 |
<!-- end -->

![Early-warning signals](../results/figures/early_warning.png)

**H4 is not supported.** No signal follows pseudo-label accuracy reliably within a run: every average
is small and every spread is large. The relation even changes sign between runs, because in the
shootout accepted labels stay clean while the model gets worse.

Exploratory: mean confidence did follow *test* accuracy, with a positive sign in 31 of 33 runs. That
includes runs that improved and runs that got worse. It was noticed afterwards and needs new seeds
before anyone relies on it.

The pre-specified stagnation rule, had it been in force:

<!-- table:stagnation_rule -->
| Run | Stop round per seed | Test acc. at stop (%) | Test acc. at cap (%) | Best round in hindsight (%) |
| --- | ---: | ---: | ---: | ---: |
| tau_low | 6, 6, 7 | 72.4 ± 0.2 | 72.5 ± 0.1 | 72.5 ± 0.1 |
| tau_medium | 8, 6, 7 | 73.2 ± 0.6 | 73.2 ± 0.6 | 73.3 ± 0.5 |
| tau_high | cap, 8, 8 | 73.3 ± 1.9 | 73.3 ± 1.9 | 73.8 ± 1.1 |
| topk_random | 6, 8, 7 | 72.7 ± 0.3 | 72.8 ± 0.5 | 72.8 ± 0.5 |
| topk_confidence | 6, 6, 6 | 65.8 ± 2.4 | 64.9 ± 4.0 | 71.9 ± 0.6 |
| topk_margin | 4, 7, 6 | 63.7 ± 4.4 | 66.9 ± 3.1 | 71.2 ± 0.9 |
| topk_entropy | 4, 7, 6 | 64.7 ± 1.9 | 65.2 ± 1.2 | 71.6 ± 0.6 |
| topk_consistency | 4, 5, 4 | 37.1 ± 3.3 | 15.8 ± 9.9 | 71.1 ± 0.6 |
| topk_ensemble | 4, 6, 7 | 67.6 ± 2.5 | 66.6 ± 2.8 | 71.3 ± 1.0 |
| topk_learned | 4, 5, 5 | 68.8 ± 1.3 | 64.6 ± 0.5 | 71.5 ± 0.9 |
| topk_cotraining | 6, 6, 5 | 65.1 ± 1.5 | 64.3 ± 1.2 | 71.1 ± 0.5 |
<!-- end -->

In the core runs it would have saved rounds at almost no cost. In the shootout it fires only after
the damage: the best round, known only in hindsight, came earlier. It detects that the model has
stopped changing, not that it is getting worse.

## 9. Hypotheses

| | Verdict | Evidence |
|---|---|---|
| **H1** a larger measured gap gives more improvement | **Not supported** | The gap-zero filter gained; seven filters with positive gaps lost |
| **H2** confidence is weaker than some alternative | **Not established** | Ensemble leads in mean AUROC by 0.008 and is behind in one seed. Margin and ensemble end about 2 points higher in accuracy, in all three seeds, but within the spread and still below round 0 |
| **H3** class skew grows under confidence filtering | **Supported at a fixed budget** | Class entropy 0.868 to 0.698, falling in every seed. With a threshold, it is not visible in the entropy, only in the Shirt class |
| **H4** some label-free signal tracks pseudo-label accuracy | **Not supported** | No consistent within-run correlation |

The remaining predictions: P7 (three softmax filters alike) and P9 (learned verifier no better) were
right. P6 was wrong about consistency and undecided about ensemble. P8 was right on AUROC and gap and
**wrong** on the outcome, since random finished first instead of last. P10 (H1) was wrong. P11 was
wrong: agreement was no better than confidence.

## 10. Limits and next steps

- Three seeds, one dataset, one small network, one k. Several spreads are as large as the effects.
- Each model gets 600 steps, so the control at 87 % is not the best this CNN can do.
- A random draw of 20,000 also differs from a filter's choice in *difficulty*, not only in class
  balance. This study does not separate the two.
- The class-balanced seed uses the knowledge that classes are equally frequent.
- Section 7's coverage explanation is a hypothesis. **Class-balanced quotas (R-STR-3) are the
  experiment to run next**: if the explanation is right, the strong filters should then beat random.

T3 stretch requirements are not implemented.

## Appendix: per-seed values

<!-- table:per_seed -->
| Run | Seed 0, final test acc. (%) | Seed 1, final test acc. (%) | Seed 2, final test acc. (%) |
| --- | ---: | ---: | ---: |
| round 0 (shared by all runs) | 70.62 | 70.77 | 70.17 |
| tau_high | 73.98 | 71.10 | 74.75 |
| tau_high (control) | 87.93 | 87.67 | 87.51 |
| tau_low | 72.40 | 72.48 | 72.57 |
| tau_low (control) | 87.82 | 87.49 | 87.12 |
| tau_medium | 72.86 | 72.92 | 73.88 |
| tau_medium (control) | 87.27 | 87.36 | 87.47 |
| topk_confidence | 62.13 | 63.12 | 69.49 |
| topk_confidence (control) | 87.68 | 87.33 | 86.67 |
| topk_consistency | 10.09 | 10.00 | 27.27 |
| topk_cotraining | 63.55 | 63.77 | 65.72 |
| topk_ensemble | 64.53 | 65.47 | 69.84 |
| topk_entropy | 65.49 | 63.95 | 66.25 |
| topk_learned | 64.08 | 65.04 | 64.73 |
| topk_margin | 66.04 | 64.43 | 70.36 |
| topk_random | 72.71 | 72.41 | 73.40 |
<!-- end -->

Every raw file in `results/raw` stores its configuration, split, library versions and the Git commit
that produced it. All runs used one CPU thread each; the 45 files took 2.2 hours of process time.

## References

1. iCog Labs. *Teaching Itself* (training deck).
2. Lee. Pseudo-Label. ICML Workshop, 2013.
3. Arazo et al. Pseudo-Labeling and Confirmation Bias in Deep Semi-Supervised Learning. IJCNN, 2020.
4. Shumailov et al. AI models collapse when trained on recursively generated data. Nature, 2024.
5. Song et al. Mind the Gap. ICLR, 2025.
