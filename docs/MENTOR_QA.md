# Questions a mentor is likely to ask

**What does your verifier know that your generator does not?**
With confidence: nothing. It reads the same softmax vector. It can still sort right from wrong better
than chance (AUROC about 0.80), so there is a gap, but the information is not new. Ensembles add the
disagreement between initialisations; the learned verifier adds distance to the real seed images.

**Your hypothesis failed. Is the system broken?**
The loop improves the baseline at all three thresholds. What failed is the claim that a purer accepted
set always means a better model. The gap measures purity and ignores which classes are missing.

**Why would random acceptance beat a 95 % accurate filter?**
It keeps every class. The filters fill their 20,000 places with easy classes, so hard ones are left
with ten real examples against thousands. That explanation fits the logs but was formed afterwards.
Class-balanced quotas would test it.

**Is the control fair?**
It has the same number of added labels, the same steps and the same initialisation as the round it is
compared with. It differs in label truth and in which images were drawn. Drawing random images is what
the specification asks for. A stricter variant would give real labels to the *accepted* images.

**Why does tau = 0.5 not break anything?**
I predicted it would. Nearly everything is accepted, so no class is starved, and the model still gains
2 points from seeing 60,000 images. Zero filtering was less harmful than selective filtering.

**Where does your system break, then?**
At high tau. At 0.999 Shirt goes extinct in two of three seeds while overall accuracy rises.

**How do you know ground truth never leaked?**
Four ways: the split object has no field for those labels; the loop is a generator that receives
nothing back; an import check follows every chain from the training code; and a test scrambles all
withheld labels and confirms that no decision changes.

**But `splits.py` reads the training labels.**
Yes, once, to label the 100 seed images, as a human annotator would. It keeps nothing else.

**Did you tune on the test set?**
No. Learning rate and dropout came from cross-validation on the seeds. tau, k and the round cap were
fixed first. The commits show the order, and each result file names the commit that it ran from.

**Is three seeds enough?**
For large effects such as the 14-point control gap or the shootout losses, it is suggestive. For
0.95 against 0.999, or margin against confidence, no. The report says so.

**Why restart from scratch?**
So that errors can only be passed on through the labels, not through the weights.

**Why did consistency collapse? FixMatch relies on it.**
FixMatch also *trains* on augmented images. My models never saw one, so the score measured which
classes survive a flip. Next time I would train with the same augmentation.

**What is the evidence for confirmation bias?**
Confidence rises while accepted labels get less accurate. More directly: with random acceptance, wrong
labels that were trained on came back 93.7 % of the time against 89.9 % for those that were not.

**When should the loop stop?**
None of the label-free signals tracked pseudo-label accuracy. The stagnation rule is cheap and safe in
the core runs but comes too late when a run is degrading.

**What would you do next?**
Class-balanced quotas first, then the gap dial. Both need only a new acceptance rule or score wrapper.
