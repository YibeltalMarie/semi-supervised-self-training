"""The self-training loop: generate, verify, commit, distill.

:func:`self_train` is a generator. It *yields* the state of each round and receives nothing
back, so measurements made by the caller have no path into the next round's decisions.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch import Tensor

from selftrain.config import StoppingConfig
from selftrain.data.splits import LabelledSet, Split
from selftrain.filters.acceptance import AcceptanceRule
from selftrain.filters.base import Filter, Proposals
from selftrain.loop.signals import Signals, compute_signals
from selftrain.loop.stopping import StagnationRule
from selftrain.models.networks import Classifier
from selftrain.seeding import derive_seed, generator
from selftrain.training.trainer import Trainer, predict_probs


@dataclass(frozen=True)
class RoundState:
    """One finished round.

    ``proposals``, ``scores`` and ``accepted`` describe the pseudo-labels that went *into*
    this round; ``model`` is what came *out* of training on them. Round 0 has no
    pseudo-labels: it is the baseline trained on the labelled seed alone.
    """

    round_index: int
    model: Classifier
    training_size: int
    proposals: Proposals | None = None
    scores: Tensor | None = None
    accepted: Tensor | None = None
    signals: Signals | None = None
    stagnated: bool = False


def model_seed(seed: int, round_index: int) -> int:
    """Initialisation seed of the generator model in a given round."""
    return derive_seed(seed, "model", round_index)


def self_train(
    split: Split,
    trainer: Trainer,
    filter_: Filter,
    acceptance: AcceptanceRule,
    stopping: StoppingConfig,
    seed: int,
) -> Iterator[RoundState]:
    """Run self-training, yielding round 0 and then one state per completed round."""
    batch = trainer.cfg.eval_batch_size
    training_set = split.labelled
    model = trainer.fit(training_set, model_seed(seed, 0))
    yield RoundState(round_index=0, model=model, training_size=len(training_set))

    stop_rule = StagnationRule(stopping)
    previous: Proposals | None = None
    for round_index in range(1, stopping.max_rounds + 1):
        # 1. GENERATE: relabel the whole pool with the current model.
        proposals = Proposals.from_probs(predict_probs(model, split.pool_images, batch))

        # 2. VERIFY: score every pseudo-label and decide which to trust.
        filter_.prepare(round_index, model, training_set)
        scores = filter_.score(model, split.pool_images, proposals)
        accepted = acceptance.select(scores, generator(seed, "ties", round_index))

        # 3. COMMIT: the real seed plus this round's accepted labels (rebuilt, not appended).
        pseudo = LabelledSet(split.pool_images[accepted], proposals.labels[accepted])
        training_set = split.labelled + pseudo
        assert_seed_retained(training_set, split.labelled)

        # 4. DISTILL: retrain from scratch.
        model = trainer.fit(training_set, model_seed(seed, round_index))
        filter_.after_commit(round_index, proposals)

        signals = compute_signals(proposals, accepted, previous)
        stagnated = stop_rule.update(signals)
        previous = proposals
        yield RoundState(
            round_index=round_index,
            model=model,
            training_size=len(training_set),
            proposals=proposals,
            scores=scores,
            accepted=accepted,
            signals=signals,
            stagnated=stagnated,
        )
        if stagnated and stopping.enforce_stagnation:
            return


def assert_seed_retained(training_set: LabelledSet, labelled: LabelledSet) -> None:
    """R-LOOP-2: every round trains on the full labelled seed with its real labels."""
    n = len(labelled)
    if not (
        torch.equal(training_set.images[:n], labelled.images)
        and torch.equal(training_set.labels[:n], labelled.labels)
    ):
        raise AssertionError("The labelled seed is missing from the training set")
