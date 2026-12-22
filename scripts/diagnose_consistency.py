"""Why the consistency filter collapsed: what the round-0 model predicts on mirrored images.

Uses predictions only, no withheld label. Writes results/diagnostics/consistency_flip.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from selftrain.config import load_experiment
from selftrain.data.raw import dataset_info
from selftrain.experiments.runner import setup_run
from selftrain.loop.controller import model_seed
from selftrain.training.trainer import predict_probs


def main() -> None:
    cfg = load_experiment("configs/extension/topk_consistency.yaml")
    names = dataset_info(cfg.data.dataset).class_names
    split, trainer, _ = setup_run(cfg, seed=0)
    model = trainer.fit(split.labelled, model_seed(0, 0))
    original = predict_probs(model, split.pool_images).argmax(dim=1)
    mirrored = predict_probs(model, split.pool_images.flip(-1)).argmax(dim=1)
    rows = {
        name: {
            "predicted_on_original": int((original == c).sum()),
            "predicted_on_mirrored": int((mirrored == c).sum()),
            "share_keeping_label": float((mirrored[original == c] == c).double().mean()),
        }
        for c, name in enumerate(names)
    }
    out = Path("results/diagnostics/consistency_flip.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    print(json.dumps(rows, indent=1), f"\nclasses: {len(torch.unique(mirrored))}")


if __name__ == "__main__":
    main()
