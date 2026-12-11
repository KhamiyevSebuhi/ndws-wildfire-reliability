"""Compare shared and separate next-day persistence and new-spread heads."""

from functools import partial
from itertools import islice
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import nn

from src.constants import PREV_FIRE_IDX
from src.data import load_split
from src.metrics import _pr_curve, scores_from_counts
from src.train import masked_spread_focal, train_epoch, validate
from .ndws_factor_attention import SEEDS, evaluate, spread_masks
from .ndws_precision_diagnostics import break_down, group_pixels
from .ndws_spatial_attention import LEARNING_RATE, OUT as SPATIAL_OUT, STEPS, SpatialUNet, batches, far_operating_point


OUT = Path("runs/ndws_persistence_spread_heads")
CONTROL = SPATIAL_OUT / "control"
RECALL_TARGET = 0.55


class PersistenceSpreadUNet(nn.Module):
    """Predict persistence on today's fire mask and spread everywhere else."""

    def __init__(self, seed):
        super().__init__()
        self.model = SpatialUNet("control", seed)
        unet = self.model.base.model.unet
        original = unet.final_conv
        heads = nn.Conv2d(original.in_channels, 2, 1)
        with torch.no_grad():
            heads.weight.copy_(original.weight.expand_as(heads.weight))
            heads.bias.copy_(original.bias.expand_as(heads.bias))
        unet.final_conv = heads

    def forward(self, inputs):
        logits = self.model(inputs)
        today = inputs[:, PREV_FIRE_IDX:PREV_FIRE_IDX + 1] == 1
        return torch.where(today, logits[:, :1], logits[:, 1:2])


def at_recall(scores, labels):
    valid = labels != -1
    precision, recall, thresholds = _pr_curve(scores[valid].astype(np.float64), labels[valid] == 1)
    options = np.flatnonzero(recall >= RECALL_TARGET)
    index = options[np.argmax(precision[options])]
    return {"precision": float(precision[index]), "recall": float(recall[index]), "threshold": float(thresholds[index])}


def operating_metrics(scores, labels, mask, threshold):
    predicted = scores[mask] >= threshold
    positive = labels[mask] == 1
    tp = int((predicted & positive).sum())
    fp = int((predicted & ~positive).sum())
    fn = int((~predicted & positive).sum())
    return {"tp": tp, "fp": fp, "fn": fn, **scores_from_counts(tp, fp, fn)}


def summarize(group):
    return {key: mean(item[key] for item in group) for key in group[0]}


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This comparison requires CUDA.")
    device = torch.device("cuda")
    amp = torch.cuda.is_bf16_supported()
    loss = partial(masked_spread_focal, spread_weight=1.0)
    raw_val, val_labels = load_split("val")
    raw_test, test_labels = load_split("test")
    val_new, val_far = spread_masks(raw_val, val_labels)
    test_new, test_far = spread_masks(raw_test, test_labels)
    groups = group_pixels(raw_test)
    report = {"added_steps": STEPS, "overall_validation_recall_target": RECALL_TARGET,
              "models": {"shared": {"seeds": []}, "split": {"seeds": []}}}
    prior = json.loads((SPATIAL_OUT / "summary.json").read_text(encoding="utf-8"))
    if prior["added_steps"] != STEPS or [row["seed"] for row in prior["validation"]["control"]["seeds"]] != list(SEEDS):
        raise ValueError("The shared-head control must have the same fine-tuning budget and paired seeds.")
    for seed in SEEDS:
        output = OUT / "split" / f"seed_{seed}"
        output.mkdir(parents=True, exist_ok=True)
        checkpoint = output / "model.pt"
        if not (checkpoint.is_file() and all((output / f"{split}_scores.npy").is_file() for split in ("val", "test"))):
            torch.manual_seed(seed)
            model = PersistenceSpreadUNet(seed).to(device)
            if checkpoint.is_file():
                model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            else:
                optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0001)
                print(f"Fine-tuning split heads, seed {seed}", flush=True)
                train_epoch(model, islice(batches("train", seed), STEPS), optimizer, device, amp, loss)
                torch.save(model.state_dict(), checkpoint)
            for split, labels in (("val", val_labels), ("test", test_labels)):
                scores, _ = validate(model, batches(split), labels, device, amp, loss)
                np.save(output / f"{split}_scores.npy", scores)

        for mode, path in (("shared", CONTROL / f"seed_{seed}"), ("split", output)):
            val_scores = np.load(path / "val_scores.npy", mmap_mode="r")
            test_scores = np.load(path / "test_scores.npy", mmap_mode="r")
            point = at_recall(val_scores, val_labels)
            far_point = far_operating_point(val_scores, val_labels, val_far)
            all_operating = operating_metrics(test_scores, test_labels, test_labels != -1, point["threshold"])
            breakdown, _ = break_down(test_scores, test_labels, groups, point["threshold"])
            far_operating = operating_metrics(test_scores, test_labels, test_far, far_point["threshold"])
            test_curve = at_recall(test_scores, test_labels)
            far_curve = far_operating_point(test_scores, test_labels, test_far)
            row = {
                "seed": seed,
                "validation": {"new_spread": evaluate(val_scores, val_labels, val_new, val_far),
                               "overall_at_target": point, "far_at_target": far_point},
                "test": {"new_spread": evaluate(test_scores, test_labels, test_new, test_far),
                         "overall_at_validation_threshold": all_operating, "far_at_validation_threshold": far_operating,
                         "overall_curve_at_target": {key: test_curve[key] for key in ("precision", "recall")},
                         "far_curve_at_target": {key: far_curve[key] for key in ("precision", "recall")},
                         "regions_at_validation_threshold": breakdown},
            }
            report["models"][mode]["seeds"].append(row)
            print(f"{mode}, seed {seed}: test precision {all_operating['precision']:.3%}, "
                  f"recall {all_operating['recall']:.3%}, AP-new {row['test']['new_spread']['ap_new']:.5f}", flush=True)
        save(report)

    for entry in report["models"].values():
        rows = entry["seeds"]
        entry["mean"] = {split: {key: summarize([row[split][key] for row in rows])
                                 for key in rows[0][split] if key != "regions_at_validation_threshold"}
                         for split in ("validation", "test")}
        entry["mean"]["test"]["regions_at_validation_threshold"] = {
            region: summarize([row["test"]["regions_at_validation_threshold"][region] for row in rows])
            for region in rows[0]["test"]["regions_at_validation_threshold"]
        }
    save(report)


def save(report):
    temporary = OUT / "summary.tmp"
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(OUT / "summary.json")


if __name__ == "__main__":
    main()
