"""Compare fixed and attention-based context from multiple active-fire locations."""

import argparse
from functools import partial
from itertools import islice
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.constants import INPUT_CHANNELS, N_CHANNELS, PREV_FIRE_IDX, SIZE
from src.data import load_split, weather_missing
from src.metrics import _pr_curve, compute_metrics
from src.train import masked_spread_focal, train_epoch, validate
from .ndws_factor_attention import BATCH_SIZE, SEEDS, evaluate, spread_masks
from .ndws_terrain_features import OUT as TERRAIN_OUT, SOURCE, TerrainDataset, TerrainUNet
from .wsts_wind_transfer import encode_wind


MODES = ("control", "distance_pool", "cross_attention", "wind_cross_attention")
CELLS = 16
EMBEDDING = 8
CONTEXT = 4
STEPS = 340
LEARNING_RATE = 0.0003
PRECISION_TARGET = 0.30
WIND_SPEED = INPUT_CHANNELS.index("vs")
WIND_BEARING = INPUT_CHANNELS.index("th")
OUT = Path("runs/ndws_spatial_attention")
PRETRAINED = TERRAIN_OUT / "alignment" / "slope_wind"


class SpatialDataset(TerrainDataset):
    def __init__(self, split):
        super().__init__(split, directional=True)

    def __getitem__(self, index):
        x, *labels = super().__getitem__(index)
        raw = self._x[index]
        speed = np.where(weather_missing(raw), np.nan, raw[WIND_SPEED])
        wind = encode_wind(speed, raw[WIND_BEARING])[:2]
        pooled = wind.reshape(2, CELLS, SIZE // CELLS, CELLS, SIZE // CELLS).mean(axis=(2, 4))
        return x, torch.from_numpy(pooled), *labels


class ActiveFireContext(nn.Module):
    def __init__(self, channels, mode):
        super().__init__()
        self.mode = mode
        self.query = nn.Conv2d(channels, EMBEDDING, 1)
        self.key = nn.Conv2d(channels, EMBEDDING, 1)
        self.value = nn.Conv2d(channels, CONTEXT, 1)
        grid = torch.stack(torch.meshgrid(torch.arange(CELLS), torch.arange(CELLS), indexing="ij"), dim=-1)
        points = grid.reshape(-1, 2).float()
        delta = points[:, None, :] - points[None, :, :]
        distance = torch.linalg.vector_norm(delta, dim=-1)
        self.register_buffer("distance_bias", -distance / 4)
        self.register_buffer("direction", delta / distance.clamp_min(1)[..., None])

    def forward(self, inputs, fire, wind):
        if self.mode == "control":
            return inputs.new_zeros((len(inputs), CONTEXT, *inputs.shape[-2:]))
        cells = F.adaptive_avg_pool2d(inputs, CELLS)
        active = F.adaptive_max_pool2d(fire, CELLS).flatten(1) > 0
        logits = self.distance_bias.expand(len(inputs), -1, -1)
        if self.mode in ("cross_attention", "wind_cross_attention"):
            query = self.query(cells).flatten(2).transpose(1, 2)
            key = self.key(cells).flatten(2)
            logits = logits + torch.bmm(query, key).float() / math.sqrt(EMBEDDING)
        if self.mode == "wind_cross_attention":
            logits = logits + torch.einsum("bqd,qkd->bqk", wind.flatten(2).transpose(1, 2), self.direction).float()
        weights = logits.masked_fill(~active[:, None, :], -1e4).softmax(dim=-1)
        values = self.value(cells).flatten(2).transpose(1, 2)
        context = torch.bmm(weights.to(values.dtype), values) * active.any(dim=1)[:, None, None]
        context = context.transpose(1, 2).reshape(len(inputs), CONTEXT, CELLS, CELLS)
        return F.interpolate(context, size=inputs.shape[-2:], mode="bilinear", align_corners=False)


class SpatialUNet(nn.Module):
    def __init__(self, mode, seed):
        super().__init__()
        original = torch.load(SOURCE / f"seed_{seed}" / "model.pt", map_location="cpu", weights_only=True)
        self.base = TerrainUNet("slope_wind", original)
        self.base.load_state_dict(torch.load(PRETRAINED / f"seed_{seed}" / "model.pt", map_location="cpu", weights_only=True))
        first = self.base.model.unet.downs[0].conv[0]
        self.context = ActiveFireContext(first.in_channels, mode)
        expanded = nn.Conv2d(first.in_channels + CONTEXT, first.out_channels, first.kernel_size,
                             padding=first.padding, bias=False)
        with torch.no_grad():
            expanded.weight.zero_()
            expanded.weight[:, :first.in_channels].copy_(first.weight)
        self.base.model.unet.downs[0].conv[0] = expanded

    def forward(self, inputs):
        # Weather components are pooled in the dataset, then expanded by the loader for a single model input tensor.
        features = inputs[:, :N_CHANNELS + 3]
        wind = inputs[:, N_CHANNELS + 3:, ::SIZE // CELLS, ::SIZE // CELLS]
        fused = self.base.unet_inputs(features)
        context = self.context(fused, features[:, PREV_FIRE_IDX:PREV_FIRE_IDX + 1], wind)
        return self.base.model.unet(torch.cat((fused, context.to(fused.dtype)), dim=1))


def batches(split, seed=None, *, batch_sampler=None):
    generator = None if seed is None else torch.Generator().manual_seed(seed + 2000)
    options = {"batch_size": BATCH_SIZE, "shuffle": split == "train", "drop_last": split == "train"}
    if batch_sampler is not None:
        options = {"batch_sampler": batch_sampler}
    loader = DataLoader(SpatialDataset(split), num_workers=0, generator=generator, **options)
    for x, wind, *labels in loader:
        x = torch.cat((x, F.interpolate(wind, size=x.shape[-2:], mode="nearest")), dim=1)
        yield x, *labels


def far_operating_point(scores, labels, far):
    precision, recall, thresholds = _pr_curve(scores[far].astype(np.float64), labels[far] == 1)
    candidates = np.flatnonzero((precision >= PRECISION_TARGET) & (recall > 0))
    if not candidates.size:
        return {"threshold": 1.01, "precision": 0.0, "recall": 0.0}
    best_recall = recall[candidates].max()
    ties = candidates[recall[candidates] == best_recall]
    best = ties[np.argmax(precision[ties])]
    return {"threshold": float(thresholds[best]), "precision": float(precision[best]), "recall": float(recall[best])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-test-curves", action="store_true", help="Read only saved test predictions and score their PR curves.")
    if parser.parse_args().score_test_curves:
        summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
        inputs, labels = load_split("test")
        add_test_curves(summary, labels, spread_masks(inputs, labels)[1])
        save(summary)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("This comparison requires CUDA.")
    device = torch.device("cuda")
    amp = torch.cuda.is_bf16_supported()
    loss = partial(masked_spread_focal, spread_weight=1.0)
    source = {split: load_split(split) for split in ("val", "test")}
    masks = {split: spread_masks(*data) for split, data in source.items()}
    val_labels = source["val"][1]
    summary = {"added_steps": STEPS, "far_validation_precision_target": PRECISION_TARGET, "validation": {}}
    for mode in MODES:
        rows = []
        for seed in SEEDS:
            run = OUT / mode / f"seed_{seed}"
            run.mkdir(parents=True, exist_ok=True)
            checkpoint, prediction = run / "model.pt", run / "val_scores.npy"
            if not (checkpoint.is_file() and prediction.is_file()):
                torch.manual_seed(seed)
                model = SpatialUNet(mode, seed).to(device)
                if checkpoint.is_file():
                    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
                else:
                    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0001)
                    print(f"Fine-tuning {mode}, seed {seed}", flush=True)
                    train_epoch(model, islice(batches("train", seed), STEPS), optimizer, device, amp, loss)
                    torch.save(model.state_dict(), checkpoint)
                scores, _ = validate(model, batches("val"), val_labels, device, amp, loss)
                np.save(prediction, scores)
            scores = np.load(prediction, mmap_mode="r")
            measures = evaluate(scores, val_labels, *masks["val"])
            point = far_operating_point(scores, val_labels, masks["val"][1])
            rows.append({"seed": seed, **measures, "far_operating_point": point})
            print(f"Val {mode}, seed {seed}: far recall {point['recall']:.3%} at {point['precision']:.3%} precision", flush=True)
        summary["validation"][mode] = {"seeds": rows, "mean_far_recall_at_target": mean(
            row["far_operating_point"]["recall"] for row in rows
        )}
        save(summary)

    candidate = max(MODES[1:], key=lambda mode: summary["validation"][mode]["mean_far_recall_at_target"])
    summary["candidate_selected_on_validation"] = candidate
    summary["test"] = {}
    labels = source["test"][1]
    for mode in ("control", candidate):
        rows = []
        for validation in summary["validation"][mode]["seeds"]:
            seed = validation["seed"]
            run = OUT / mode / f"seed_{seed}"
            model = SpatialUNet(mode, seed).to(device)
            model.load_state_dict(torch.load(run / "model.pt", map_location="cpu", weights_only=True))
            scores, _ = validate(model, batches("test"), labels, device, amp, loss)
            np.save(run / "test_scores.npy", scores)
            measures = evaluate(scores, labels, *masks["test"])
            far = compute_metrics(scores, labels, valid=masks["test"][1],
                                  threshold=validation["far_operating_point"]["threshold"])
            rows.append({"seed": seed, **measures, "far_operating_point": far})
            print(f"Test {mode}, seed {seed}: far precision {far['precision']:.3%}, recall {far['recall']:.3%}", flush=True)
        summary["test"][mode] = {"seeds": rows}
    add_test_curves(summary, labels, masks["test"][1])
    save(summary)


def add_test_curves(summary, labels, far):
    # These are descriptive curve scores. The operating thresholds remain the validation thresholds.
    for mode, result in summary["test"].items():
        entries = []
        for row in result["seeds"]:
            seed = row["seed"]
            scores = np.load(OUT / mode / f"seed_{seed}" / "test_scores.npy", mmap_mode="r")
            point = far_operating_point(scores, labels, far)
            entries.append({"seed": seed, "precision": point["precision"], "recall": point["recall"]})
        result["far_test_curve_at_target"] = {
            "seeds": entries, "mean_recall": mean(row["recall"] for row in entries),
        }


def save(summary):
    temporary = OUT / "summary.tmp"
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary.replace(OUT / "summary.json")


if __name__ == "__main__":
    main()
