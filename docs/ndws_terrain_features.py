"""Test local and fire-relative terrain features from frozen NDWS checkpoints."""

import argparse
from functools import lru_cache, partial
from itertools import islice
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.constants import INPUT_CHANNELS, N_CHANNELS
from src.data import NDWSDataset, fire_features, load_split
from src.models.factor_attention import FactorFusionUNet
from src.train import masked_spread_focal, train_epoch, validate
from .ndws_factor_attention import BATCH_SIZE, OUT as FACTOR_OUT, SEEDS, evaluate, spread_masks


BASE_STEPS = 1020
ADDITIONAL_STEPS = 340
LEARNING_RATE = 0.0003
ELEVATION = INPUT_CHANNELS.index("elevation")
SOURCE = FACTOR_OUT / f"steps_{BASE_STEPS}" / "attention"
OUT = Path("runs/ndws_terrain_features")
VARIANTS = {"elevation": (0, 0, 0), "slope": (1, 0, 0), "aspect": (0, 1, 1), "slope_aspect": (1, 1, 1)}
ALIGNMENT = {"slope_wind": (1, 1, 0), "slope_route": (1, 0, 1), "slope_wind_route": (1, 1, 1)}


@lru_cache(maxsize=3)
def raw_split(split):
    return load_split(split)[0]


@lru_cache(maxsize=24000)
def alignment_channels(split, index):
    raw = raw_split(split)[index]
    _, alignment, rise = fire_features(raw, "distance_wind_slope")
    speed = raw[INPUT_CHANNELS.index("vs")]
    wind = alignment * np.clip(np.nan_to_num(speed, nan=0.0), 0, 20) / 10
    return np.stack((wind, 4 * np.arctan(rise)))


class TerrainDataset(NDWSDataset):
    """Keep elevation in meters alongside the usual normalized channels."""

    def __init__(self, split, directional=False):
        super().__init__(split, include_spread_area=True)
        self.directional = directional

    def __getitem__(self, index):
        x, *labels = super().__getitem__(index)
        elevation = torch.from_numpy(np.array(self._x[index, ELEVATION], dtype=np.float32, copy=True))
        if self.directional:
            direction = torch.from_numpy(alignment_channels(self.split, index))
            return torch.cat((x, elevation[None], direction), dim=0), *labels
        return torch.cat((x, elevation[None]), dim=0), *labels


def terrain_channels(elevation):
    # NDWS tiles use a nominal 1 km grid. Axis order follows the tile layout.
    grad_row, grad_col = torch.gradient(elevation, spacing=(1000.0, 1000.0), dim=(-2, -1))
    valid = torch.isfinite(elevation) & torch.isfinite(grad_row) & torch.isfinite(grad_col)
    grad_row = torch.where(valid, grad_row, 0)
    grad_col = torch.where(valid, grad_col, 0)
    magnitude = torch.hypot(grad_row, grad_col)
    direction_valid = magnitude > 0.001
    safe = magnitude.clamp_min(0.001)
    return torch.cat((4 * magnitude.atan(),
                      torch.where(direction_valid, -grad_row / safe, 0),
                      torch.where(direction_valid, -grad_col / safe, 0)), dim=1)


class TerrainUNet(nn.Module):
    """Append geometric terrain channels before the U-Net without changing initial logits."""

    def __init__(self, variant, checkpoint):
        super().__init__()
        self.model = FactorFusionUNet("attention")
        self.model.load_state_dict(checkpoint)
        self.directional = variant in ALIGNMENT
        masks = ALIGNMENT if self.directional else VARIANTS
        self.register_buffer("terrain_mask", torch.tensor(masks[variant]).reshape(1, 3, 1, 1))
        first = self.model.unet.downs[0].conv[0]
        expanded = nn.Conv2d(first.in_channels + 3, first.out_channels, first.kernel_size,
                             padding=first.padding, bias=False)
        with torch.no_grad():
            expanded.weight.zero_()
            expanded.weight[:, :first.in_channels].copy_(first.weight)
        self.model.unet.downs[0].conv[0] = expanded

    def forward(self, x):
        return self.model.unet(self.unet_inputs(x))

    def unet_inputs(self, x):
        fused = self.model.fused_inputs(x[:, :N_CHANNELS])
        terrain = terrain_channels(x[:, N_CHANNELS:N_CHANNELS + 1])
        if self.directional:
            terrain = torch.cat((terrain[:, :1], x[:, N_CHANNELS + 1:]), dim=1)
        terrain = terrain * self.terrain_mask
        return torch.cat((fused, terrain.to(fused.dtype)), dim=1)


def loader(split, seed=None, directional=False):
    generator = None if seed is None else torch.Generator().manual_seed(seed + 1000)
    return DataLoader(TerrainDataset(split, directional), batch_size=BATCH_SIZE, num_workers=0,
                      pin_memory=True, shuffle=split == "train", drop_last=split == "train", generator=generator)


def run(split, variants, device, amp, loss, output=OUT):
    inputs, labels = load_split(split)
    eligible, far = spread_masks(inputs, labels)
    models = {}
    for variant in variants:
        directional = variant in ALIGNMENT
        batches = loader(split, directional=directional)
        rows = []
        for seed in SEEDS:
            folder = output / variant / f"seed_{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            checkpoint = folder / "model.pt"
            score_path = folder / f"{split}_scores.npy"
            if not (score_path.is_file() and checkpoint.is_file()):
                torch.manual_seed(seed)
                state = torch.load(SOURCE / f"seed_{seed}" / "model.pt", map_location="cpu", weights_only=True)
                model = TerrainUNet(variant, state).to(device)
                if split == "val" and not checkpoint.is_file():
                    training = loader("train", seed, directional)
                    if len(training) < ADDITIONAL_STEPS:
                        raise ValueError("Not enough training batches for the requested steps.")
                    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0001)
                    print(f"Fine-tuning {variant}, seed {seed}", flush=True)
                    train_epoch(model, islice(training, ADDITIONAL_STEPS), optimizer, device, amp, loss)
                    torch.save(model.state_dict(), checkpoint)
                else:
                    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
                scores, _ = validate(model, batches, labels, device, amp, loss)
                np.save(score_path, scores)
            result = evaluate(np.load(score_path, mmap_mode="r"), labels, eligible, far)
            rows.append({"seed": seed, **result})
            print(f"{split} {variant}, seed {seed}: AP-new {result['ap_new']:.5f}, "
                  f"far hits {result['far_top_1pct_hits']}", flush=True)
        models[variant] = {"seeds": rows, "mean": {key: mean(row[key] for row in rows) for key in result}}
    return {"tiles": len(labels), "models": models}


def save(report, output=OUT):
    temporary = output / "summary.tmp"
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output / "summary.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alignment", action="store_true", help="Test wind and signed rise from the nearest fire.")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This comparison requires CUDA.")
    device = torch.device("cuda")
    amp = torch.cuda.is_bf16_supported()
    loss = partial(masked_spread_focal, spread_weight=1.0)
    if args.alignment:
        output = OUT / "alignment"
        prior = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
        if (prior["base_steps"], prior["additional_steps"], prior["learning_rate"]) != (
            BASE_STEPS, ADDITIONAL_STEPS, LEARNING_RATE,
        ):
            raise ValueError("The stored slope control requires the same training budget and learning rate.")
        validation = run("val", ALIGNMENT, device, amp, loss, output)
        validation["models"]["slope"] = prior["validation"]["models"]["slope"]
        candidates = {name: validation["models"][name]["mean"] for name in ALIGNMENT}
        chosen = max(candidates, key=lambda name: (candidates[name]["ap_new"], candidates[name]["far_top_1pct_hits"]))
        report = {"base_steps": BASE_STEPS, "additional_steps": ADDITIONAL_STEPS, "learning_rate": LEARNING_RATE,
                  "validation": validation, "alignment_candidate_selected_on_validation": chosen}
        save(report, output)
        print(f"Selected on validation for the test comparison: {chosen}", flush=True)
        report["test"] = run("test", (chosen,), device, amp, loss, output)
        report["test"]["models"]["slope"] = prior["test"]["models"]["slope"]
        save(report, output)
        return
    validation = run("val", VARIANTS, device, amp, loss)
    candidates = {name: item["mean"] for name, item in validation["models"].items() if name != "elevation"}
    chosen = max(candidates, key=lambda name: (candidates[name]["ap_new"], candidates[name]["far_top_1pct_hits"]))
    report = {"base_steps": BASE_STEPS, "additional_steps": ADDITIONAL_STEPS, "learning_rate": LEARNING_RATE,
              "validation": validation, "terrain_candidate_selected_on_validation": chosen}
    save(report)
    print(f"Selected on validation for the test comparison: {chosen}", flush=True)
    report["test"] = run("test", ("elevation", chosen), device, amp, loss)
    save(report)


if __name__ == "__main__":
    main()
