"""Audit translation sensitivity for the distance U-Net on held-out validation tiles."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from .constants import INPUT_CHANNELS, PREV_FIRE_IDX, SIZE
from .data import fire_features, load_split, load_stats, normalize, translate_tile
from .metrics import compute_metrics
from .models.unet import UNET


SHIFTS = ((4, 4), (-4, -4), (4, -4), (-4, 4))
INTERIOR = slice(8, SIZE - 8)


@torch.inference_mode()
def shifted_predictions(model, inputs, labels, indices, stats, shift, device, amp):
    dy, dx = shift
    predictions = []
    for start in range(0, len(indices), 16):
        batch = []
        for index in indices[start:start + 16]:
            raw = inputs[index]
            if dy or dx:
                raw, _ = translate_tile(raw, labels[index], dy, dx)
            batch.append(np.concatenate((normalize(raw, stats), fire_features(raw, "distance"))))
        x = torch.from_numpy(np.stack(batch)).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(x)
        scores = logits[:, 0].float().sigmoid().cpu().numpy()
        predictions.append(scores[:, 8 + dy:SIZE - 8 + dy, 8 + dx:SIZE - 8 + dx])
    return np.concatenate(predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shared_partition = None
    for run in args.runs:
        cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        if (cfg.get("fire_feature_mode") != "distance" or cfg.get("channels") is not None
                or any(cfg.get(key) for key in ("distance_heads", "bottleneck_attention",
                                                "multiscale_context", "encoder_fusion",
                                                "auxiliary_count_weight"))):
            parser.error(f"{run} must use the plain U-Net with all inputs and the distance channel.")
        metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        partition = (cfg["data_dir"], metrics["holdout_tiles"])
        if shared_partition is None:
            shared_partition = partition
        elif partition != shared_partition:
            parser.error("All runs must use the same held-out tiles and data directory.")
        indices = partition[1]
        x, y = load_split("val", cfg["data_dir"])
        stats = load_stats(cfg["data_dir"])
        model = UNET(in_channels=len(INPUT_CHANNELS) + 1, features=cfg["features"]).to(device).eval()
        checkpoint = run / "selected_by_ap_new" / "best.pt"
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        amp = cfg["amp"] and device.type == "cuda" and torch.cuda.is_bf16_supported()

        targets = y[indices]
        eligible = (x[indices, PREV_FIRE_IDX] == 0) & (targets != -1)
        center = np.zeros((SIZE, SIZE), dtype=bool)
        center[SIZE // 4:SIZE * 3 // 4, SIZE // 4:SIZE * 3 // 4] = True
        saved_scores = np.load(checkpoint.with_name("val_pred.npy"), mmap_mode="r")[indices]
        outside_ap = compute_metrics(saved_scores, targets, valid=eligible & ~center)["auc_pr"]
        print(f"{run.name}: outside-center AP-new {outside_ap:.4f}")

        targets = targets[:, INTERIOR, INTERIOR]
        eligible = eligible[:, INTERIOR, INTERIOR]
        original = shifted_predictions(model, x, y, indices, stats, (0, 0), device, amp)
        original_ap = compute_metrics(original, targets, valid=eligible)["auc_pr"]
        print(f"  Common interior original AP-new {original_ap:.4f} ({eligible.sum():,} eligible pixels)")
        for shift in SHIFTS:
            moved = shifted_predictions(model, x, y, indices, stats, shift, device, amp)
            moved_ap = compute_metrics(moved, targets, valid=eligible)["auc_pr"]
            mae = np.abs(moved[eligible] - original[eligible]).mean()
            print(f"  Shift {shift}: AP-new {moved_ap:.4f} | mean absolute score change {mae:.5f}")


if __name__ == "__main__":
    main()
