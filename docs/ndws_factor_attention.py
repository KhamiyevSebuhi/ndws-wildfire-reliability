"""Train and evaluate fire-conditioned factor attention on processed NDWS."""

import argparse
from functools import partial
from itertools import islice
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch

from src.constants import INPUT_CHANNELS, PREV_FIRE_IDX
from src.data import get_dataloaders, load_split
from src.evaluate_spread import top_one_percent
from src.metrics import average_precision
from src.models.factor_attention import FactorFusionUNet
from src.train import masked_spread_focal, train_epoch, validate


OUT = Path("runs/ndws_factor_attention")
STEPS = 340
BATCH_SIZE = 16
SEEDS = (42, 43, 44)


def evaluate(scores, labels, eligible, far):
    def precision_at_one_percent(region):
        positive = labels[region] == 1
        selected = top_one_percent(scores[region], np.random.default_rng(42).permutation(len(positive)))
        hits = int(positive[selected].sum())
        return hits, hits / len(selected)

    hits, precision = precision_at_one_percent(eligible)
    far_hits, far_precision = precision_at_one_percent(far)
    return {"ap_new": float(average_precision(scores[eligible], labels[eligible] == 1)),
            "top_1pct_hits": hits, "top_1pct_precision": precision,
            "far_top_1pct_hits": far_hits, "far_top_1pct_precision": far_precision}


def spread_masks(inputs, labels):
    previous = inputs[:, PREV_FIRE_IDX]
    eligible = (previous == 0) & (labels != -1)
    far = eligible & np.stack([distance_transform_edt(tile != 1) > 5 if (tile == 1).any()
                               else np.ones_like(tile, dtype=bool) for tile in previous])
    return eligible, far


def evaluate_frozen(output, steps, modes, device, amp, loss):
    prior = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if (prior["steps"], prior["batch_size"], prior["input_channels"]) != (steps, BATCH_SIZE, INPUT_CHANNELS):
        raise ValueError("The frozen training run does not match the requested settings.")
    inputs, labels = load_split("test")
    eligible, far = spread_masks(inputs, labels)
    loader = get_dataloaders(batch_size=BATCH_SIZE, num_workers=0, include_spread_area=True, include_test=True)["test"]
    result = {"dataset": "NDWS test", "test_tiles": len(labels), "steps": steps, "batch_size": BATCH_SIZE,
              "eligible_pixels": int(eligible.sum()), "far_pixels": int(far.sum()), "models": {}}
    for mode in modes:
        if [row["seed"] for row in prior["models"][mode]["seeds"]] != list(SEEDS):
            raise ValueError(f"Missing training results for mode {mode}.")
        rows = []
        for seed in SEEDS:
            run = output / mode / f"seed_{seed}"
            model = FactorFusionUNet(mode).to(device)
            model.load_state_dict(torch.load(run / "model.pt", map_location="cpu", weights_only=True))
            scores, _ = validate(model, loader, labels, device, amp, loss)
            np.save(run / "test_scores.npy", scores)
            metrics = evaluate(scores, labels, eligible, far)
            rows.append({"seed": seed, **metrics})
            print(f"Test {mode}, seed {seed}: AP-new {metrics['ap_new']:.5f}, "
                  f"far top 1% hits {metrics['far_top_1pct_hits']}", flush=True)
        result["models"][mode] = {"seeds": rows, "mean": {key: mean(row[key] for row in rows) for key in metrics}}
    temp = output / "test_summary.tmp"
    temp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temp.replace(output / "test_summary.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=STEPS, help="Optimizer steps per seed.")
    parser.add_argument("--modes", nargs="+", choices=FactorFusionUNet.MODES, default=FactorFusionUNet.MODES)
    parser.add_argument("--evaluate-test", action="store_true", help="Evaluate saved checkpoints on NDWS test.")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    output = OUT if args.steps == STEPS else OUT / f"steps_{args.steps}"
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires CUDA.")
    device = torch.device("cuda")
    amp = torch.cuda.is_bf16_supported()
    loss = partial(masked_spread_focal, spread_weight=1.0)
    if args.evaluate_test:
        evaluate_frozen(output, args.steps, args.modes, device, amp, loss)
        return
    inputs, labels = load_split("val")
    eligible, far = spread_masks(inputs, labels)
    summary = {"dataset": "NDWS validation", "steps": args.steps, "batch_size": BATCH_SIZE,
               "validation_tiles": len(labels), "input_channels": INPUT_CHANNELS, "models": {}}
    for mode in args.modes:
        rows = []
        for seed in SEEDS:
            run = output / mode / f"seed_{seed}"
            run.mkdir(parents=True, exist_ok=True)
            score_path = run / "val_scores.npy"
            checkpoint = run / "model.pt"
            if not (score_path.is_file() and checkpoint.is_file()):
                torch.manual_seed(seed)
                model = FactorFusionUNet(mode).to(device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
                loaders = get_dataloaders(batch_size=BATCH_SIZE, seed=seed, num_workers=0,
                                          include_spread_area=True)
                batches = loaders["train"]
                if not len(batches):
                    raise ValueError("The training split does not contain a complete batch.")
                print(f"Training {mode}, seed {seed}", flush=True)
                for completed in range(0, args.steps, len(batches)):
                    count = min(args.steps - completed, len(batches))
                    train_epoch(model, islice(batches, count), optimizer, device, amp, loss)
                    print(f"{mode}, seed {seed}: {completed + count}/{args.steps} steps", flush=True)
                scores, _ = validate(model, loaders["val"], labels, device, amp, loss)
                torch.save(model.state_dict(), checkpoint)
                np.save(score_path, scores)
            result = evaluate(np.load(score_path, mmap_mode="r"), labels, eligible, far)
            rows.append({"seed": seed, **result})
            print(f"{mode}, seed {seed}: AP-new {result['ap_new']:.5f}, "
                  f"top 1% precision {result['top_1pct_precision']:.3%}", flush=True)
        summary["models"][mode] = {"seeds": rows, "mean": {key: mean(row[key] for row in rows) for key in result}}
        temp = output / "summary.tmp"
        temp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        temp.replace(output / "summary.json")


if __name__ == "__main__":
    main()
