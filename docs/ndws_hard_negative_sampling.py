"""Keep far-positive batches fixed while sampling hard far-negative NDWS tiles."""

from functools import partial
import json
from pathlib import Path

import numpy as np
import torch

from src.constants import PREV_FIRE_IDX
from src.data import load_split
from src.train import masked_spread_focal, train_epoch, validate
from .ndws_factor_attention import BATCH_SIZE, SEEDS, spread_masks
from .ndws_far_diagnostics import observed_distance
from .ndws_far_sampling import OUT as PREVIOUS, POSITIVES_PER_BATCH, averaged, describe_predictions, exposure, stratified_batches
from .ndws_spatial_attention import LEARNING_RATE, STEPS, SpatialUNet, batches


OUT = Path("runs/ndws_hard_negative_sampling")
MINING_SEED = 42
TOP_NEGATIVE_PIXELS = 32
HARD_NEGATIVES_PER_BATCH = 2


@torch.inference_mode()
def mine(candidates, far, device, amp):
    path = OUT / "mined_tiles.npz"
    if path.is_file():
        with np.load(path) as saved:
            if not np.array_equal(saved["candidates"], candidates):
                raise ValueError("The saved mining run does not match the current eligible tiles.")
            return saved["hardness"]
    model = SpatialUNet("control", MINING_SEED).to(device).eval()
    selections = [part.tolist() for part in np.array_split(candidates, (len(candidates) + BATCH_SIZE - 1) // BATCH_SIZE)]
    hardness = np.full(len(candidates), -np.inf, dtype=np.float32)
    offset = 0
    for inputs, *_ in batches("train", MINING_SEED, batch_sampler=selections):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            scores = model(inputs.to(device))[:, 0].float().sigmoid().cpu().numpy()
        indexes = candidates[offset:offset + len(scores)]
        for i, (tile, score) in enumerate(zip(indexes, scores, strict=True), start=offset):
            negatives = score[far[tile]]
            if negatives.size:
                count = min(TOP_NEGATIVE_PIXELS, negatives.size)
                hardness[i] = np.partition(negatives, negatives.size - count)[-count:].mean()
        offset += len(scores)
    if offset != len(candidates):
        raise ValueError("Mining did not finish all candidate tiles.")
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, candidates=candidates, hardness=hardness)
    temporary.replace(path)
    return hardness


def matched_batches(counts, seed, hard, remaining):
    reference = stratified_batches(counts, seed)
    selected = reference.copy()
    negative_slots = counts[reference] == 0
    rng = np.random.default_rng(seed + 4000)
    ordinary = BATCH_SIZE - POSITIVES_PER_BATCH - HARD_NEGATIVES_PER_BATCH
    per_group = (HARD_NEGATIVES_PER_BATCH, ordinary)
    pools = (hard, remaining)
    if any(len(pool) < STEPS * size for pool, size in zip(pools, per_group, strict=True)):
        raise ValueError("The hard and ordinary negative pools must have enough distinct tiles.")
    replacements = np.concatenate([rng.permutation(pool)[:STEPS * size].reshape(STEPS, size)
                                   for pool, size in zip(pools, per_group, strict=True)], axis=1)
    selected[negative_slots] = np.stack([rng.permutation(row) for row in replacements]).ravel()
    if not np.array_equal(reference[~negative_slots], selected[~negative_slots]):
        raise ValueError("The paired positive slots changed.")
    return reference, selected


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This comparison requires CUDA.")
    device = torch.device("cuda")
    amp = torch.cuda.is_bf16_supported()
    loss = partial(masked_spread_focal, spread_weight=1.0)
    OUT.mkdir(parents=True, exist_ok=True)
    raw, labels = load_split("train")
    distance = observed_distance(raw)
    far = (raw[:, PREV_FIRE_IDX] == 0) & (labels != -1) & (distance > 5) & np.isfinite(distance)
    del distance
    counts = (far & (labels == 1)).sum(axis=(1, 2))
    candidates = np.flatnonzero(counts == 0)
    print(f"Mining {len(candidates)} training tiles without far-positive pixels.", flush=True)
    hardness = mine(candidates, far, device, amp)
    del far
    ranked = candidates[np.argsort(-hardness, kind="stable")]
    hard_count = len(ranked) // 4
    hard, remaining = ranked[:hard_count], ranked[hard_count:]
    if not np.isfinite(hardness).sum() >= hard_count:
        raise ValueError("Too few candidate tiles have valid far-negative pixels.")
    original = json.loads((PREVIOUS / "summary.json").read_text(encoding="utf-8"))
    originals = original["models"]["far_positive"]["seeds"]
    if original["steps"] != STEPS or original["far_positive_tiles_per_batch"] != POSITIVES_PER_BATCH:
        raise ValueError("The saved sampling run is not the matching control.")
    raw_val, val_labels = load_split("val")
    raw_test, test_labels = load_split("test")
    data = (val_labels, *spread_masks(raw_val, val_labels), test_labels, *spread_masks(raw_test, test_labels))
    report = {"steps": STEPS, "batch_size": BATCH_SIZE, "mining_seed": MINING_SEED,
              "positive_tiles_per_batch": POSITIVES_PER_BATCH, "hard_negative_tiles_per_batch": HARD_NEGATIVES_PER_BATCH,
              "negative_candidate_tiles": len(candidates), "hard_pool_tiles": len(hard), "models": {
                  "uniform": original["models"]["uniform"],
                  "far_positive_random_negatives": original["models"]["far_positive"],
              }}
    rows = []
    for seed, prior in zip(SEEDS, originals, strict=True):
        reference, selected = matched_batches(counts, seed, hard, remaining)
        observed = exposure(selected, counts)
        if (prior["seed"] != seed or exposure(reference, counts) != prior["exposure"]
                or observed != prior["exposure"]):
            raise ValueError("The experiment must retain the same distinct positive tiles and training budget.")
        folder = OUT / f"seed_{seed}"
        folder.mkdir(exist_ok=True)
        checkpoint = folder / "model.pt"
        if not (checkpoint.is_file() and all((folder / f"{split}_scores.npy").is_file() for split in ("val", "test"))):
            torch.manual_seed(seed)
            model = SpatialUNet("control", seed).to(device)
            if checkpoint.is_file():
                model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            else:
                optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0001)
                print(f"Fine-tuning with hard negatives, seed {seed}", flush=True)
                train_epoch(model, batches("train", seed, batch_sampler=selected.tolist()), optimizer, device, amp, loss)
                torch.save(model.state_dict(), checkpoint)
            for split, labels in (("val", val_labels), ("test", test_labels)):
                scores, _ = validate(model, batches(split), labels, device, amp, loss)
                np.save(folder / f"{split}_scores.npy", scores)
        val = np.load(folder / "val_scores.npy", mmap_mode="r")
        test = np.load(folder / "test_scores.npy", mmap_mode="r")
        row = {"seed": seed, "exposure": observed, **describe_predictions(val, test, data)}
        rows.append(row)
        p = row["test"]["far_curve_at_30_precision"]["recall"]
        print(f"Hard negatives seed {seed}: test AP-new {row['test']['ap_new']:.5f}, far recall at 30% precision {p:.3%}", flush=True)
        report["models"]["far_positive_hard_negatives"] = {"seeds": rows, "mean": averaged(rows)}
        temporary = OUT / "summary.tmp"
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temporary.replace(OUT / "summary.json")


if __name__ == "__main__":
    main()
