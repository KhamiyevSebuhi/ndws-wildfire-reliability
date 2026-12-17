"""Train the NDWS U-Net with a masked segmentation loss on train and validation.

Run with python -m src.train --config configs/unet_bce.yaml.
Use --resume to continue the same run from its last completed epoch.
"""

import argparse
from functools import partial
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .constants import INPUT_CHANNELS, PREV_FIRE_IDX, SIZE
from .data import FIRE_FEATURE_MODES, get_dataloaders, load_split
from .metrics import compute_metrics
from .models.unet import UNET


def train_class_weight(labels):
    """Count valid pixels from full training tiles only."""
    positive = negative = 0
    for start in range(0, len(labels), 256):
        chunk = labels[start:start + 256]
        positive += int(np.count_nonzero(chunk == 1))
        negative += int(np.count_nonzero(chunk == 0))
    if not positive or not negative:
        raise ValueError("Weighted BCE needs both fire and no-fire pixels in the training split.")
    return negative / positive


def masked_bce(logits, target, valid, pos_weight):
    loss = F.binary_cross_entropy_with_logits(
        logits.float(), target, pos_weight=pos_weight, reduction="none",
    )
    return loss.masked_fill(~valid, 0).sum()


def masked_dice(logits, target, valid):
    """Batch soft Dice, scaled so the epoch logger can weight by valid pixels."""
    probabilities = logits.float().sigmoid().masked_fill(~valid, 0)
    target = target.masked_fill(~valid, 0)
    overlap = (probabilities * target).sum()
    combined = probabilities.sum() + target.sum()
    dice_loss = 1 - (2 * overlap + 1) / (combined + 1)
    return dice_loss * valid.sum()


def focal_per_pixel(logits, target):
    """Binary focal loss with gamma=2 and no additional class weighting."""
    bce = F.binary_cross_entropy_with_logits(logits.float(), target, reduction="none")
    modulating_factor = (-torch.expm1(-bce)).square()
    return modulating_factor * bce


def masked_focal(logits, target, valid):
    return focal_per_pixel(logits, target).masked_fill(~valid, 0).sum()


def masked_spread_focal(logits, target, valid, spread_area, far_spread=None, *,
                        spread_weight, far_positive_multiplier=1.0):
    """Blend global and spread-area focal means, returning a valid-pixel sum."""
    spread_valid = valid & spread_area
    focal = focal_per_pixel(logits, target).masked_fill(~valid, 0)
    if far_spread is not None:
        far_positive = spread_valid & far_spread & (target == 1)
        focal = focal * (1 + (far_positive_multiplier - 1) * far_positive)
    global_sum = focal.sum()
    spread_count = spread_valid.sum()
    spread_sum = focal.masked_fill(~spread_valid, 0).sum()
    scaled_spread_sum = spread_sum * (valid.sum() / spread_count.clamp_min(1))
    weight = spread_weight * (spread_count > 0)
    return (global_sum + weight * scaled_spread_sum) / (1 + weight)


def routed_fire_logits(logits, far_spread):
    """Use the second head beyond five pixels from observed fire."""
    return torch.where(far_spread, logits[:, 1:2], logits[:, :1])


def new_fire_count_loss(log_count, target, valid, spread_area):
    eligible = (valid & spread_area).flatten(1)
    count = ((target.flatten(1) == 1) & eligible).sum(dim=1)
    observed = eligible.any(dim=1)
    loss = F.smooth_l1_loss(log_count.float(), count.float().log1p(), reduction="none")
    return loss.masked_fill(~observed, 0).sum() / observed.sum().clamp_min(1)


def train_epoch(model, batches, optimizer, device, amp, loss_fn, distance_heads=False, count_weight=0.0):
    model.train()
    loss_sum = torch.zeros((), device=device)
    pixel_count = 0
    for x, target, valid, *extra_masks in batches:
        valid_count = int(valid.sum())
        if valid_count == 0:
            continue
        optimizer.zero_grad(set_to_none=True)
        target = target.to(device, non_blocking=True)
        valid = valid.to(device, non_blocking=True)
        extra_masks = [mask.to(device, non_blocking=True) for mask in extra_masks]
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            if count_weight:
                logits, log_count = model(x, return_count=True)
            else:
                logits = model(x)
        if distance_heads:
            logits = routed_fire_logits(logits, extra_masks[-1])
        batch_loss = loss_fn(logits, target, valid, *extra_masks)
        if count_weight:
            batch_loss = batch_loss + valid_count * count_weight * new_fire_count_loss(
                log_count, target, valid, extra_masks[0],
            )
        (batch_loss / valid_count).backward()
        optimizer.step()
        loss_sum += batch_loss.detach()
        pixel_count += valid_count
    if not pixel_count:
        raise ValueError("No valid training pixels were seen. Check the labels and batch_size.")
    return loss_sum.item() / pixel_count


@torch.inference_mode()
def validate(model, batches, labels, device, amp, loss_fn, distance_heads=False):
    model.eval()
    probabilities = np.empty(labels.shape, dtype=np.float32)
    loss_sum = torch.zeros((), device=device)
    offset = 0
    for x, target, valid, *extra_masks in batches:
        extra_masks = [mask.to(device, non_blocking=True) for mask in extra_masks]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(x.to(device, non_blocking=True))
        if distance_heads:
            logits = routed_fire_logits(logits, extra_masks[-1])
        loss_sum += loss_fn(
            logits, target.to(device, non_blocking=True), valid.to(device, non_blocking=True),
            *extra_masks,
        )
        end = offset + len(x)
        probabilities[offset:end] = logits.float().sigmoid().squeeze(1).cpu().numpy()
        offset = end
    metrics = compute_metrics(probabilities, labels, threshold=0.5)
    if not math.isfinite(metrics["auc_pr"]):
        raise ValueError("Validation needs at least one positive pixel for AUC-PR.")
    metrics["loss"] = loss_sum.item() / metrics["n_valid"]
    return probabilities, metrics


def save_checkpoint(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def make_loaders(cfg, channels, device, epoch):
    # Epoch-specific seeds also recover the same shuffle and train crops on resume.
    return get_dataloaders(
        data_dir=cfg["data_dir"], batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"], crop_size=cfg["crop_size"],
        seed=cfg["seed"] + epoch - 1, channels=channels,
        pin_memory=device.type == "cuda",
        east_west_flip=cfg.get("east_west_flip", False),
        include_spread_area=cfg.get("spread_loss_weight", 0) > 0,
        include_far_spread=cfg.get("far_positive_multiplier", 1.0) > 1 or cfg.get("distance_heads", False),
        fire_feature_mode=cfg.get("fire_feature_mode"),
        translate_pixels=cfg.get("translate_pixels", 0),
    )


def train(cfg, resume=False):
    if cfg["epochs"] < 1 or cfg["patience"] < 1 or cfg["batch_size"] < 1:
        raise ValueError("epochs, patience and batch_size must be positive.")
    device_name = cfg["device"]
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Submit GPU training through Slurm or choose CPU.")
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    amp = cfg["amp"] and device.type == "cuda" and torch.cuda.is_bf16_supported()
    channels = cfg["channels"] if cfg["channels"] is not None else INPUT_CHANNELS
    if not channels or len(channels) != len(set(channels)):
        raise ValueError("channels must contain at least one channel and no duplicates.")
    channel_indices = [INPUT_CHANNELS.index(name) for name in channels]
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    run_dir = Path(cfg["run_dir"])
    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
    if not resume and run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"{run_dir} already contains a run. Use --resume or choose another run_dir.")
    if resume and not last_path.is_file():
        raise FileNotFoundError(f"No checkpoint to resume from at {last_path}")

    loss_name = cfg.get("loss", "bce")
    spread_weight = cfg.get("spread_loss_weight", 0.0)
    count_weight = cfg.get("auxiliary_count_weight", 0.0)
    if not math.isfinite(count_weight) or count_weight < 0:
        raise ValueError("auxiliary_count_weight must be finite and non-negative.")
    if count_weight and (not spread_weight or cfg["crop_size"] not in (None, SIZE)):
        raise ValueError("Auxiliary count loss needs a spread mask and full-size tiles.")
    if not math.isfinite(spread_weight) or spread_weight < 0:
        raise ValueError("spread_loss_weight must be finite and non-negative.")
    if spread_weight and loss_name != "focal":
        raise ValueError("spread_loss_weight requires focal loss.")
    far_multiplier = cfg.get("far_positive_multiplier", 1.0)
    distance_heads = cfg.get("distance_heads", False)
    if not math.isfinite(far_multiplier) or far_multiplier < 1:
        raise ValueError("far_positive_multiplier must be finite and at least 1.")
    if far_multiplier > 1 and not spread_weight:
        raise ValueError("far_positive_multiplier requires a positive spread_loss_weight.")
    if distance_heads and not spread_weight:
        raise ValueError("distance_heads requires a positive spread_loss_weight.")
    weight = None
    if loss_name == "bce":
        _, train_labels = load_split("train", cfg["data_dir"])
        weight = train_class_weight(train_labels)
        pos_weight = torch.tensor(weight, device=device, dtype=torch.float32)
        loss_fn = partial(masked_bce, pos_weight=pos_weight)
    elif loss_name == "dice":
        loss_fn = masked_dice
    elif loss_name == "focal":
        loss_fn = (
            partial(masked_spread_focal, spread_weight=spread_weight,
                    far_positive_multiplier=far_multiplier) if spread_weight else masked_focal
        )
    else:
        raise ValueError("loss must be bce, dice or focal.")

    val_inputs, val_labels = load_split("val", cfg["data_dir"])
    compare_selection = cfg.get("compare_checkpoint_selection", False)
    new_run_dir = run_dir / "selected_by_ap_new"
    if compare_selection:
        # Select on whole tiles and reserve the remaining tiles for comparing the two rules.
        order = np.random.default_rng(2026).permutation(len(val_labels))
        holdout_tiles = np.sort(order[:len(order) // 3])
        selection_tiles = np.sort(order[len(order) // 3:])
        selection_labels = val_labels[selection_tiles]
        holdout_labels = val_labels[holdout_tiles]
        selection_new = val_inputs[selection_tiles, PREV_FIRE_IDX] == 0
        holdout_new = val_inputs[holdout_tiles, PREV_FIRE_IDX] == 0
        if not np.any(selection_new & (selection_labels == 1)) or not np.any(holdout_new & (holdout_labels == 1)):
            raise ValueError("Both validation subsets must contain new-fire pixels.")
    fire_feature_mode = cfg.get("fire_feature_mode")
    if fire_feature_mode is not None and fire_feature_mode not in FIRE_FEATURE_MODES:
        raise ValueError(f"fire_feature_mode must be one of: {', '.join(FIRE_FEATURE_MODES)}.")
    fusion = cfg.get("encoder_fusion")
    if fusion not in (None, "concat", "attention", "fire_environment_gate"):
        raise ValueError("Unknown encoder_fusion mode.")
    if fusion and cfg.get("multiscale_context", False):
        raise ValueError("multiscale_context requires the single-stream encoder.")
    weather_channels = {"th", "vs", "tmmn", "tmmx", "sph", "pr"}
    if fusion == "fire_environment_gate":
        if channels != INPUT_CHANNELS or fire_feature_mode != "distance":
            raise ValueError("H1 requires full NDWS inputs plus distance.")
        # Keep fire mask and derived proximity together, all environmental inputs separate.
        weather_channels = set(INPUT_CHANNELS) - {"PrevFireMask"}
    weather_indices = (
        tuple(index for index, name in enumerate(channels) if name in weather_channels)
        if fusion else None
    )
    model = UNET(
        in_channels=len(channels) + FIRE_FEATURE_MODES.get(fire_feature_mode, 0), features=cfg["features"],
        out_channels=2 if distance_heads else 1,
        bottleneck_attention=cfg.get("bottleneck_attention", False),
        multiscale_context=cfg.get("multiscale_context", False),
        weather_indices=weather_indices, fusion_attention=fusion in ("attention", "fire_environment_gate"),
        auxiliary_count=count_weight > 0,
        spatial_dropout=cfg.get("spatial_dropout", 0.0),
    ).to(device)
    # Optional weights-only initialization. A resumed run restores its own state below.
    if not resume and cfg.get("initial_weights"):
        initial = torch.load(cfg["initial_weights"], map_location="cpu", weights_only=True)
        model.load_state_dict(initial, strict=True)
        del initial
    parameters = model.parameters()
    if cfg.get("ndws_band_context", False):
        from .models.ndws_band_context import NDWSBandContext
        if channels != INPUT_CHANNELS or fusion or len(cfg["features"]) != 4:
            raise ValueError("NDWS BandGraph requires the full NDWS channel order and four encoder levels.")
        backbone = list(model.parameters())
        model.band_context = NDWSBandContext(cfg["features"][3]).to(device)
        parameters = [{"params": backbone}, {"params": model.band_context.parameters(),
                       "lr": cfg.get("graph_lr", cfg["learning_rate"])}]
    optimizer = torch.optim.AdamW(
        parameters, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"],
    )
    history = []
    best_epoch = 0
    best_new_epoch = 0
    if resume:
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
        settings = {key: value for key, value in cfg.items() if key != "epochs"}
        old_settings = {key: value for key, value in checkpoint["config"].items() if key != "epochs"}
        if settings != old_settings or checkpoint["pos_weight"] != weight:
            raise ValueError("Resume requires the same training configuration and class weight.")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        history = checkpoint["history"]
        best_epoch = checkpoint["best_epoch"]
        best_new_epoch = checkpoint.get("best_new_epoch", 0)
        if cfg["epochs"] < len(history):
            raise ValueError("epochs cannot be lower than the number of completed epochs.")

    run_dir.mkdir(parents=True, exist_ok=True)
    if compare_selection:
        new_run_dir.mkdir(exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    weight_info = f", pos_weight: {weight:.3f}" if weight is not None else ""
    if spread_weight:
        weight_info += f", spread_loss_weight: {spread_weight:g}"
    if far_multiplier > 1:
        weight_info += f", far_positive_multiplier: {far_multiplier:g}"
    if distance_heads:
        weight_info += ", distance_heads: near and far"
    if count_weight:
        weight_info += f", auxiliary_count_weight: {count_weight:g}"
    print(f"Device: {device}, precision: {'bf16 autocast' if amp else 'fp32'}, "
          f"loss: {loss_name}{weight_info}", flush=True)

    for epoch in range(len(history) + 1, cfg["epochs"] + 1):
        if best_epoch and epoch - best_epoch > cfg["patience"]:
            print(f"Early stopping after epoch {epoch - 1}. Best epoch: {best_epoch}", flush=True)
            break
        loaders = make_loaders(cfg, channel_indices, device, epoch)
        train_loss = train_epoch(model, loaders["train"], optimizer, device, amp, loss_fn,
                                 distance_heads, count_weight)
        probabilities, val = validate(model, loaders["val"], val_labels, device, amp, loss_fn, distance_heads)
        if not math.isfinite(train_loss) or not math.isfinite(val["loss"]):
            raise ValueError(f"Non-finite loss at epoch {epoch}.")
        if compare_selection:
            scores = probabilities[selection_tiles]
            val["selection_ap_all"] = compute_metrics(scores, selection_labels)["auc_pr"]
            val["selection_ap_new"] = compute_metrics(scores, selection_labels, valid=selection_new)["auc_pr"]
        selection_key = "selection_ap_all" if compare_selection else "auc_pr"
        improved = not best_epoch or val[selection_key] > history[best_epoch - 1]["val"][selection_key]
        if improved:
            best_epoch = epoch
            save_checkpoint(model.state_dict(), best_path)
        new_info = ""
        if compare_selection:
            if not best_new_epoch or val["selection_ap_new"] > history[best_new_epoch - 1]["val"]["selection_ap_new"]:
                best_new_epoch = epoch
                save_checkpoint(model.state_dict(), new_run_dir / "best.pt")
            new_info = f" | selection AP-all {val['selection_ap_all']:.4f} | AP-new {val['selection_ap_new']:.4f}"
        history.append({"epoch": epoch, "train_loss": train_loss, "val": val})
        save_checkpoint({
            "config": cfg, "pos_weight": weight, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "history": history, "best_epoch": best_epoch,
            "best_new_epoch": best_new_epoch,
        }, last_path)
        print(f"Epoch {epoch}/{cfg['epochs']} | train loss {train_loss:.4f} | "
              f"val loss {val['loss']:.4f} | AUC-PR {val['auc_pr']:.4f} | F1 {val['f1']:.4f}{new_info}", flush=True)

    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
    val_loader = make_loaders(cfg, channel_indices, device, best_epoch)["val"]
    probabilities, metrics = validate(model, val_loader, val_labels, device, amp, loss_fn, distance_heads)
    np.save(run_dir / "val_pred.npy", probabilities)
    selection = {}
    if compare_selection:
        model.load_state_dict(torch.load(new_run_dir / "best.pt", map_location="cpu", weights_only=True))
        new_loader = make_loaders(cfg, channel_indices, device, best_new_epoch)["val"]
        new_probabilities, _ = validate(model, new_loader, val_labels, device, amp, loss_fn, distance_heads)
        np.save(new_run_dir / "val_pred.npy", new_probabilities)
        holdout_ap_all_choice = compute_metrics(probabilities[holdout_tiles], holdout_labels,
                                                valid=holdout_new)["auc_pr"]
        holdout_ap_new_choice = compute_metrics(new_probabilities[holdout_tiles], holdout_labels,
                                                valid=holdout_new)["auc_pr"]
        selection = {"best_new_epoch": best_new_epoch, "holdout_tiles": holdout_tiles.tolist(),
                     "holdout_ap_new": {"selected_by_ap_all": holdout_ap_all_choice,
                                        "selected_by_ap_new": holdout_ap_new_choice}}
        print(f"AP-all selects epoch {best_epoch} (holdout AP-new {holdout_ap_all_choice:.4f}) | "
              f"AP-new selects epoch {best_new_epoch} "
              f"(holdout AP-new {holdout_ap_new_choice:.4f})", flush=True)
    (run_dir / "metrics.json").write_text(json.dumps({
        "best_epoch": best_epoch, "selected_threshold": 0.5, "loss": loss_name, "pos_weight": weight,
        "spread_loss_weight": spread_weight,
        "device": str(device), "amp_bf16": amp, "torch_version": str(torch.__version__),
        "val": metrics, "history": history, **selection,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved best epoch {best_epoch} and validation results to {run_dir}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/unet_bce.yaml")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    train(config, resume=args.resume)


if __name__ == "__main__":
    main()
