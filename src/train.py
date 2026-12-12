"""Train the NDWS U-Net with a masked segmentation loss on train and validation.

Run with python -m src.train --config configs/unet_bce.yaml.
Use --resume to continue the same run from its last completed epoch.
"""

import argparse
from functools import partial
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .constants import INPUT_CHANNELS
from .data import FIRE_FEATURE_MODES, get_dataloaders, load_split
from .metrics import compute_metrics
from .models.unet import UNET
from .models.resnet_transfer import BODY_SOURCES


RESNET_MODELS = {
    "resnet18_unet_scratch", "resnet18_unet_pretrained", "resnet18_unet_frozen", "resnet18_hybrid_unet",
    *BODY_SOURCES,
}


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
        logits.float(), target.masked_fill(~valid, 0), pos_weight=pos_weight, reduction="none",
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
    return focal_per_pixel(logits, target.masked_fill(~valid, 0)).masked_fill(~valid, 0).sum()


def masked_weighted_focal(logits, target, valid, *, pos_weight):
    """Use a unit negative weight and an explicit positive multiplier."""
    target = target.masked_fill(~valid, 0)
    loss = focal_per_pixel(logits, target) * (1 + (pos_weight - 1) * target)
    return loss.masked_fill(~valid, 0).sum()


def masked_spread_focal(logits, target, valid, spread_area, far_spread=None, *,
                        spread_weight, far_positive_multiplier=1.0):
    """Blend global and spread-area focal means, returning a valid-pixel sum."""
    spread_valid = valid & spread_area
    focal = focal_per_pixel(logits, target.masked_fill(~valid, 0)).masked_fill(~valid, 0)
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


def train_epoch(model, batches, optimizer, device, amp, loss_fn, distance_heads=False, *,
                counts=None, check_step=None):
    model.train()
    loss_sum = torch.zeros((), device=device)
    pixel_count = 0
    for x, target, valid, *extra_masks in batches:
        valid_count = int(valid.sum())
        if valid_count == 0:
            continue
        optimizer.zero_grad(set_to_none=True)
        extra_masks = [mask.to(device, non_blocking=True) for mask in extra_masks]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(x.to(device, non_blocking=True))
        if distance_heads:
            logits = routed_fire_logits(logits, extra_masks[-1])
        batch_loss = loss_fn(
            logits, target.to(device, non_blocking=True), valid.to(device, non_blocking=True),
            *extra_masks,
        )
        (batch_loss / valid_count).backward()
        if check_step is not None:
            check_step(logits, batch_loss, model)
        optimizer.step()
        if counts is not None:
            counts["optimizer_steps"] += 1
            counts["samples_seen"] += len(x)
        loss_sum += batch_loss.detach()
        pixel_count += valid_count
    if not pixel_count:
        raise ValueError("No valid training pixels were seen. Check the labels and batch_size.")
    return loss_sum.item() / pixel_count


@torch.inference_mode()
def validate(model, batches, labels, device, amp, loss_fn, distance_heads=False, *,
             check_logits=False):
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
        if check_logits and not torch.isfinite(logits).all():
            raise ValueError("Non-finite validation logits.")
        loss_sum += loss_fn(
            logits, target.to(device, non_blocking=True), valid.to(device, non_blocking=True),
            *extra_masks,
        )
        end = offset + len(x)
        probabilities[offset:end] = logits.float().sigmoid().squeeze(1).cpu().numpy()
        offset = end
    if offset != len(labels) or not np.isfinite(probabilities).all():
        raise ValueError("Validation predictions are incomplete or non-finite.")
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
    )


def build_model(cfg, *, restore=False):
    """Construct the configured model. Checkpoint restores need no source weights."""
    name = cfg.get("model", "unet")
    channels = INPUT_CHANNELS if cfg.get("channels") is None else cfg["channels"]
    segformer = name in ("segformer_b0_scratch", "segformer_b0_pretrained")
    if name != "unet":
        if not segformer and name not in RESNET_MODELS:
            raise ValueError(f"Unknown model: {name}")
        enhancements = ("fire_feature_mode", "distance_heads", "encoder_fusion",
                        "multiscale_context", "bottleneck_attention", "east_west_flip",
                        "spread_loss_weight", "features")
        if (channels != INPUT_CHANNELS or any(cfg.get(key) for key in enhancements)
                or cfg.get("far_positive_multiplier", 1.0) != 1.0):
            raise ValueError(f"{name} requires the original channels in order and no U-Net enhancements.")
        crop = cfg.get("crop_size")
        if name == "resnet18_hybrid_unet" and crop is not None:
            raise ValueError("The hybrid expects native 64x64 tiles; set crop_size to null.")
        if crop and crop < (29 if segformer else 32):
            raise ValueError(f"crop_size is too small for {name}.")
        if name in RESNET_MODELS and crop == 32 and cfg.get("batch_size") == 1:
            raise ValueError("32-pixel ResNet training requires batch_size >= 2.")
        if segformer:
            from .models.segformer import MIT_B0_CACHE, SegFormerB0
            weights = MIT_B0_CACHE if name == "segformer_b0_pretrained" and not restore else None
            return SegFormerB0(imagenet_path=weights)
        from .models.resnet_unet import ResNet18_Weights, ResNetUNet
        if name in BODY_SOURCES:
            model = ResNetUNet()
            if not restore:
                from .models.resnet_transfer import checkpoint_spec, load_encoder_body, verified_weights
                path, checksum = checkpoint_spec(name)
                load_encoder_body(model.encoder, verified_weights(path, checksum), model_name=name)
            return model
        weights = None
        if not restore and name != "resnet18_unet_scratch":
            weights = ResNet18_Weights.IMAGENET1K_V1
        return ResNetUNet(weights=weights, freeze_early=name == "resnet18_unet_frozen",
                         hybrid=name == "resnet18_hybrid_unet")

    fire_feature_mode = cfg.get("fire_feature_mode")
    if fire_feature_mode is not None and fire_feature_mode not in FIRE_FEATURE_MODES:
        raise ValueError("fire_feature_mode must be distance or distance_wind.")
    fusion = cfg.get("encoder_fusion")
    if fusion not in (None, "concat", "attention"):
        raise ValueError("encoder_fusion must be concat or attention.")
    if fusion and cfg.get("multiscale_context", False):
        raise ValueError("multiscale_context requires the single-stream encoder.")
    weather_channels = {"th", "vs", "tmmn", "tmmx", "sph", "pr"}
    weather_indices = (
        tuple(index for index, name in enumerate(channels) if name in weather_channels)
        if fusion else None
    )
    return UNET(
        in_channels=len(channels) + FIRE_FEATURE_MODES.get(fire_feature_mode, 0), features=cfg["features"],
        out_channels=2 if cfg.get("distance_heads", False) else 1,
        bottleneck_attention=cfg.get("bottleneck_attention", False),
        multiscale_context=cfg.get("multiscale_context", False),
        weather_indices=weather_indices, fusion_attention=fusion == "attention",
    )


def resolve_loss(cfg, device):
    loss_name = cfg.get("loss", "bce")
    spread_weight = cfg.get("spread_loss_weight", 0.0)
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
    elif loss_name in ("bce_unweighted", "bce_pos3"):
        weight = 3.0 if loss_name == "bce_pos3" else 1.0
        pos_weight = torch.tensor(weight, device=device, dtype=torch.float32)
        loss_fn = partial(masked_bce, pos_weight=pos_weight)
    elif loss_name == "focal_pos3":
        weight = 3.0
        loss_fn = partial(masked_weighted_focal, pos_weight=weight)
    elif loss_name == "dice":
        loss_fn = masked_dice
    elif loss_name == "focal":
        loss_fn = (
            partial(masked_spread_focal, spread_weight=spread_weight,
                    far_positive_multiplier=far_multiplier) if spread_weight else masked_focal
        )
    else:
        raise ValueError("loss must be bce, bce_unweighted, bce_pos3, dice, focal or focal_pos3.")
    return loss_fn, weight


def build_optimizer(model, cfg):
    """Keep the legacy AdamW group unless encoder and decoder rates are provided."""
    rates = {"encoder": cfg.get("encoder_learning_rate"), "decoder": cfg.get("decoder_learning_rate")}
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    parameters = trainable
    if any(rate is not None for rate in rates.values()):
        name = cfg.get("model")
        if any(rate is None or not math.isfinite(rate) or rate <= 0 for rate in rates.values()):
            raise ValueError("Differential LR requires two positive finite rates.")
        if name in ("segformer_b0_scratch", "segformer_b0_pretrained"):
            encoder = model.model.segformer
            decoder = (model.model.decode_head,)
        elif name == "resnet18_unet_pretrained":
            encoder = model.encoder
            decoder = (model.decoder, model.head)
        else:
            raise ValueError(f"Differential LR is unsupported for {name}.")
        groups = {
            "encoder": [p for p in encoder.parameters() if p.requires_grad],
            "decoder": [p for module in decoder for p in module.parameters() if p.requires_grad],
        }
        assigned = [id(p) for group in groups.values() for p in group]
        if sorted(assigned) != sorted(map(id, trainable)) or not all(groups.values()):
            raise ValueError("Optimizer groups must partition all trainable parameters.")
        parameters = [
            {"name": name, "params": group, "lr": rates[name]} for name, group in groups.items()
        ]
    return torch.optim.AdamW(parameters, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])


def train(cfg, resume=False, *, register=False):
    if cfg["epochs"] < 1 or cfg["patience"] < 1 or cfg["batch_size"] < 1:
        raise ValueError("epochs, patience and batch_size must be positive.")
    early_stopping = cfg.get("early_stopping", True)
    if not isinstance(early_stopping, bool):
        raise ValueError("early_stopping must be a boolean.")
    device_name = cfg["device"]
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Submit GPU training through Slurm or choose CPU.")
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    if register:
        meta = json.loads((Path(cfg["data_dir"]) / "meta.json").read_text(encoding="utf-8"))
        expected = {"train": 14979, "val": 1877}
        if (meta.get("subset") is not None or not meta.get("dataset_fingerprint_sha256")
                or {split: value["n"] for split, value in meta["splits"].items()} != expected
                or any(meta["overlap"].values())):
            raise ValueError("Official registration requires fingerprinted, disjoint train/validation-only data.")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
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
    loss_fn, weight = resolve_loss(cfg, device)
    spread_weight = cfg.get("spread_loss_weight", 0.0)
    far_multiplier = cfg.get("far_positive_multiplier", 1.0)
    distance_heads = cfg.get("distance_heads", False)

    _, val_labels = load_split("val", cfg["data_dir"])
    model = build_model(cfg, restore=resume).to(device)
    optimizer = build_optimizer(model, cfg)
    history = []
    best_epoch = 0
    if resume:
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
        settings = {key: value for key, value in cfg.items() if key != "epochs"}
        old_settings = {key: value for key, value in checkpoint["config"].items() if key != "epochs"}
        if settings != old_settings or checkpoint["pos_weight"] != weight:
            raise ValueError("Resume requires the same training configuration and class weight.")
        model.load_state_dict(checkpoint["model"])
        expected_groups = [(group.get("name"), group["lr"]) for group in optimizer.param_groups]
        if any("name" in group for group in optimizer.param_groups):
            saved_groups = [(group.get("name"), group["lr"])
                            for group in checkpoint["optimizer"]["param_groups"]]
            if saved_groups != expected_groups:
                raise ValueError("Saved differential optimizer groups disagree with the configuration.")
        optimizer.load_state_dict(checkpoint["optimizer"])
        history = checkpoint["history"]
        best_epoch = checkpoint["best_epoch"]
        if cfg["epochs"] < len(history):
            raise ValueError("epochs cannot be lower than the number of completed epochs.")
        if "torch_rng" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng"])
            if device.type == "cuda" and checkpoint.get("cuda_rng") is not None:
                torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    weight_info = f", pos_weight: {weight:.3f}" if weight is not None else ""
    if spread_weight:
        weight_info += f", spread_loss_weight: {spread_weight:g}"
    if far_multiplier > 1:
        weight_info += f", far_positive_multiplier: {far_multiplier:g}"
    if distance_heads:
        weight_info += ", distance_heads: near and far"
    print(f"Device: {device}, precision: {'bf16 autocast' if amp else 'fp32'}, "
          f"loss: {loss_name}{weight_info}", flush=True)

    for epoch in range(len(history) + 1, cfg["epochs"] + 1):
        if early_stopping and best_epoch and epoch - best_epoch > cfg["patience"]:
            print(f"Early stopping after epoch {epoch - 1}. Best epoch: {best_epoch}", flush=True)
            break
        loaders = make_loaders(cfg, channel_indices, device, epoch)
        # Drop the training loader after the call so its persistent Windows
        # workers exit before the validation iterator starts its workers.
        train_loader = loaders.pop("train")
        counts = {"optimizer_steps": 0, "samples_seen": 0,
                  "samples_available": len(train_loader.dataset),
                  "samples_dropped": len(train_loader.dataset) % cfg["batch_size"]}
        train_loss = train_epoch(model, train_loader, optimizer, device, amp, loss_fn,
                                 distance_heads, counts=counts)
        del train_loader
        _, val = validate(model, loaders["val"], val_labels, device, amp, loss_fn, distance_heads)
        del loaders  # Release persistent workers before the next epoch or final validation.
        if not math.isfinite(train_loss) or not math.isfinite(val["loss"]):
            raise ValueError(f"Non-finite loss at epoch {epoch}.")
        improved = not best_epoch or val["auc_pr"] > history[best_epoch - 1]["val"]["auc_pr"]
        if improved:
            best_epoch = epoch
            save_checkpoint(model.state_dict(), best_path)
        epoch_record = {"epoch": epoch, "train_loss": train_loss, "val": val, **counts}
        if cfg.get("model") == "segformer_b0_pretrained" or len(optimizer.param_groups) > 1:
            rates = {group.get("name", "shared"): group["lr"] for group in optimizer.param_groups}
            epoch_record["learning_rates"] = {
                name: rates[name] if name in rates else rates["shared"] for name in ("encoder", "decoder")
            }
        history.append(epoch_record)
        save_checkpoint({
            "config": cfg, "pos_weight": weight, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "history": history, "best_epoch": best_epoch,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        }, last_path)
        print(f"Epoch {epoch}/{cfg['epochs']} | train loss {train_loss:.4f} | "
              f"val loss {val['loss']:.4f} | AUC-PR {val['auc_pr']:.4f} | F1 {val['f1']:.4f}", flush=True)

    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
    val_loader = make_loaders(cfg, channel_indices, device, best_epoch)["val"]
    probabilities, metrics = validate(model, val_loader, val_labels, device, amp, loss_fn,
                                      distance_heads, check_logits=register)
    np.save(run_dir / "val_pred.npy", probabilities.astype(np.float16))
    (run_dir / "metrics.json").write_text(json.dumps({
        "best_epoch": best_epoch, "selected_threshold": 0.5, "loss": loss_name, "pos_weight": weight,
        "spread_loss_weight": spread_weight,
        "device": str(device), "amp_bf16": amp, "torch_version": str(torch.__version__),
        "val": metrics, "history": history,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved best epoch {best_epoch} and validation results to {run_dir}", flush=True)
    if register:
        from .experiment import record_run

        steps = (sum(epoch["optimizer_steps"] for epoch in history)
                 if all("optimizer_steps" in epoch for epoch in history) else None)
        study = cfg.get("improvement_study")
        study_metadata = {"study": study} if study else {}
        if cfg.get("model") == "segformer_b0_pretrained":
            from .models.segformer import MIT_B0_REVISION, MIT_B0_SHA256
            study_metadata.update(source_model="nvidia/mit-b0", source_revision=MIT_B0_REVISION,
                                  source_sha256=MIT_B0_SHA256,
                                  learning_rates=dict(encoder=cfg.get("encoder_learning_rate", cfg["learning_rate"]),
                                                      decoder=cfg.get("decoder_learning_rate", cfg["learning_rate"])))
        elif cfg.get("model") == "resnet18_unet_pretrained" and len(optimizer.param_groups) > 1:
            from .models.resnet_transfer import IMAGENET_SHA256
            study_metadata.update(source_model="torchvision/resnet18 IMAGENET1K_V1",
                                  source_sha256=IMAGENET_SHA256,
                                  learning_rates=history[-1]["learning_rates"])
        record_run(cfg, kind="improvement_study" if study else "official",
                   device=device, amp=amp, history=history,
                   best_epoch=best_epoch, metrics=metrics, runtime=time.perf_counter() - start,
                   steps=steps, artifacts=("config.yaml", "best.pt", "last.pt",
                                           "metrics.json", "val_pred.npy", "provenance.json"),
                   validation_scope="full", resumed=resume, **study_metadata)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/unet_bce.yaml")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--record-experiment", action="store_true",
                        help="Register a completed official train/validation run.")
    parser.add_argument("--smoke", action="store_true",
                        help="Run the isolated real SegFormer readiness check using config data_dir.")
    parser.add_argument("--smoke-workers", type=int, choices=(0, 2), default=0)
    parser.add_argument("--probe-workers", action="store_true",
                        help="In smoke mode, compare bounded zero/two-worker data loading.")
    args = parser.parse_args(argv)
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.smoke:
        if args.resume or args.record_experiment:
            parser.error("--smoke uses a fresh isolated directory and its own registry entry")
        from .smoke_training import run_smoke

        run_smoke(config["data_dir"], args.smoke_workers, probe=args.probe_workers)
    else:
        if args.probe_workers or args.smoke_workers:
            parser.error("worker diagnostic options require --smoke")
        train(config, resume=args.resume, register=args.record_experiment)


if __name__ == "__main__":
    main()
