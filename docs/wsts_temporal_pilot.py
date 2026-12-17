"""Compare one and five days of VIIRS fire masks on identical WildfireSpreadTS windows."""

import argparse
from itertools import product
import json
from pathlib import Path
from statistics import mean
import math

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from src.metrics import average_precision
from src.models.unet import UNET
from .wsts_landcover import CLASSES, one_hot_landcover


DATA = Path("data/raw/wsts_pilot")
OUT = Path("runs/wsts_temporal_pilot")
SIZE = 128
SEED = 42
EPOCHS = 20
POOLING_MODES = ("max", "avg", "attention")
VEGETATION_HISTORY_ENVIRONMENTS = ("vegetation_daywise", "vegetation_levels_and_changes", "vegetation_history")
ENV_CHANNELS = {"vegetation": 3, "vegetation_daywise": 12, "vegetation_levels_and_changes": 27,
                "vegetation_history": 15,
                "terrain": 5, "landcover": len(CLASSES) + 1}


class DecoderSpatialGate(nn.Module):
    """Apply a local residual gate while preserving the initial decoder output."""

    def __init__(self, channels):
        super().__init__()
        self.local = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.gate = nn.Conv2d(channels, 1, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, x):
        return x * (1 + self.gate(self.local(x).relu()).tanh())


class DecoderChannelGate(nn.Module):
    """Assign one residual weight per decoder channel using a tile summary."""

    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(channels, 4), nn.ReLU(), nn.Linear(4, channels))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, x):
        weight = self.gate(x.mean(dim=(-2, -1))).tanh()
        return x * (1 + weight[:, :, None, None])


def combined_decoder_gate(channels):
    return nn.Sequential(DecoderChannelGate(channels), DecoderSpatialGate(channels))


def local_attention_weights(query, key):
    batch, channels, height, width = query.shape
    keys = F.unfold(key, 3, padding=1).reshape(batch, channels, 9, -1)
    valid = F.unfold(query.new_ones((1, 1, height, width)), 3, padding=1).bool()
    logits = (query.flatten(2).unsqueeze(2) * keys).sum(1, dtype=torch.float32) / math.sqrt(channels)
    return logits.masked_fill(~valid, -torch.inf).softmax(dim=1)


class DecoderLocalAttention(nn.Module):
    """Mix decoder features with content-dependent 3×3 attention."""

    def __init__(self, channels):
        super().__init__()
        self.query = nn.Conv2d(channels, 8, 1)
        self.key = nn.Conv2d(channels, 8, 1)
        self.value = nn.Conv2d(channels, 8, 1)
        self.project = nn.Conv2d(8, channels, 1)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self, x):
        batch, _, height, width = x.shape
        values = F.unfold(self.value(x), 3, padding=1).reshape(batch, 8, 9, -1)
        weights = local_attention_weights(self.query(x), self.key(x)).to(values.dtype)
        context = (values * weights.unsqueeze(1)).sum(dim=2).reshape(batch, 8, height, width)
        return x + self.project(context)


class DecoderLocalConv(nn.Module):
    """Learn an input-independent local kernel as an attention control."""

    def __init__(self, channels):
        super().__init__()
        self.mix = nn.Conv2d(channels, 3, 3, padding=1)
        self.project = nn.Conv2d(3, channels, 1)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self, x):
        return x + self.project(self.mix(x))


class DecoderAttentionHead(nn.Module):
    """Produce one logit by adaptively mixing neighboring one-channel values."""

    def __init__(self, pointwise):
        super().__init__()
        self.value = pointwise
        self.query = nn.Conv2d(pointwise.in_channels, 4, 1)
        self.key = nn.Conv2d(pointwise.in_channels, 4, 1)
        self.mix = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        center = self.value(x)
        weights = local_attention_weights(self.query(x), self.key(x)).to(center.dtype)
        neighbors = F.unfold(center, 3, padding=1)
        attended = (weights * neighbors).sum(dim=1).reshape_as(center)
        return center + self.mix.tanh().to(center.dtype) * (attended - center)


def decoder_conv_head(pointwise):
    head = nn.Conv2d(pointwise.in_channels, 1, 3, padding=1)
    with torch.no_grad():
        head.weight.zero_()
        head.weight[:, :, 1:2, 1:2].copy_(pointwise.weight)
        head.bias.copy_(pointwise.bias)
    return head


DECODER_HEADS = {"head_attention": DecoderAttentionHead, "head_conv": decoder_conv_head}


class HighResolutionSkipGate(nn.Module):
    """Condition the highest-resolution encoder skip on the decoder features."""

    def __init__(self, channels):
        super().__init__()
        self.encode_skip = nn.Conv2d(channels, 8, 1)
        self.encode_decoder = nn.Conv2d(channels, 8, 1)
        self.gate = nn.Conv2d(8, 1, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, skip, decoder):
        context = (self.encode_skip(skip) + self.encode_decoder(decoder)).relu()
        return skip * (1 + self.gate(context).tanh())


DECODER_GATES = {
    "spatial": DecoderSpatialGate,
    "channel": DecoderChannelGate,
    "combined": combined_decoder_gate,
    "local_qkv": DecoderLocalAttention,
    "local_conv": DecoderLocalConv,
}


class LocalAttentionPool(nn.Module):
    """Learn softmax weights inside each pooling window, starting from MaxPool."""

    def __init__(self, channels, size):
        super().__init__()
        self.size = size
        self.scale = nn.Parameter(torch.ones(1, channels, 1, 1, 1))
        self.position_bias = nn.Parameter(torch.zeros(1, channels, 1, 1, size * size))
        self.mix = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        size = self.size
        windows = x.unfold(2, size, size).unfold(3, size, size).flatten(-2)
        logits = windows.float() * self.scale + self.position_bias
        weights = logits.softmax(dim=-1).to(x.dtype)
        attended = (windows * weights).sum(dim=-1)
        maximum = F.max_pool2d(x, size, stride=size)
        return maximum + self.mix.tanh().to(x.dtype) * (attended - maximum)


def make_pool(mode, channels, size):
    if mode == "max":
        return nn.MaxPool2d(size, stride=size)
    if mode == "avg":
        return nn.AvgPool2d(size, stride=size)
    if mode == "attention":
        return LocalAttentionPool(channels, size)
    raise ValueError(f"Unknown pooling mode: {mode}")


class TemporalAttentionUNet(nn.Module):
    """Use today's fire pattern as the query for the four preceding days."""

    def __init__(self, decoder_gate=None, pooling=("max", "max"), environment=None):
        super().__init__()
        self.unet = UNET(in_channels=6, features=(16, 32, 64))
        self.frame_context = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.query = nn.Conv2d(16, 16, kernel_size=1)
        self.key = nn.Conv2d(16, 16, kernel_size=1, bias=False)
        self.age_bias = nn.Parameter(torch.zeros(4))
        nn.init.zeros_(self.key.weight)
        if decoder_gate == "skip":
            self.unet.high_resolution_skip_gate = HighResolutionSkipGate(16)
        elif decoder_gate in DECODER_HEADS:
            self.unet.final_conv = DECODER_HEADS[decoder_gate](self.unet.final_conv)
        elif decoder_gate is not None:
            self.unet.decoder_refinement = DECODER_GATES[decoder_gate](16)
        encoder_pool, temporal_pool = pooling
        if encoder_pool != "max":
            self.unet.first_pool = make_pool(encoder_pool, 16, 2)
        self.temporal_pool = make_pool(temporal_pool, 1, 4)
        if environment is not None:
            first = self.unet.downs[0].conv[0]
            expanded = nn.Conv2d(6 + ENV_CHANNELS[environment], first.out_channels,
                                 kernel_size=3, padding=1, bias=False)
            with torch.no_grad():
                expanded.weight.zero_()
                expanded.weight[:, :6].copy_(first.weight)
            self.unet.downs[0].conv[0] = expanded

    def forward(self, x):
        today_and_distance, history, other = x[:, :2], x[:, 2:6], x[:, 6:]
        frames = torch.cat((x[:, :1], history), dim=1)
        batch, days, image_height, image_width = frames.shape
        coarse = self.temporal_pool(frames.reshape(batch * days, 1, image_height, image_width))
        height, width = coarse.shape[-2:]
        coarse = coarse.reshape(batch, days, height, width)
        context = self.frame_context(coarse.reshape(batch * days, 1, height, width)).relu()
        context = context.reshape(batch, days, 16, height, width)
        query = self.query(context[:, 0]).unsqueeze(1)
        keys = self.key(context[:, 1:].reshape(batch * 4, 16, height, width)).reshape(
            batch, 4, 16, height, width,
        )
        attention_logits = (query * keys).sum(dim=2).float() / 4
        weights = (attention_logits + self.age_bias[None, :, None, None]).softmax(dim=1)
        weights = F.interpolate(4 * weights, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.unet(torch.cat((today_and_distance, history * weights, other), dim=1))


def load_windows(years, expected_events, *, environment=None, data_dir=None, wind_dir=None, static_dir=None,
                 vegetation_dir=None, full_distance=False, hour_dir=None, crop_rng=None, exterior=None,
                 original_hhmm=False):
    if environment in VEGETATION_HISTORY_ENVIRONMENTS:
        from .wsts_archive import vegetation_daywise

        if vegetation_dir is None:
            raise ValueError("Daywise vegetation changes require the full vegetation history cache.")
    if static_dir is not None:
        from .wsts_static_environment_data import COVER_CLASSES, TERRAIN_CHANNELS

        classes = np.asarray(COVER_CLASSES, dtype=np.uint8)[:, None, None]
    source = DATA if data_dir is None else data_dir
    paths = sorted(path for year in years for path in source.glob(f"{year}_fire_*.npz"))
    if len(paths) != expected_events:
        raise ValueError(f"Expected {expected_events} event files for {years}, found {len(paths)}.")
    inputs, targets, events = [], [], []
    for path in paths:
        with np.load(path) as event:
            fire = event["fire"]
            dates = event["dates"].astype("datetime64[D]")
        if hour_dir is not None:
            if wind_dir is None:
                raise ValueError("H4 uses the reserved wind-alignment channel.")
            with np.load(hour_dir / path.name) as record:
                raw = record["hhmm"]
                if not np.array_equal(record["dates"].astype("datetime64[D]"), dates):
                    raise ValueError(f"Detection dates differ for {path}.")
            if raw.shape != fire.shape or not np.array_equal(raw[4:-1] > 0, fire[4:-1]):
                raise ValueError(f"Detection grid differs for {path}.")
            hour = raw // 100 if original_hhmm or int(path.name[:4]) in (2018, 2019, 2021) else raw
            if hour.min() < 0 or hour.max() > 23:
                raise ValueError(f"Unexpected detection hour for {path}.")
        if static_dir is not None:
            with np.load(static_dir / path.name) as event:
                terrain_static, cover = event["terrain"], event["cover"]
                if np.datetime64(event["day"].item()) != dates[0]:
                    raise ValueError(f"Static environment date does not align in {path}.")
            if terrain_static.shape != (TERRAIN_CHANNELS, *fire.shape[-2:]) or cover.shape != fire.shape[-2:]:
                raise ValueError(f"Static environment grids do not align in {path}.")
        if wind_dir is not None:
            with np.load(wind_dir / path.name) as event:
                if not np.array_equal(dates, event["dates"].astype("datetime64[D]")):
                    raise ValueError(f"Wind dates do not align in {path}.")
                wind = event["wind"]
            if wind.shape != (len(fire), 3, *fire.shape[-2:]):
                raise ValueError(f"Wind grids do not align in {path}.")
        if environment in ("vegetation", *VEGETATION_HISTORY_ENVIRONMENTS):
            vegetation_source = DATA / "daily_vegetation" if vegetation_dir is None else vegetation_dir
            with np.load(vegetation_source / path.name) as event:
                if not np.array_equal(dates, event["dates"].astype("datetime64[D]")):
                    raise ValueError(f"Vegetation dates do not align in {path}.")
                daily_vegetation = event["vegetation"]
            if daily_vegetation.shape != (len(fire), 3, *fire.shape[-2:]):
                raise ValueError(f"Vegetation grids do not align in {path}.")
        elif environment == "terrain":
            with np.load(DATA / "terrain" / path.name) as event:
                if np.datetime64(event["first_date"].item()) != dates[0]:
                    raise ValueError(f"Terrain record date does not align in {path}.")
                terrain = event["terrain"]
            if terrain.shape != (ENV_CHANNELS["terrain"], *fire.shape[-2:]):
                raise ValueError(f"Terrain grid does not align in {path}.")
        elif environment == "landcover":
            with np.load(DATA / "landcover" / path.name) as event:
                if np.datetime64(event["first_date"].item()) != dates[0]:
                    raise ValueError(f"Land cover grid reference does not align in {path}.")
                landcover = event["landcover"]
            if landcover.shape != fire.shape[-2:]:
                raise ValueError(f"Land cover grid does not align in {path}.")
        if len(fire) != 14 or not np.all(np.diff(dates) == np.timedelta64(1, "D")):
            raise ValueError(f"Expected 14 aligned daily observations in {path}.")
        if min(fire.shape[-2:]) < SIZE:
            raise ValueError(f"{path} is smaller than the {SIZE}×{SIZE} crop.")
        for today in range(4, len(fire) - 1):
            rows, cols = np.nonzero(fire[today])
            if not len(rows):
                continue
            r = int(np.clip(np.median(rows) - SIZE // 2, 0, fire.shape[1] - SIZE))
            c = int(np.clip(np.median(cols) - SIZE // 2, 0, fire.shape[2] - SIZE))
            if crop_rng is not None:
                # Only use today's observations. Preserve window identity and source count.
                original = fire[today, r:r + SIZE, c:c + SIZE]
                if not original.any():
                    continue
                dr, dc = crop_rng.integers(-4, 5, size=2)
                rr = int(np.clip(r + dr, 0, fire.shape[1] - SIZE))
                cc = int(np.clip(c + dc, 0, fire.shape[2] - SIZE))
                active_r, active_c = np.nonzero(original)
                if (fire[today, rr:rr + SIZE, cc:cc + SIZE].sum() == len(active_r)
                        and np.all((active_r+r >= rr) & (active_r+r < rr+SIZE))
                        and np.all((active_c+c >= cc) & (active_c+c < cc+SIZE))):
                    r, c = rr, cc
            context = fire[today - 4:today + 2, r:r + SIZE, c:c + SIZE]
            current = context[-2]
            if not current.any():
                continue
            if wind_dir is None:
                distance = distance_transform_edt(~current)
            else:
                distance, nearest = distance_transform_edt(~current, return_indices=True)
            # H3 changes only the distance input. Keep wind alignment crop-relative.
            feature_distance = distance
            if full_distance:
                feature_distance = distance_transform_edt(~fire[today])[r:r + SIZE, c:c + SIZE]
            features = (current[None], 1 / (1 + feature_distance[None]), context[:4])
            if wind_dir is not None:
                local_wind = wind[today, :, r:r + SIZE, c:c + SIZE]
                row, col = np.indices(current.shape)
                along = local_wind[0] * (row - nearest[0]) + local_wind[1] * (col - nearest[1])
                alignment = np.divide(along, distance, out=np.zeros(current.shape, dtype=np.float32), where=distance > 0)
                if hour_dir is not None:
                    alignment = hour[today, r:r + SIZE, c:c + SIZE] / 24.0
                features += (local_wind, alignment[None])
            if environment == "vegetation":
                features += (daily_vegetation[today, :, r:r + SIZE, c:c + SIZE],)
            elif environment in VEGETATION_HISTORY_ENVIRONMENTS:
                history = daily_vegetation[today - 4:today + 1, :, r:r + SIZE, c:c + SIZE]
                if environment in ("vegetation_levels_and_changes", "vegetation_history"):
                    features += (history.reshape(-1, SIZE, SIZE),)
                if environment != "vegetation_history":
                    features += (vegetation_daywise(history),)
            elif environment == "terrain":
                features += (terrain[:, r:r + SIZE, c:c + SIZE],)
            elif environment == "landcover":
                features += (one_hot_landcover(landcover[r:r + SIZE, c:c + SIZE]),)
            if static_dir is not None:
                features += (terrain_static[:, r:r + SIZE, c:c + SIZE],
                             classes == cover[r:r + SIZE, c:c + SIZE])
            if exterior is not None:
                if hour_dir is None or wind_dir is None:
                    raise ValueError("Exterior graph requires wind and time observations")
                features += (exterior(fire[today],wind[today],hour[today],r,c,SIZE)[None],)
            inputs.append(np.concatenate(features, axis=0))
            targets.append(np.where(current, -1, context[-1].astype(np.int8)))
            events.append(path.stem)
    return np.asarray(inputs, dtype=np.float32), np.asarray(targets, dtype=np.int8), np.asarray(events)


def tensors(x, target, days):
    if days == 1:
        x = x.copy()
        x[:, 2:6] = 0
    return TensorDataset(torch.from_numpy(x), torch.from_numpy(target))


def metrics(scores, targets, events):
    valid = targets != -1
    actual = targets == 1
    results = {}
    for event in np.unique(events):
        mask = valid & (events == event)[:, None, None]
        if actual[mask].any():
            results[event] = average_precision(scores[mask], actual[mask])
    return {
        "ap_new": average_precision(scores[valid], actual[valid]),
        "mean_positive_event_ap_new": mean(results.values()),
        "per_event_ap_new": results,
    }


def build_model(temporal_attention, decoder_gate=None, pooling=("max", "max"), *, environment=None):
    if temporal_attention:
        return TemporalAttentionUNet(decoder_gate=decoder_gate, pooling=pooling, environment=environment)
    return UNET(in_channels=6, features=(16, 32, 64))


@torch.inference_mode()
def predict(model, loader, device, amp):
    model.eval()
    scores = []
    for x, _ in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(x.to(device))[:, 0]
        scores.append(logits.float().sigmoid().cpu().numpy())
    return np.concatenate(scores)


def spread_bce(logits, targets, pos_weight, hard_negative_extra=0.0):
    valid = targets != -1
    logits = logits.float()[valid]
    positive = targets[valid] == 1
    loss = F.binary_cross_entropy_with_logits(logits, positive.float(), pos_weight=pos_weight)
    if hard_negative_extra:
        negative_logits = logits[~positive]
        count = min(negative_logits.numel(), math.ceil(logits.numel() * 0.01))
        hardest = negative_logits.topk(count, sorted=False).values
        loss = loss + hard_negative_extra * F.softplus(hardest).sum() / logits.numel()
    return loss


def train_variant(days, training, validation, device, *, temporal_attention=False, decoder_gate=None,
                  pooling=("max", "max"), environment=None, seed=SEED, out=None, artifact_name=None,
                  max_steps=None, sampling_weights=None, hard_negative_extra=0.0, model_factory=None,
                  extra_objective=None):
    train_x, train_y, _ = training
    val_x, val_y, events = validation
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    sampler = None if sampling_weights is None else WeightedRandomSampler(
        sampling_weights, len(train_y), replacement=True, generator=torch.Generator().manual_seed(seed),
    )
    loader = DataLoader(tensors(train_x, train_y, days), batch_size=8, shuffle=sampler is None,
                        sampler=sampler, generator=generator, drop_last=max_steps is not None)
    val_loader = DataLoader(tensors(val_x, val_y, days), batch_size=8)
    model = (build_model(temporal_attention, decoder_gate, pooling, environment=environment)
             if model_factory is None else model_factory()).to(device)
    name = "5_day_attention" if temporal_attention else f"{days}_day"
    if decoder_gate is not None:
        name = f"5_day_decoder_{decoder_gate}"
    if artifact_name is not None:
        name = artifact_name
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    pos_weight = torch.tensor(20.0, device=device)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    budget_epochs = EPOCHS if max_steps is None else math.ceil(max_steps / len(loader))
    step = 0
    for epoch in range(1, budget_epochs + 1):
        model.train()
        losses = []
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(x)[:, 0]
            loss = spread_bce(logits, y, pos_weight, hard_negative_extra)
            if extra_objective is not None:
                loss = loss + extra_objective(logits, y, x)
            loss.backward()
            optimizer.step()
            step += 1
            losses.append(loss.detach())
            if step == max_steps:
                break
        print(f"{name} | epoch {epoch}/{budget_epochs} | steps {step} | "
              f"train loss {torch.stack(losses).mean().item():.5f}",
              flush=True)
    scores = predict(model, val_loader, device, amp)
    output = OUT if out is None else out
    torch.save(model.state_dict(), output / f"{name}.pt")
    np.save(output / f"{name}_scores.npy", scores)
    return metrics(scores, val_y, events)


def describe(data):
    _, y, events = data
    return {"events_used": int(len(np.unique(events))), "windows": len(y),
            "eligible_pixels": int((y != -1).sum()), "new_fire_pixels": int((y == 1).sum())}


def compare_attention(training, validation, device):
    previous = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    if (previous["seed"], previous["epochs"], previous["device"], previous["train"], previous["validation"]) != (
        SEED, EPOCHS, str(device), describe(training), describe(validation),
    ):
        raise ValueError("The attention comparison must reuse the original pilot conditions.")
    _, val_y, events = validation
    baseline_scores = np.load(OUT / "5_day_scores.npy")
    baseline = metrics(baseline_scores, val_y, events)
    if baseline != previous["five_days"]:
        raise ValueError("Saved baseline predictions do not match the pilot's validation metrics.")
    attention = train_variant(5, training, validation, device, temporal_attention=True)
    deltas = {name: attention["per_event_ap_new"][name] - score
              for name, score in baseline["per_event_ap_new"].items()}
    summary = {
        "seed": SEED, "epochs": EPOCHS, "device": str(device),
        "train": describe(training), "validation": describe(validation), "five_days": baseline,
        "five_days_attention": attention, "delta_ap_new": attention["ap_new"] - baseline["ap_new"],
        "events_improved": sum(delta > 0 for delta in deltas.values()), "per_event_deltas": deltas,
    }
    report = json.dumps(summary, indent=2)
    (OUT / "attention_comparison.json").write_text(report + "\n", encoding="utf-8")
    print(report, flush=True)


def confirm_seeds(training, validation, device):
    pilot = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    attention = json.loads((OUT / "attention_comparison.json").read_text(encoding="utf-8"))
    conditions = {"epochs": EPOCHS, "device": str(device), "train": describe(training),
                  "validation": describe(validation)}
    if any(result[key] != value for result in (pilot, attention) for key, value in conditions.items()):
        raise ValueError("Seed confirmation must use the same conditions as the first pilot.")
    models = ("one_day", "five_days", "five_days_attention")
    pairs = [{"seed": SEED, "one_day": pilot["one_day"], "five_days": pilot["five_days"],
              "five_days_attention": attention["five_days_attention"]}]
    for seed in (43, 44):
        folder = OUT / f"seed_{seed}"
        folder.mkdir(exist_ok=True)
        print(f"Seed {seed}", flush=True)
        pair = {"seed": seed}
        for name, days in zip(models, (1, 5, 5)):
            pair[name] = train_variant(days, training, validation, device, seed=seed, out=folder,
                                       temporal_attention=name == "five_days_attention")
        (folder / "metrics.json").write_text(json.dumps(pair, indent=2) + "\n", encoding="utf-8")
        pairs.append(pair)
        summary = {**conditions, "pairs": pairs, "mean": {}}
        for name in models:
            summary["mean"][name] = {
                key: mean(pair[name][key] for pair in pairs)
                for key in ("ap_new", "mean_positive_event_ap_new")
            }
        summary["mean_history_delta"] = mean(pair["five_days"]["ap_new"] - pair["one_day"]["ap_new"]
                                             for pair in pairs)
        summary["mean_attention_delta"] = mean(pair["five_days_attention"]["ap_new"] - pair["five_days"]["ap_new"]
                                               for pair in pairs)
        temp = OUT / "seed_confirmation.tmp"
        temp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        temp.replace(OUT / "seed_confirmation.json")
        print(json.dumps({"completed_seed": seed, "mean": summary["mean"],
                          "history_delta": summary["mean_history_delta"],
                          "attention_delta": summary["mean_attention_delta"]}), flush=True)


def test_2020(device, *, extra=False):
    from .wsts_archive import EXTRA_TEST, TEST_EVENTS

    if extra:
        previous = {path.name for path in DATA.glob("2020_fire_*.npz")}
        sampled = {path.name for path in EXTRA_TEST.glob("2020_fire_*.npz")}
        if previous & sampled or len(previous) != TEST_EVENTS:
            raise ValueError("The additional 2020 set must be disjoint from the original 2020 sample.")
    x, targets, events = data = load_windows((2020,), expected_events=TEST_EVENTS,
                                            data_dir=EXTRA_TEST if extra else None)
    names = {"one_day": (1, "1_day"), "five_days": (5, "5_day"),
             "five_days_attention": (5, "5_day_attention")}
    loaders = {days: DataLoader(tensors(x, targets, days), batch_size=8) for days in (1, 5)}
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    output = OUT / ("test_2020_extra" if extra else "test_2020")
    output.mkdir(exist_ok=True)
    summary = {"year": 2020, "events_sampled": TEST_EVENTS, "test": describe(data), "seeds": []}
    for seed in (42, 43, 44):
        original_dir = OUT if seed == 42 else OUT / f"seed_{seed}"
        result = {"seed": seed}
        for name, (days, filename) in names.items():
            model = build_model(name == "five_days_attention").to(device)
            weights = torch.load(original_dir / f"{filename}.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(weights)
            scores = predict(model, loaders[days], device, amp)
            np.save(output / f"seed_{seed}_{filename}_scores.npy", scores)
            result[name] = metrics(scores, targets, events)
            print(f"2020 | seed {seed} | {name} | AP-new {result[name]['ap_new']:.5f}", flush=True)
        summary["seeds"].append(result)
    summary["mean"] = {
        name: {key: mean(seed[name][key] for seed in summary["seeds"])
               for key in ("ap_new", "mean_positive_event_ap_new")}
        for name in names
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"test": summary["test"], "mean": summary["mean"]}), flush=True)


def far_budget_metrics(scores, x, targets):
    # The distance channel is 1/(1+d) and both models use the same eligible pixels.
    far = (targets != -1) & (x[:, 1] < np.float32(1 / 6))
    far_scores = scores[far]
    far_targets = targets[far] == 1
    budget = max(1, len(far_scores) // 100)
    order = np.random.default_rng(42).permutation(len(far_scores))
    ranked = order[np.argsort(-far_scores[order], kind="stable")[:budget]]
    hits = int(far_targets[ranked].sum())
    return {"budget": budget, "hits": hits, "precision": hits / budget}


def compare_temporal_variant(training, validation, device, gate=None, *, environment=None):
    prior = json.loads((OUT / "seed_confirmation.json").read_text(encoding="utf-8"))
    conditions = {"epochs": EPOCHS, "device": str(device), "train": describe(training),
                  "validation": describe(validation)}
    if any(prior[key] != value for key, value in conditions.items()):
        raise ValueError("The comparison requires the original validation conditions.")
    x, targets, events = validation
    if environment == "vegetation":
        variant = "vegetation_daily"
    else:
        variant = environment or f"decoder_{gate}"
    output = OUT / variant
    output.mkdir(exist_ok=True)
    pairs = []
    for seed_data in prior["pairs"]:
        seed = seed_data["seed"]
        source = OUT if seed == SEED else OUT / f"seed_{seed}"
        baseline_scores = np.load(source / "5_day_attention_scores.npy")
        baseline = metrics(baseline_scores, targets, events)
        if baseline != seed_data["five_days_attention"]:
            raise ValueError(f"Saved seed {seed} scores do not match the temporal baseline.")
        baseline["far_top_1pct"] = far_budget_metrics(baseline_scores, x, targets)
        run = output / f"seed_{seed}"
        run.mkdir(exist_ok=True)
        prediction_file = run / f"5_day_{variant}_scores.npy"
        if not (prediction_file.is_file() and (run / f"5_day_{variant}.pt").is_file()):
            print(f"{variant} | seed {seed}", flush=True)
            train_variant(5, training, validation, device, temporal_attention=True, decoder_gate=gate,
                          environment=environment, seed=seed, out=run, artifact_name=f"5_day_{variant}")
        variant_scores = np.load(prediction_file)
        result = metrics(variant_scores, targets, events)
        result["far_top_1pct"] = far_budget_metrics(variant_scores, x, targets)
        pairs.append({"seed": seed, "baseline": baseline, variant: result})
        differences = [row[variant]["ap_new"] - row["baseline"]["ap_new"] for row in pairs]
        summary = {**conditions, "pairs": pairs, "mean_delta_ap_new": mean(differences)}
        if environment is not None:
            summary[f"valid_{environment}_fraction"] = {
                "train": float(training[0][:, -1].mean()),
                "validation": float(x[:, -1].mean()),
            }
        temporary = output / "summary.tmp"
        temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output / "summary.json")
        print(f"Seed {seed}: AP-new {baseline['ap_new']:.5f} -> {result['ap_new']:.5f}; "
              f"far top 1% {baseline['far_top_1pct']['hits']} -> {result['far_top_1pct']['hits']}", flush=True)


def compare_pooling(training, validation, device):
    prior = json.loads((OUT / "seed_confirmation.json").read_text(encoding="utf-8"))
    conditions = {"epochs": EPOCHS, "device": str(device), "train": describe(training),
                  "validation": describe(validation)}
    if any(prior[key] != value for key, value in conditions.items()):
        raise ValueError("Pooling comparison requires the original validation conditions.")
    x, targets, events = validation
    output = OUT / "pooling_comparison"
    output.mkdir(exist_ok=True)
    results = []
    for encoder, temporal in product(POOLING_MODES, repeat=2):
        name = f"{encoder}_{temporal}"
        seeds = []
        for baseline in prior["pairs"]:
            seed = baseline["seed"]
            if (encoder, temporal) == ("max", "max"):
                source = OUT if seed == SEED else OUT / f"seed_{seed}"
                score_path = source / "5_day_attention_scores.npy"
            else:
                run = output / name / f"seed_{seed}"
                run.mkdir(parents=True, exist_ok=True)
                score_path = run / f"{name}_scores.npy"
                if not (score_path.is_file() and (run / f"{name}.pt").is_file()):
                    print(f"Pooling: encoder={encoder}, temporal={temporal}, seed={seed}", flush=True)
                    train_variant(5, training, validation, device, temporal_attention=True,
                                  pooling=(encoder, temporal), seed=seed, out=run, artifact_name=name)
            scores = np.load(score_path)
            result = metrics(scores, targets, events)
            if name == "max_max" and result != baseline["five_days_attention"]:
                raise ValueError(f"Saved seed {seed} scores do not match the temporal baseline.")
            seeds.append({"seed": seed, **result, "far_top_1pct": far_budget_metrics(scores, x, targets)})
        row = {"encoder": encoder, "temporal": temporal, "seeds": seeds,
               "mean_ap_new": mean(result["ap_new"] for result in seeds),
               "mean_event_ap_new": mean(result["mean_positive_event_ap_new"] for result in seeds),
               "mean_far_top_1pct_hits": mean(result["far_top_1pct"]["hits"] for result in seeds)}
        results.append(row)
        tmp = output / "summary.tmp"
        tmp.write_text(json.dumps({**conditions, "variants": results}, indent=2) + "\n", encoding="utf-8")
        tmp.replace(output / "summary.json")
        print(f"{name}: AP-new {row['mean_ap_new']:.5f}, "
              f"mean far top-1% hits {row['mean_far_top_1pct_hits']:.1f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--attention", action="store_true", help="Compare temporal attention with the saved five-day pilot.")
    variants.add_argument("--confirm", action="store_true", help="Repeat all three variants with seeds 43 and 44.")
    variants.add_argument("--test-2020", action="store_true", help="Evaluate the frozen pilot models on sampled 2020 events.")
    variants.add_argument("--test-2020-extra", action="store_true",
                          help="Evaluate the frozen pilot models on a disjoint sample of the 2020 events.")
    variants.add_argument("--decoder-spatial", dest="decoder_gate", action="store_const", const="spatial",
                          help="Test a local residual spatial decoder gate on validation.")
    variants.add_argument("--decoder-channel", dest="decoder_gate", action="store_const", const="channel",
                          help="Test a residual channel decoder gate on validation.")
    variants.add_argument("--decoder-combined", dest="decoder_gate", action="store_const", const="combined",
                          help="Test a channel gate followed by a spatial gate on validation.")
    variants.add_argument("--decoder-local", action="store_true",
                          help="Compare local Q/K/V attention with a local convolution control.")
    variants.add_argument("--decoder-head", action="store_true",
                          help="Replace the 1×1 output head with attention or convolution.")
    variants.add_argument("--decoder-skip", dest="decoder_gate", action="store_const", const="skip",
                          help="Gate the highest-resolution skip with decoder features.")
    variants.add_argument("--pooling", action="store_true", help="Compare all nine encoder/temporal pooling combinations.")
    variants.add_argument("--vegetation", dest="environment", action="store_const", const="vegetation",
                          help="Compare same-day NDVI/EVI2 against mask-only input.")
    variants.add_argument("--terrain", dest="environment", action="store_const", const="terrain",
                          help="Compare terrain inputs against mask-only input.")
    variants.add_argument("--landcover", dest="environment", action="store_const", const="landcover",
                          help="Compare static NLCD 2011 land cover against mask-only input.")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.test_2020 or args.test_2020_extra:
        test_2020(device, extra=args.test_2020_extra)
        return
    training = load_windows((2019, 2021), expected_events=24, environment=args.environment)
    validation = load_windows((2018,), expected_events=12, environment=args.environment)
    if args.environment is not None:
        compare_temporal_variant(training, validation, device, environment=args.environment)
        return
    if args.pooling:
        compare_pooling(training, validation, device)
        return
    if args.decoder_head:
        for gate in DECODER_HEADS:
            compare_temporal_variant(training, validation, device, gate)
        return
    if args.decoder_local:
        for gate in ("local_qkv", "local_conv"):
            compare_temporal_variant(training, validation, device, gate)
        return
    if args.decoder_gate:
        compare_temporal_variant(training, validation, device, args.decoder_gate)
        return
    if args.confirm:
        confirm_seeds(training, validation, device)
        return
    if args.attention:
        compare_attention(training, validation, device)
        return
    summary = {"seed": SEED, "epochs": EPOCHS, "device": str(device),
               "train": describe(training), "validation": describe(validation)}
    print(json.dumps(summary), flush=True)
    summary["one_day"] = train_variant(1, training, validation, device)
    summary["five_days"] = train_variant(5, training, validation, device)
    summary["delta_ap_new"] = summary["five_days"]["ap_new"] - summary["one_day"]["ap_new"]
    report = json.dumps(summary, indent=2)
    (OUT / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
