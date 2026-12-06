"""Measure shared Focal training steps on synthetic 64×64 CUDA tensors."""

import gc
import json
import statistics
import time
from pathlib import Path

import torch
import yaml

from .constants import N_CHANNELS, SIZE
from .train import build_model, masked_focal, train_epoch


def main():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This comparison requires CUDA with BF16 support.")
    device = torch.device("cuda")
    torch.set_num_threads(2)
    configs = ("unet_focal", "segformer_b0_scratch", "resnet18_unet_scratch",
               "resnet18_unet_frozen")
    for name in configs:
        cfg = yaml.safe_load(Path(f"configs/{name}.yaml").read_text())
        batch_size = cfg["batch_size"]
        for amp in (False, True):
            torch.manual_seed(cfg["seed"])
            model = build_model(cfg, restore=True).to(device)
            params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"],
                                          weight_decay=cfg["weight_decay"])
            x = torch.randn(batch_size, N_CHANNELS, SIZE, SIZE, pin_memory=True)
            y = (torch.rand(batch_size, 1, SIZE, SIZE) < .02).float().pin_memory()
            valid = (torch.rand_like(y) > .05).pin_memory()
            batch = [(x, y, valid)]
            for _ in range(5):
                train_epoch(model, batch, optimizer, device, amp, masked_focal)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(10):
                start = time.perf_counter()
                loss = train_epoch(model, batch, optimizer, device, amp, masked_focal)
                torch.cuda.synchronize()
                times.append((time.perf_counter() - start) * 1000)
            if not torch.isfinite(torch.tensor(loss)) or not all(
                p.grad is not None and torch.isfinite(p.grad).all() for p in params
            ):
                raise RuntimeError(f"Non-finite training result for {name}")
            print(json.dumps(dict(model=name, precision="bf16" if amp else "fp32",
                                  batch=batch_size, size=SIZE, warmup=5, measured=10,
                                  median_ms=statistics.median(times), min_ms=min(times),
                                  max_ms=max(times), samples_s=batch_size * 1000 / statistics.median(times),
                                  allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                                  reserved_mib=torch.cuda.max_memory_reserved() / 2**20)),
                  flush=True)
            del model, params, optimizer
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
