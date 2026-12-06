"""Tiny synthetic FP32 benchmark: python -m src.benchmark_segformer --device cpu.

No data files, optimizer steps, checkpoints, or training-duration estimates.
"""

import argparse
import json
import statistics
import time

import torch
from torch.nn import functional as F

from .constants import N_CHANNELS, SIZE
from .models.segformer import SegFormerB0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch runtime")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    device = torch.device(args.device)
    model = SegFormerB0().to(device)
    x = torch.randn(2, N_CHANNELS, SIZE, SIZE, device=device)
    target = torch.randint(0, 2, (2, 1, SIZE, SIZE), device=device).float()

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def forward():
        with torch.no_grad():
            return model(x)

    def backward():
        model.zero_grad(set_to_none=True)
        output = model(x)
        F.binary_cross_entropy_with_logits(output, target).backward()
        return output

    timings = {}
    peaks = {}
    for name, step, training in (("forward", forward, False), ("forward_backward", backward, True)):
        model.train(training)
        for _ in range(2):
            step()
        sync()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        durations = []
        for _ in range(5):
            sync()
            start = time.perf_counter()
            output = step()
            sync()
            durations.append(1000 * (time.perf_counter() - start))
        timings[name] = {"median_ms": statistics.median(durations), "samples_ms": durations}
        peaks[name] = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None

    print(json.dumps({
        "device": str(device), "torch": torch.__version__, "precision": "float32",
        "cpu_threads": torch.get_num_threads(), "seed": 42, "batch_size": 2,
        "input_shape": list(x.shape), "output_shape": list(output.shape),
        "warmup_iterations": 2, "measured_iterations": 5,
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "timings": timings, "peak_allocated_gpu_bytes": peaks,
    }, indent=2))


if __name__ == "__main__":
    main()
