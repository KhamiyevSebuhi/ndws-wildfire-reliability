"""Measure verified seed-42 NDWS checkpoints without training or test access."""
import argparse
import csv
import ctypes
import hashlib
import json
import os
import platform
import random
import subprocess
import time
import winreg
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torchvision
import transformers
import yaml

from src.data import load_split, load_stats, normalize
from src.metrics import compute_metrics
from src.train import build_model

ROOT = Path("results/phase6c")
REGISTRY = Path("results/phase6a/experiment_registry.json")
GROUPS = Path("results/phase6a/multiseed_summary.json")
GPU_BATCHES = (1, 8, 16, 32)
ROUNDS = (1, 2, 3)
MIB = 2 ** 20
WINDOWS = ((320, 352), (1152, 1184))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def command(*args):
    try:
        return subprocess.check_output(args, text=True, errors="replace", stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
        (field, ctypes.c_uint64) for field in
        ("total", "available", "page", "page_available", "virtual", "virtual_available", "extended")
    ]


def host_ram():
    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return dict(total_bytes=status.total, available_bytes=status.available, percent_used=status.load)


def snapshot(label):
    gpu = command("nvidia-smi", "--query-gpu=name,temperature.gpu,utilization.gpu,memory.used,"
                  "power.draw,pstate,clocks.sm,clocks.mem",
                  "--format=csv,noheader,nounits")
    return dict(label=label, local_time=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                gpu_fields="name,C,utilization_pct,memory_used_MiB,W,pstate,SM_MHz,memory_MHz",
                gpu=gpu, host_ram=host_ram())


def environment():
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        processor = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    gpu = torch.cuda.get_device_properties(0)
    return dict(
        cpu=processor, logical_cpus=os.cpu_count(), os=platform.platform(), python=platform.python_version(),
        gpu=gpu.name, gpu_vram_bytes=gpu.total_memory, driver=command(
            "nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"),
        torch=torch.__version__, torchvision=torchvision.__version__, transformers=transformers.__version__,
        cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), intra_op=torch.get_num_threads(),
        inter_op=torch.get_num_interop_threads(), cpu_parallel=torch.__config__.parallel_info(),
        matmul_precision=torch.get_float32_matmul_precision(), matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32, cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        native_bf16=torch.cuda.is_bf16_supported(including_emulation=False),
        cuda_fp16_autocast_available=torch.amp.is_autocast_available("cuda"),
        power_plan=command("powercfg", "/getactivescheme"), data_scope="validation only for numerical checks",
        code_base=command("git", "rev-parse", "HEAD"),
        protocol_sha256=digest(ROOT / "preregistration.md"),
        source_sha256={path: digest(Path(path)) for path in (
            "tools/phase6c/benchmark.py", "src/train.py", "src/models/unet.py",
            "src/models/resnet_unet.py", "src/models/segformer.py")})


def restore(row):
    run = Path(row["run_dir"])
    checked = {}
    for filename in ("config.yaml", "best.pt", "val_pred.npy"):
        checked[filename] = digest(run / filename)
        if checked[filename] != row["hashes"][filename]:
            raise ValueError(f"Artifact digest differs: {run / filename}")
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    assert cfg == row["config"] and cfg["seed"] == 42 and not cfg["amp"]
    model = build_model(cfg, restore=True).eval()
    model.load_state_dict(torch.load(run / "best.pt", weights_only=True, map_location="cpu"), strict=True)
    parameters = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert (parameters, trainable) == (row["parameter_count"], row["trainable"])
    receipt = dict(run_id=row["run_id"], code_commit=row["code_commit"], best_epoch=row["best_epoch"],
                   hashes=checked, strict_offline_restore=True, parameters=parameters, trainable=trainable,
                   frozen=parameters - trainable,
                   parameter_bytes=sum(p.numel() * p.element_size() for p in model.parameters()),
                   best_checkpoint_bytes=(run / "best.pt").stat().st_size,
                   last_checkpoint_bytes=(run / "last.pt").stat().st_size)
    return model, receipt


def evaluation_output(model, tensor, mode):
    with torch.autocast(tensor.device.type, dtype=torch.bfloat16, enabled=mode == "bf16"):
        logits = model(tensor)
    assert tuple(logits.shape) == (len(tensor), 1, 64, 64)
    if not torch.isfinite(logits).all():
        raise ValueError(f"{mode} validation logits are nonfinite")
    probabilities = logits.float().sigmoid().squeeze(1).cpu().numpy()
    assert np.isfinite(probabilities).all() and probabilities.min() >= 0 and probabilities.max() <= 1
    return probabilities


def probability_difference(value, reference, labels):
    valid = labels != -1
    difference = np.abs(value[valid] - reference[valid])
    changed = (value[valid] >= .5) != (reference[valid] >= .5)
    return dict(mean_abs=float(difference.mean()), max_abs=float(difference.max()),
                threshold_changes=int(changed.sum()), threshold_change_fraction=float(changed.mean()))


def numerical(row, model, values, labels, native_bf16):
    chunks = values.split(32)
    cpu = np.concatenate([evaluation_output(model, x, "fp32") for x in chunks])
    model.cuda()
    inputs = [x.cuda() for x in chunks]
    fp32 = np.concatenate([evaluation_output(model, x, "fp32") for x in inputs])
    repeat = np.concatenate([evaluation_output(model, x, "fp32") for x in inputs])
    archive = np.load(Path(row["run_dir"]) / "val_pred.npy", mmap_mode="r", allow_pickle=False)
    assert archive.shape == (1877, 64, 64) and archive.dtype == np.float16
    fp16 = np.concatenate([archive[a:b] for a, b in WINDOWS])
    archived = probability_difference(fp32, fp16.astype(np.float32), labels)
    archived["requantized_exact_fraction_all_pixels"] = float(np.mean(fp32.astype(np.float16) == fp16))
    ap_supported = min(np.count_nonzero(labels == 0), np.count_nonzero(labels == 1)) >= 100
    record = dict(run_id=row["run_id"], evaluation_mode=not any(m.training for m in model.modules()),
                  fp32_logits_and_probabilities_finite=True, output_shape=[32, 1, 64, 64],
                  repeat_exact=bool(np.array_equal(repeat, fp32)),
                  repeat_max_abs=float(np.max(np.abs(repeat - fp32))),
                  archived_float16=archived, cpu_vs_gpu_fp32=probability_difference(cpu, fp32, labels),
                  subset_fp32_ap=compute_metrics(fp32, labels)["auc_pr"] if ap_supported else None)
    assert record["evaluation_mode"] and record["repeat_exact"]
    record["bf16"] = {"eligible": False, "reason": "native BF16 unavailable"}
    if native_bf16:
        try:
            reduced = np.concatenate([evaluation_output(model, x, "bf16") for x in inputs])
        except (ValueError, RuntimeError) as exc:
            record["bf16"] = {"eligible": False, "reason": str(exc)}
        else:
            bf16 = probability_difference(reduced, fp32, labels)
            subset_ap = compute_metrics(reduced, labels)["auc_pr"] if ap_supported else None
            bf16.update(eligible=bf16["max_abs"] <= .10 and bf16["threshold_change_fraction"] <= .01,
                        subset_ap=subset_ap, subset_ap_delta=None if subset_ap is None else
                        subset_ap - record["subset_fp32_ap"])
            record["bf16"] = bf16
    model.cpu()
    return record


def primed_events(size):
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(size)]
    for start, end in pairs:
        start.record()
        end.record()
    torch.cuda.synchronize()
    return pairs


def gpu_forward(model, x, precision):
    events = primed_events(64)
    torch.cuda.empty_cache()
    baseline = dict(resident_allocated_mib=torch.cuda.memory_allocated() / MIB,
                    resident_reserved_mib=torch.cuda.memory_reserved() / MIB)
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16"):
        for _ in range(20):
            logits = model(x)
            del logits
        torch.cuda.synchronize()
        for start, end in events:
            start.record()
            logits = model(x)
            end.record()
            del logits
        torch.cuda.synchronize()
    memory = dict(**baseline, peak_allocated_mib=torch.cuda.max_memory_allocated() / MIB,
                  peak_reserved_mib=torch.cuda.max_memory_reserved() / MIB)
    return [start.elapsed_time(end) for start, end in events], memory


def gpu_request(model, x_host, x_device, precision):
    start, end = primed_events(1)[0]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16"):
        example = model(x_device)
    output = torch.empty(example.shape, dtype=example.dtype, pin_memory=True)
    del example
    torch.cuda.synchronize()
    wall, copy = [], []
    for index in range(32):
        t0 = time.perf_counter_ns()
        start.record()
        x_device.copy_(x_host, non_blocking=True)
        end.record()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16"):
            logits = model(x_device)
        output.copy_(logits, non_blocking=True)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter_ns() - t0) / 1e6
        if index >= 8:
            wall.append(elapsed)
            copy.append(start.elapsed_time(end))
        del logits
    return wall, copy


def cpu_forward(model, tensor):
    for _ in range(6):
        model(tensor)
    times = []
    for _ in range(15):
        start = time.perf_counter_ns()
        logits = model(tensor)
        times.append((time.perf_counter_ns() - start) / 1e6)
        del logits
    return times


def measure(models, synthetic, numerics, env):
    timings, memory, schedule = [], [], []
    eligible = {row["run_id"] for row in numerics if row["bf16"]["eligible"]}

    def collect(run, device, precision, batch, interval, rep, samples):
        assert all(ms > 0 and np.isfinite(ms) for ms in samples)
        timings.extend(dict(run_id=run, device=device, precision=precision, batch=batch,
                            interval=interval, round=rep, sample=i, milliseconds=ms)
                       for i, ms in enumerate(samples, 1))

    synthetic = synthetic.pin_memory()
    for device, salt in (("cuda", 20600), ("cpu", 20700)):
        for rep in ROUNDS:
            env["snapshots"].append(snapshot(f"{device} before round {rep}"))
            rng = random.Random(salt + rep)
            order = list(models)
            rng.shuffle(order)
            for run in order:
                model = models[run].to(device)
                batches = GPU_BATCHES if device == "cuda" else (1, 8)
                precisions = ("fp32", "bf16") if device == "cuda" and run in eligible else ("fp32",)
                cases = [(batch, mode) for batch in batches for mode in precisions]
                rng.shuffle(cases)
                schedule.append(dict(device=device, round=rep, run_id=run, cases=cases))
                for batch, mode in cases:
                    host = synthetic[:batch]
                    if device == "cpu":
                        collect(run, device, mode, batch, "forward", rep, cpu_forward(model, host))
                        continue
                    tensor = host.cuda()
                    times, peaks = gpu_forward(model, tensor, mode)
                    collect(run, device, mode, batch, "forward", rep, times)
                    memory.append(dict(run_id=run, precision=mode, batch=batch, round=rep, **peaks))
                    if batch in (1, 32):
                        wall, copy = gpu_request(model, host, tensor, mode)
                        collect(run, device, mode, batch, "host_request", rep, wall)
                        collect(run, device, mode, batch, "h2d", rep, copy)
                    del tensor
                model.cpu()
                if device == "cuda":
                    torch.cuda.empty_cache()
                print(f"{device} round {rep}: {run}", flush=True)
            env["snapshots"].append(snapshot(f"{device} after round {rep}"))
    return timings, memory, schedule


def summarize(timings, memory, roster, receipts, groups):
    cells = defaultdict(lambda: defaultdict(list))
    for row in timings:
        k = tuple(row[key] for key in ("run_id", "device", "precision", "batch", "interval"))
        cells[k][row["round"]].append(row["milliseconds"])
    index = {row["run_id"]: row for row in roster}
    records = []
    for (run, device, mode, batch, interval), rounds in sorted(cells.items()):
        assert sorted(rounds) == list(ROUNDS) and len({len(samples) for samples in rounds.values()}) == 1
        times = np.concatenate(list(rounds.values()))
        row = index[run]
        peaks = [m for m in memory if (m["run_id"], m["precision"], m["batch"]) == (run, mode, batch)
                 and interval == "forward" and device == "cuda"]
        ap = groups.get(row["configuration"], {}).get("overall_ap")
        record = dict(run_id=run, configuration=row["configuration"], device=device, precision=mode,
                      batch=batch, interval=interval, n=len(times),
                      median_ms=float(np.median(times)), mean_ms=float(times.mean()),
                      sd_ms=float(times.std(ddof=1)), p95_ms=float(np.quantile(times, .95)),
                      tiles_per_second=None if interval == "h2d" else float(batch * 1000 / times.mean()),
                      round_1_median_ms=float(np.median(rounds[1])),
                      round_2_median_ms=float(np.median(rounds[2])),
                      round_3_median_ms=float(np.median(rounds[3])),
                      peak_allocated_mib=max((m["peak_allocated_mib"] for m in peaks), default=None),
                      peak_reserved_mib=max((m["peak_reserved_mib"] for m in peaks), default=None),
                      validation_ap=ap["mean"] if ap else row["overall"]["auc_pr"],
                      validation_ap_sd=ap["sample_sd"] if ap else None, ap_seeds=3 if ap else 1,
                      parameters=receipts[run]["parameters"], training_wall_seconds_seed42=row["wall_seconds"],
                      training_peak_allocated_mib_seed42=row["peak_gpu_allocated_mib"])
        records.append(record)
    return records


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("raw_timings.csv", "metadata.json", "summary.json")):
        raise FileExistsError("Use a fresh --output directory for a benchmark repeat.")

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    assert torch.cuda.is_available() and torch.cuda.device_count() >= 1
    env = environment()
    env["snapshots"] = [snapshot("before validation checks")]
    registry = read_json(REGISTRY)
    groups = read_json(GROUPS)
    roster = [r for r in registry["runs"] if r["seed"] == 42 and r["category"] in ("A", "B", "E")]
    assert len(roster) == 7 and len({r["configuration"] for r in roster}) == 7
    for path, info in registry["validation_reconstruction_hashes"].items():
        assert digest(Path(path)) == info["sha256"]
    raw, target = load_split("val", "data/processed")
    values = torch.from_numpy(normalize(np.concatenate([raw[a:b] for a, b in WINDOWS]), load_stats()))
    labels = np.concatenate([target[a:b] for a, b in WINDOWS])
    assert tuple(values.shape) == (64, 12, 64, 64) and torch.isfinite(values).all()
    env["dataset_fingerprint"] = registry["dataset_fingerprint"]
    env["validation_blocks"] = WINDOWS
    env["validation_pixels"] = {str(label): int(np.count_nonzero(labels == label)) for label in (-1, 0, 1)}
    synthetic = torch.randn(32, 12, 64, 64, generator=torch.Generator().manual_seed(606))
    env["synthetic_inputs_sha256"] = hashlib.sha256(synthetic.numpy().tobytes()).hexdigest()
    models, receipts, numerics = {}, {}, []
    for row in roster:
        run = row["run_id"]
        model, receipts[run] = restore(row)
        models[run] = model
        numerics.append(numerical(row, model, values, labels, env["native_bf16"]))
        torch.cuda.empty_cache()
        print(f"Verified {run}; BF16 timing eligible={numerics[-1]['bf16']['eligible']}", flush=True)
    write_json(out / "checkpoint_receipts.json", receipts)
    write_json(out / "numerical_consistency.json", numerics)
    timings, memory, schedule = measure(models, synthetic, numerics, env)
    env["schedule"] = schedule
    records = summarize(timings, memory, roster, receipts, groups)
    write_csv(out / "raw_timings.csv", timings)
    write_csv(out / "gpu_memory.csv", memory)
    write_csv(out / "summary.csv", records)
    write_json(out / "summary.json", records)
    write_json(out / "metadata.json", env)


if __name__ == "__main__":
    main()
