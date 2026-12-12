"""Optional read-only timing observer for this one official CLI invocation."""
import functools
import hashlib
import json
import os
import statistics
import struct
import sys
import time
from pathlib import Path


def install(namespace):
    torch = namespace["torch"]
    from src.experiment import host_peak_mib

    pending = {}
    durations = []

    def wrap(name):
        return namespace[name]

    make_loaders = wrap("make_loaders")
    train_epoch = wrap("train_epoch")
    validate = wrap("validate")
    save_checkpoint = wrap("save_checkpoint")

    class TimedBatches:
        def __init__(self, batches):
            self.batches = batches

        def __iter__(self):
            start = time.perf_counter()
            iterator = iter(self.batches)
            pending["loader_fetch_seconds"] += time.perf_counter() - start
            while True:
                start = time.perf_counter()
                try:
                    batch = next(iterator)
                except StopIteration:
                    return
                pending["loader_fetch_seconds"] += time.perf_counter() - start
                yield batch

    @functools.wraps(make_loaders)
    def timed_make_loaders(*args, **kwargs):
        pending.clear()
        pending["start"] = time.perf_counter()
        result = make_loaders(*args, **kwargs)
        pending["loader_setup_seconds"] = time.perf_counter() - pending["start"]
        return result

    @functools.wraps(train_epoch)
    def timed_train(model, batches, *args, **kwargs):
        pending["loader_fetch_seconds"] = 0.0
        start = time.perf_counter()
        sampler_type = type(batches.sampler)
        iterate = sampler_type.__iter__
        digest = hashlib.sha256()
        seen = 0
        sample_limit = len(batches) * batches.batch_size

        def observed(sampler):
            nonlocal seen
            for index in iterate(sampler):
                if sampler is batches.sampler and seen < sample_limit:
                    digest.update(struct.pack("<q", index))
                    seen += 1
                yield index

        sampler_type.__iter__ = observed
        try:
            result = train_epoch(model, TimedBatches(batches), *args, **kwargs)
        finally:
            sampler_type.__iter__ = iterate
        pending["train_seconds"] = time.perf_counter() - start
        pending["train_order_sha256"] = digest.hexdigest()
        pending["train_order_samples"] = seen
        return result

    @functools.wraps(validate)
    def timed_validate(*args, **kwargs):
        start = time.perf_counter()
        result = validate(*args, **kwargs)
        pending["validation_seconds"] = time.perf_counter() - start
        return result

    @functools.wraps(save_checkpoint)
    def timed_save(state, path):
        start = time.perf_counter()
        result = save_checkpoint(state, path)
        pending["checkpoint_seconds"] = pending.get("checkpoint_seconds", 0.0) + time.perf_counter() - start
        if path.name == "last.pt":
            last = state["history"][-1]
            duration = time.perf_counter() - pending["start"]
            durations.append(duration)
            epoch = last["epoch"]
            best = state["best_epoch"]
            cfg = state["config"]
            entry = {
                **last, **{k: v for k, v in pending.items() if k != "start"},
                "epoch_seconds": duration, "best_epoch": best,
                "improved": best == epoch, "early_stopping_counter": epoch - best,
                "cumulative_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                "cumulative_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                "host_peak_working_set_mib": host_peak_mib(),
                "seconds_to_cap_estimate": statistics.median(durations[-3:]) * (cfg["epochs"] - epoch),
                "seconds_if_no_further_improvement_estimate": statistics.median(durations[-3:]) *
                    max(0, min(cfg["epochs"], best + cfg["patience"]) - epoch),
            }
            try:
                with (path.parent / "epoch_telemetry.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(entry, allow_nan=False) + "\n")
            except OSError as exc:
                print(f"Could not write telemetry at epoch {epoch}: {exc}", flush=True)
            print("Epoch telemetry", json.dumps(entry, allow_nan=False), flush=True)
        return result

    namespace.update(make_loaders=timed_make_loaders, train_epoch=timed_train,
                     validate=timed_validate, save_checkpoint=timed_save)


def attach(frame, event, arg):
    if event == "call" and frame.f_code.co_name == "train" and (
        frame.f_code.co_filename.replace("\\", "/").endswith("/src/train.py")
    ):
        sys.setprofile(None)
        install(frame.f_globals)


if os.getenv("NDWS_OFFICIAL_TELEMETRY") == "1":
    sys.setprofile(attach)
