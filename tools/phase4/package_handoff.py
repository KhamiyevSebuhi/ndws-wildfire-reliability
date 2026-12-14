"""Audit official runs and package validation predictions, without model inference."""
import argparse
import hashlib
import json
import math
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import yaml

from .analyze_multiseed import read_runs
from .verify_handoff import verify


def fingerprint(path):
    with path.open("rb") as stream:
        return {"bytes": path.stat().st_size, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("handoff/ndws_validation_multiseed.zip"))
    output = parser.parse_args().output
    if output.exists():
        raise FileExistsError(output)
    init = json.loads(Path("results/phase4_multiseed_initialization.json").read_text())
    rows, _, _ = read_runs(init)
    official = [json.loads(line) for line in Path("runs/experiment_registry.jsonl").read_text().splitlines()]
    assert {r["run_id"] for r in official if r["kind"] == "official"} == {r["run_id"] for r in rows.values()}
    assert sum(r["kind"] == "official" for r in official) == 15
    source = Path("data/processed")
    meta = json.loads((source / "meta.json").read_text())
    assert meta["dataset_fingerprint_sha256"] == init["dataset_fingerprint"]
    assert {k: v["n"] for k, v in meta["splits"].items()} == {"train": 14979, "val": 1877}
    common = None
    files = {}
    entries = []
    best_bytes = last_bytes = 0
    phase_seconds = []

    def add(path, name=None):
        path = Path(path)
        files[name or path.as_posix()] = path

    for row in rows.values():
        run = Path(row["checkpoint"]).parent
        config = yaml.safe_load((run / "config.yaml").read_text())
        assert config["seed"] == row["seed"] and Path(config["run_dir"]) == run
        settings = {k: v for k, v in config.items() if k not in {"model", "features", "seed", "run_dir"}}
        common = settings if common is None else common
        assert settings == common
        pred = np.load(row["predictions"], mmap_mode="r", allow_pickle=False)
        assert pred.shape == (1877, 64, 64) and pred.dtype == np.float16
        for tile in pred:
            assert np.isfinite(tile).all() and 0 <= tile.min() <= tile.max() <= 1
        receipt = json.loads((run / "verification.json").read_text())
        assert receipt["sampler"] == "sequential"
        for name in ("config.yaml", "metrics.json", "val_pred.npy", "verification.json", "provenance.json"):
            add(run / name)
        best_bytes += (run / "best.pt").stat().st_size
        last_bytes += (run / "last.pt").stat().st_size
        phase_seconds.append(receipt["timing"]["mean_validation_seconds"])
        entries.append({
            "model": row["model"], "architecture": config["model"], "seed": row["seed"],
            "run_id": row["run_id"], "best_epoch": row["best_epoch"],
            "configuration": (run / "config.yaml").as_posix(), "official_float32_metrics": row["metrics"],
            "probabilities": row["predictions"], "receipt": row["verification"],
            "provenance": (run / "provenance.json").as_posix(),
            "checkpoint": {"path": row["checkpoint"], **fingerprint(run / "best.pt"), "included": False},
        })
    add("docs/phase5a_yaqub_handoff.md", "README.md")
    add("tools/phase4/verify_handoff.py", "verify_handoff.py")
    add("results/phase4_multiseed_runs.csv")
    manifest = {
        "schema_version": 1, "scope": "validation", "dataset": "NDWS v2",
        "dataset_fingerprint": init["dataset_fingerprint"], "shape": [1877, 64, 64], "dtype": "float16",
        "sequence": "Original validation index order, sequential sampler, no drop_last.",
        "validation_reconstruction_hashes": {f"data/processed/{name}": fingerprint(source / name)
                                             for name in ("val_x.npy", "val_y.npy", "stats.json")},
        "runs": entries, "files": {name: fingerprint(path) for name, path in sorted(files.items())},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, path in sorted(files.items()):
            archive.write(path, name)
        archive.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
    with tempfile.TemporaryDirectory(prefix="handoff-verify-", dir=output.parent) as temporary:
        root = Path(temporary)
        with zipfile.ZipFile(output) as archive:
            assert set(archive.namelist()) == files.keys() | {"manifest.json"}
            archive.extractall(root)
        count = verify(root)

    report = {
        "archive": output.as_posix(), **fingerprint(output), "verified_files": count,
        "archive_members": count + 1, "official_runs": len(entries), "manifest": manifest,
        "best_checkpoint_bytes": best_bytes, "last_checkpoint_bytes": last_bytes,
        "float32_export_plan": {
            "tiles": 15 * 1877, "forward_batches": 15 * math.ceil(1877 / 32),
            "payload_bytes": 15 * 1877 * 64 * 64 * 4,
            "additional_bytes_vs_replacing_float16": 15 * 1877 * 64 * 64 * 2,
            "sum_recorded_validation_stage_seconds_proxy": sum(phase_seconds),
        },
    }
    Path("results/phase5a_handoff_receipt.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "manifest"}, indent=2))


if __name__ == "__main__":
    main()
