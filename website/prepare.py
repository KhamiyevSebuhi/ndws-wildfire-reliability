"""Optional audit of the small website inputs against the original research files."""

import argparse
import csv
import io
import json
import subprocess
from pathlib import Path

import numpy as np

from analysis.inputs import ROOT, checked_array
from .export import DATA, METRICS, read, records


def illustrations(root):
    """Select only the additional layers displayed by the explorer and paired view."""
    gallery = records("study/gallery.csv")
    run = gallery[0]["run_id"]
    reference = read("study/protocol.json")["runs"][run]
    manifest = json.loads((ROOT / "results/phase6a/validation_handoff_manifest.json").read_text("utf-8"))
    x_file = "data/processed/val_x.npy"
    layers = checked_array(root / x_file, manifest["validation_reconstruction_hashes"][x_file]["sha256"])
    single = checked_array(root / "handoff/validation_v2/runs" / run / "val_pred.npy", reference["sha256"])
    ids = np.array([int(r["tile_index"]) for r in gallery], dtype="<i4")
    # The export independently reconstructs which of 88 pairs has the largest support.
    pair = np.array([1684, 1747], dtype="<i4")
    return dict(ids=ids, layers=layers[ids], single=single[ids], pair=pair, elevation=layers[pair, 0])


def benchmarks(root):
    """Keep just the published columns used by the model comparison charts."""
    revision = read("phase10.json")["source_commit"]

    def rows(name):
        raw = subprocess.check_output(
            ["git", "show", f"{revision}:results/phase10_final/{name}.csv"], cwd=root
        )
        return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))

    transfer = [
        dict(arm=r["arm"], seed=int(r["seed"]), **{k: float(r[k]) for k in METRICS})
        for r in rows("transfer")
        if r["arm"] in ("T0", "T2") and r["policy"] == "terminal" and int(r["steps"]) == 6552
    ]
    efficiency = {r["case"]: r for r in rows("efficiency")}
    cost = []
    for row in rows("ensembles"):
        name = row["group"]
        stats = efficiency[name]
        cost.append(dict(name=name, ap=float(row["ap"]), params=int(stats["params"]),
                         ms=float(stats["gpu1_ms"]), passes=int(stats["passes"])))
    return dict(revision=revision, transfer=transfer, cost=cost)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT, help="Original experiment checkout")
    parser.add_argument("--out", type=Path, help="Write a new input directory instead of checking")
    args = parser.parse_args()
    arrays, scores = illustrations(args.repo), benchmarks(args.repo)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(args.out / "context.npz", **arrays)
        (args.out / "benchmarks.json").write_text(
            json.dumps(scores, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
        )
        print(f"Saved the validation subset to {args.out}")
        return
    with np.load(DATA / "context.npz", allow_pickle=False) as saved:
        if set(saved) != set(arrays):
            raise ValueError("Different context fields")
        for key, value in arrays.items():
            np.testing.assert_array_equal(saved[key], value, strict=True, err_msg=key)
    if scores != json.loads((DATA / "benchmarks.json").read_text("utf-8")):
        raise ValueError("Archived model benchmarks changed")
    print("Gallery, matched elevations, transfer runs and costs match the original inputs.")


if __name__ == "__main__":
    main()
