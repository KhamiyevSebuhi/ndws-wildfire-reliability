"""Convert raw NDWS TFRecords to .npy arrays + train-only normalization stats.

    python -m src.prepare_data                     # full dataset
    python -m src.prepare_data --subset 200        # quick dev version (200 tiles/split)

Output (data/processed/):
    {split}_x.npy   float32 (N, 12, 64, 64)  raw values, channel order = constants.INPUT_CHANNELS
    {split}_y.npy   int8    (N, 64, 64)      1 fire, 0 no fire, -1 unknown
    stats.json      per-channel clip range, mean, std (computed on TRAIN ONLY)
    meta.json       sample counts, source files, sanity-check results
and docs/data_notes.md (local, not in git), a human-readable confirmation of the data.
"""

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np

from .constants import (INPUT_CHANNELS, MISSING_TEMP_K, N_CHANNELS, PREV_FIRE_IDX, SIZE,
                        SPLIT_FILE_KEYS, SPLITS, TARGET, TMMX_IDX, WEATHER_IDX)
from .tfrecord_io import count_records, iter_examples

CLIP_PCT = (0.1, 99.9)  # robust clip range, from train only
STATS_TILES = 2000      # tiles used to estimate the percentiles


def find_files(raw_dir, splits=SPLITS):
    raw_dir = Path(raw_dir)
    files = {}
    for split in splits:
        key = SPLIT_FILE_KEYS[split]
        found = sorted(p for p in raw_dir.rglob("*.tfrecord*") if f"_{key}_" in p.name or p.name.startswith(f"{key}_"))
        files[split] = found
    if not any(files.values()):
        raise FileNotFoundError(
            f"No *.tfrecord files under {raw_dir}. Download the data first: "
            "run `python -m src.download_data` (see README.md).")
    for split, fs in files.items():
        if not fs:
            raise FileNotFoundError(f"No TFRecord files for split '{split}' (expected '_{SPLIT_FILE_KEYS[split]}_' in name).")
    return files


def convert_split(files, out_dir, split, subset=None):
    counts = [count_records(f) for f in files]
    n = sum(counts) if subset is None else min(sum(counts), subset)
    x = np.lib.format.open_memmap(out_dir / f"{split}_x.npy", mode="w+", dtype=np.float32, shape=(n, N_CHANNELS, SIZE, SIZE))
    y = np.lib.format.open_memmap(out_dir / f"{split}_y.npy", mode="w+", dtype=np.int8, shape=(n, SIZE, SIZE))
    hashes, keys_seen, nan_counts = [], None, np.zeros(N_CHANNELS + 1, dtype=np.int64)
    i = 0
    for f in files:
        for ex in iter_examples(f):
            if i >= n:
                break
            if keys_seen is None:
                keys_seen = sorted(ex)
                missing = [k for k in INPUT_CHANNELS + [TARGET] if k not in ex]
                if missing:
                    raise KeyError(f"{f.name}: missing features {missing}; found {keys_seen}")
            arrs = []
            for k in INPUT_CHANNELS + [TARGET]:
                a = ex[k]
                if a.size != SIZE * SIZE:
                    raise ValueError(f"{f.name} record {i}: feature {k} has {a.size} values, expected {SIZE * SIZE}")
                arrs.append(a.reshape(SIZE, SIZE).astype(np.float32))
            stack = np.stack(arrs)
            nan_counts += np.isnan(stack).reshape(N_CHANNELS + 1, -1).sum(1)
            x[i] = stack[:N_CHANNELS]
            tgt = np.nan_to_num(stack[N_CHANNELS], nan=-1.0)
            yy = np.rint(tgt).astype(np.int8)
            if not np.isin(yy, (-1, 0, 1)).all():
                raise ValueError(f"{f.name} record {i}: target has values outside {{-1,0,1}}: {np.unique(yy)}")
            y[i] = yy
            hashes.append(hashlib.blake2b(stack.tobytes(), digest_size=16).hexdigest())
            i += 1
    x.flush(); y.flush()
    return {"n": n, "files": [f.name for f in files], "records_in_files": int(sum(counts)),
            "keys": keys_seen, "nan_counts": dict(zip(INPUT_CHANNELS + [TARGET], nan_counts.tolist()))}, hashes


def train_stats(out_dir, seed=0):
    """Clip range (0.1/99.9 percentile), then mean/std of clipped values. TRAIN ONLY."""
    x = np.load(out_dir / "train_x.npy", mmap_mode="r")
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(x), size=min(STATS_TILES, len(x)), replace=False))
    sample = np.asarray(x[idx])  # (k, C, H, W)
    sample_ok = sample[:, TMMX_IDX] >= MISSING_TEMP_K  # weather data present
    stats = {}
    for c, name in enumerate(INPUT_CHANNELS):
        if c == PREV_FIRE_IDX:
            stats[name] = {"lo": 0.0, "hi": 1.0, "mean": 0.0, "std": 1.0, "normalize": False}
            continue
        weather = c in WEATHER_IDX
        lo, hi = np.nanpercentile(sample[:, c][sample_ok] if weather else sample[:, c], CLIP_PCT)
        s, ss, cnt = 0.0, 0.0, 0
        for start in range(0, len(x), 1000):
            v = np.clip(np.asarray(x[start:start + 1000, c], dtype=np.float64), lo, hi)
            if weather:
                v = v[np.asarray(x[start:start + 1000, TMMX_IDX]) >= MISSING_TEMP_K]
            v = v[~np.isnan(v)]
            s += v.sum(); ss += (v * v).sum(); cnt += v.size
        mean = s / cnt
        std = float(np.sqrt(max(ss / cnt - mean * mean, 0.0))) or 1.0
        stats[name] = {"lo": float(lo), "hi": float(hi), "mean": float(mean), "std": std, "normalize": True}
    return stats


def label_summary(out_dir, split):
    y = np.load(out_dir / f"{split}_y.npy", mmap_mode="r")
    x = np.load(out_dir / f"{split}_x.npy", mmap_mode="r")
    tot = fire = unk = prev_unk = wmiss = 0
    for s in range(0, len(y), 1000):
        yy = np.asarray(y[s:s + 1000])
        tot += yy.size; fire += int((yy == 1).sum()); unk += int((yy == -1).sum())
        prev_unk += int((np.asarray(x[s:s + 1000, PREV_FIRE_IDX]) == -1).sum())
        wmiss += int((np.asarray(x[s:s + 1000, TMMX_IDX]) < MISSING_TEMP_K).sum())
    return {"pixels": tot, "fire_frac": fire / tot, "unknown_frac": unk / tot,
            "fire_frac_of_valid": fire / max(tot - unk, 1), "prev_unknown_frac": prev_unk / tot,
            "weather_missing_frac": wmiss / tot}


def write_notes(meta, stats, path):
    lines = [f"# Data notes (auto-generated by src/prepare_data.py on {date.today()})", "",
             "Confirmed from the raw files, not assumed.", "",
             "| Split | Samples | Files | Fire % (valid px) | Unknown (-1) % | PrevFireMask -1 % | Weather missing % |",
             "|---|---|---|---|---|---|---|"]
    for s in meta["splits"]:
        m, l = meta["splits"][s], meta["labels"][s]
        lines.append(f"| {s} | {m['n']} | {len(m['files'])} | {100 * l['fire_frac_of_valid']:.2f} | "
                     f"{100 * l['unknown_frac']:.2f} | {100 * l['prev_unknown_frac']:.2f} | "
                     f"{100 * l['weather_missing_frac']:.2f} |")
    lines += ["", f"Feature keys in the files: `{', '.join(meta['splits']['train']['keys'])}`", "",
              "Channel order used everywhere (x[:, c]):", ""]
    lines += [f"{c}. `{n}`" for c, n in enumerate(INPUT_CHANNELS)]
    lines += ["", f"Target: `{TARGET}` (1 fire, 0 no fire, -1 unknown -> excluded from loss and metrics via `valid`).", "",
              f"Overlap among processed splits (identical samples): {meta['overlap']}", "",
              f"NaN values in train: {meta['splits']['train']['nan_counts']}", "",
              "Normalization (train only): clip to [p0.1, p99.9], then (x - mean) / std. "
              "PrevFireMask is kept binary (-1 mapped to 0).", "",
              f"Missing weather: where tmmx < {MISSING_TEMP_K:.0f} K (stored as 0) all weather channels "
              "(th, vs, tmmn, tmmx, sph, erc) have no data. These pixels are excluded from the statistics "
              "and set to 0 (= train mean) after normalization.", "",
              "| Channel | clip lo | clip hi | mean | std |", "|---|---|---|---|---|"]
    lines += [f"| {n} | {v['lo']:.4g} | {v['hi']:.4g} | {v['mean']:.4g} | {v['std']:.4g} |" for n, v in stats.items()]
    if meta.get("subset"):
        lines += ["", f"**WARNING: subset mode ({meta['subset']} tiles per split). Not for final results.**"]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--out-dir", default="data/processed")
    p.add_argument("--notes", default="docs/data_notes.md")
    p.add_argument("--subset", type=int, default=None, help="max tiles per split (quick dev run)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train-val-only", action="store_true",
                   help="Prepare only train and validation TFRecords.")
    a = p.parse_args(argv)

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    splits = ("train", "val") if a.train_val_only else SPLITS
    files = find_files(a.raw_dir, splits)
    meta, all_hashes = {"splits": {}, "subset": a.subset}, {}
    for split in splits:
        print(f"[prepare] {split}: {len(files[split])} files ...", flush=True)
        meta["splits"][split], all_hashes[split] = convert_split(files[split], out, split, a.subset)
        print(f"[prepare] {split}: {meta['splits'][split]['n']} samples", flush=True)

    overlap = {}
    for i, s1 in enumerate(splits):
        for s2 in splits[i + 1:]:
            overlap[f"{s1}-{s2}"] = len(set(all_hashes[s1]) & set(all_hashes[s2]))
    meta["overlap"] = overlap
    if any(overlap.values()):
        print(f"[prepare] WARNING: identical samples across splits: {overlap}")

    stats = train_stats(out, a.seed)
    fingerprint = hashlib.sha256()
    for split in splits:
        fingerprint.update(split.encode())
        for record_hash in all_hashes[split]:
            fingerprint.update(bytes.fromhex(record_hash))
    fingerprint.update(json.dumps({"channels": INPUT_CHANNELS, "stats": stats},
                                  sort_keys=True).encode())
    meta["dataset_fingerprint_sha256"] = fingerprint.hexdigest()
    meta["labels"] = {s: label_summary(out, s) for s in splits}
    (out / "stats.json").write_text(json.dumps({"channels": INPUT_CHANNELS, "stats": stats}, indent=2))
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    write_notes(meta, stats, a.notes)
    print(f"[prepare] done -> {out}  (notes: {a.notes})")


if __name__ == "__main__":
    main()
