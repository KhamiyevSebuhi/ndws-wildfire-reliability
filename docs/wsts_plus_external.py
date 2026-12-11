"""Sample a new WSTS+ year and evaluate the frozen distance blend."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from .wsts_archive import RangeReader, interval_for, selected_rasters


URL = "https://zenodo.org/records/17584629/files/WSTSPlus.zip?download=1"
ARCHIVE_SIZE = 19_920_684_684
YEAR = 2022
SAMPLE_SIZE = 24
DATA = Path(f"data/raw/wsts_plus_{YEAR}")
OUT = Path(f"runs/wsts_plus_{YEAR}")


def session():
    client = requests.Session()
    client.mount("https://", HTTPAdapter(max_retries=Retry(total=4, backoff_factor=2,
                                                        status_forcelist=(429, 500, 502, 503, 504))))
    return client


def fetch_group(group, *, year, data_dir, read_extra=None):
    with session() as client:
        reader = RangeReader(client, url=URL, size=ARCHIVE_SIZE)
        with zipfile.ZipFile(reader) as archive:
            for name, entries in group:
                target = data_dir / f"{year}_{name}.npz"
                if target.is_file():
                    continue
                grids = {}
                extra_grids = {}
                for item, raster in selected_rasters(reader, archive, entries):
                    if raster.count != 23:
                        raise ValueError(f"Unexpected band count in {item.filename}.")
                    values = raster.read(23)
                    grids[item.filename] = np.isfinite(values) & (values > 0)
                    if read_extra is not None:
                        for key, array in read_extra(raster).items():
                            extra_grids.setdefault(key, {})[item.filename] = array
                fire = np.stack([grids[item.filename] for item in entries])
                extra = {key: np.stack([rasters[item.filename] for item in entries])
                         for key, rasters in extra_grids.items()}
                with target.with_suffix(".tmp").open("wb") as temporary:
                    np.savez_compressed(temporary, fire=fire, dates=[Path(item.filename).stem for item in entries], **extra)
                target.with_suffix(".tmp").replace(target)
                print(f"{name}: {fire.shape[1:]} grid, {int(fire.sum())} detections", flush=True)


def fetch(*, year=YEAR, data_dir=DATA, read_extra=None, excluded=(), sample_size=SAMPLE_SIZE):
    data_dir.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    with session() as client:
        with zipfile.ZipFile(RangeReader(client, url=URL, size=ARCHIVE_SIZE)) as archive:
            for item in archive.infolist():
                match = re.fullmatch(rf"WSTSPlus/{year}/(fire_[A-Za-z0-9_]+)/\d{{4}}-\d{{2}}-\d{{2}}\.tif",
                                     item.filename)
                if match:
                    groups[match[1]].append(item)
    eligible = [(name, interval_for(sorted(items, key=lambda item: item.filename)))
                for name, items in sorted(groups.items())]
    eligible = [pair for pair in eligible if pair[1] and pair[0] not in excluded]
    count = len(eligible) if sample_size is None else sample_size
    if not 0 < count <= len(eligible):
        raise ValueError(f"Only {len(eligible)} events have 14 consecutive dates.")
    selected = [eligible[i] for i in np.random.default_rng(2026).permutation(len(eligible))[:count]]
    manifest = {"year": year, "sampling_seed": 2026, "eligible": len(eligible),
                "sample": [name for name, _ in selected]}
    if excluded:
        manifest["excluded"] = sorted(excluded)
    print(f"Fetching {count} of {len(eligible)} eligible {year} events.", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        worker = partial(fetch_group, year=year, data_dir=data_dir, read_extra=read_extra)
        list(pool.map(worker, (selected[i::4] for i in range(4))))
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def evaluate():
    import torch
    from torch.utils.data import DataLoader

    from .wsts_distance_blend import OUT as BLEND_OUT, FAR_DISTANCE, evaluate as evaluate_models
    from .wsts_event_diversity import SEEDS
    from .wsts_seed_ensemble import CONTROL, far_event_breakdown
    from .wsts_temporal_pilot import build_model, describe, load_windows, predict, tensors

    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    paths = {path.stem for path in DATA.glob(f"{YEAR}_fire_*.npz")}
    if paths != {f"{YEAR}_{event}" for event in manifest["sample"]}:
        raise ValueError("Local 2022 events do not match the saved sample.")
    data = load_windows((YEAR,), expected_events=SAMPLE_SIZE, data_dir=DATA)
    blend_config = json.loads((BLEND_OUT / "summary.json").read_text(encoding="utf-8"))
    weight = blend_config["selected_weight"]
    reference_seed = blend_config["reference_seed"]
    if blend_config["far_distance_px"] != FAR_DISTANCE:
        raise ValueError("The current distance cutoff differs from the frozen cutoff.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    loader = DataLoader(tensors(data[0], data[1], 5), batch_size=8)
    scores = {}
    for seed in SEEDS:
        model = build_model(False).to(device)
        model.load_state_dict(torch.load(CONTROL / f"seed_{seed}" / "5_day.pt", map_location="cpu", weights_only=True))
        scores[seed] = predict(model, loader, device, amp)
    ensemble = sum(scores.values()) / len(scores)
    models, blend = evaluate_models(data, scores[reference_seed], ensemble, weight)
    by_event = far_event_breakdown(data, scores[reference_seed], blend)
    report = {"manifest": manifest, "test": describe(data), "reference_seed": reference_seed,
              "far_distance_px": FAR_DISTANCE, "far_ensemble_weight": weight, "models": models,
              "far_top_1pct_by_event": by_event}
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "blend_scores.npy", blend)
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"data": report["test"], "models": models}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fetch", "evaluate"))
    if parser.parse_args().mode == "fetch":
        fetch()
    else:
        evaluate()
