"""Does the matched-view gap come from tile position or from the visible context?

Both views of each matched pair are scored by the frozen proximity ensemble, first
as released and then after everything outside their shared area is replaced by the
same neutral input. In the second case the two inputs hold identical information
at different positions, so any remaining gap is due to position in the frame,
through the border or the alignment with the pooling grid.
A third and a fourth condition embed the same two inputs in a wider neutral canvas,
which moves the frame border 64 cells away without moving the pooling grid.
A placement test pastes one central 32x32 crop at nine offsets that are multiples
of 16, so that content and pooling alignment stay fixed and only the border moves.
Nothing is fitted. The pairs, eligible pixels and cutoff are those of spatial_study.
The same protocol on all validation tiles serves as a replication, and the four-model
ensemble repeats everything with its own frozen weights and cutoff.
"""

import argparse
import json
import os
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import official_test as source
from . import spatial_study as spatial
from .overlap import matched_counts
from .inputs import ROOT, digest

JSON = {source.UNET: spatial.cs.OUT / "context_control.json",
        source.TRIO: spatial.cs.OUT / "context_control_ensemble.json"}
PACKAGE = ROOT.parent / "ndws-wildfire-reliability/models/NDWS_Sanan_v1"
# Release trio-a1-weights, unpacked. Checkpoint identity is checked against the test record.
ENSEMBLE = ROOT / "handoff/trio_A1_weights"
DATA = ROOT.parent / "ndws-wildfire-reliability/data/processed"
FIRE = 11
CONDITIONS = ("released", "shared_only", "released_canvas", "shared_canvas")
MARGIN = 64


def network(package, device):
    """Load the released weights with the package's own code, after a checksum test."""
    import torch
    for line in (package / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ", 1)
        source.require(digest(package / name) == sha, f"Changed release file {name}")
    # The release and this repository both name their package "src".
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "src" or k.startswith("src.")}
    sys.path.insert(0, str(package))
    try:
        from src import data as release
        from src.models.unet import UNET
    finally:
        sys.path.remove(str(package))
        for k in [k for k in sys.modules if k == "src" or k.startswith("src.")]:
            del sys.modules[k]
        sys.modules.update(saved)
    manifest = json.loads((package / "manifest.json").read_text())
    nets = []
    for m in manifest["members"]:
        net = UNET(in_channels=13, features=manifest["features"], auxiliary_count=True)
        net.load_state_dict(torch.load(package / m["weights"], map_location="cpu", weights_only=True))
        nets.append(net.to(device).eval())
    return release, nets


def ensemble(root, device):
    """Load the four published members. They read the 12 normalized channels only."""
    import torch
    os.environ.setdefault("ASTRA_SOURCE", str(ROOT))
    from src import data
    from src.models.segformer import SegFormerB0
    from src.models.unet import UNET
    from tools.phase7_feature_ablation.direct import Direct
    from tools.phase7_feature_ablation.models import build as variant
    record, files = source.load(), json.loads((root / "endpoints.json").read_text())
    classes = dict(hist42=UNET, density=partial(variant, "density"), direct=Direct,
                   expanded_best=SegFormerB0)
    nets = []
    for name in record["members"]:
        member = record["checkpoints"][name]
        path = root / files[member["run_id"]]
        source.require(digest(path) == member["checkpoint_sha256"], f"Changed checkpoint {name}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        net = classes[name]()
        net.load_state_dict(state.get("model", state))
        nets.append(net.to(device).eval())
    # No proximity layer, so prepare() appends an empty block.
    release = SimpleNamespace(load_stats=data.load_stats, normalize=data.normalize,
                              fire_features=lambda raw, mode: np.empty((0, *raw.shape[1:]), np.float32))
    return release, nets


def prepare(release, stats, raw, keep=None):
    """Released preprocessing. Outside `keep`: training means, no visible fire."""
    raw = np.array(raw)
    if keep is not None:
        raw[FIRE, ~keep] = -1
    features = release.fire_features(raw, "distance")
    x = release.normalize(raw, stats)
    if keep is not None:
        x[:, ~keep] = 0
    return np.concatenate((x, features)).astype(np.float32)


def score(nets, x, device, batch=16, margin=0, mixed=True):
    """Optionally surround each input with zeros, the training mean, and crop the output."""
    import torch
    import torch.nn.functional as F
    amp = mixed and device == "cuda" and torch.cuda.is_bf16_supported()
    out = []
    with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
        for i in range(0, len(x), batch):
            b = F.pad(torch.from_numpy(x[i:i+batch]).to(device), (margin,)*4)
            s = slice(margin, margin + x.shape[-1])
            out.append(np.mean([n(b).float().sigmoid()[:, 0, s, s].cpu().numpy() for n in nets], axis=0))
    return np.concatenate(out)


def placements(release, run, stats, x, y, prev, cut):
    """New-fire recall for the central crop of every tile at nine places in a blank tile."""
    rows, box = [], slice(16, 48)
    keep = np.zeros((64, 64), bool)
    keep[box, box] = True
    fire = (prev[:, box, box] == 0) & (y[:, box, box] == 1)
    used = np.flatnonzero(fire.any((1, 2)))
    crops = np.stack([prepare(release, stats, x[i], keep)[:, box, box] for i in used])
    for r in (0, 16, 32):
        for c in (0, 16, 32):
            tile = np.zeros((len(crops), crops.shape[1], 64, 64), np.float32)
            tile[:, :, r:r+32, c:c+32] = crops
            alert = run(tile)[:, r:r+32, c:c+32].astype(float) >= cut
            rows.append(dict(row=r, column=c, tp=int((alert & fire[used]).sum())))
    return dict(tiles=len(used), positives=int(fire.sum()), offsets=rows)


def build(split, model=source.UNET, package=PACKAGE, members=ENSEMBLE, data=DATA):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    record = source.load()
    x = np.load(data / f"{split}_x.npy", mmap_mode="r")
    y = np.load(data / f"{split}_y.npy")
    prev = np.array(x[:, FIRE])
    ids, (_, pairs, _) = spatial.geometry(x)
    # The proximity release ran in bfloat16, the ensemble in FP32 with batches of 32.
    if model == source.UNET:
        release, nets = network(package, device)
        run = partial(score, nets, device=device)
    else:
        release, nets = ensemble(members, device)
        run = partial(score, nets, device=device, batch=32, mixed=False)
    stats = release.load_stats(data)
    # Score the unchanged tiles first. On test this must reproduce the published map.
    tiles = np.stack([prepare(release, stats, t) for t in x])
    p = run(tiles)
    m = y != -1
    ap = source.ap(p[m], y[m] == 1)
    cut = record["models"][model]["fit"]["threshold"]

    # One private copy of each view, because the shared area differs by pair.
    cases, inputs, before = [], [], []
    for k, (left, right, changed, center) in enumerate(pairs):
        for side, (tile, rows, cols) in enumerate((left, right)):
            keep = np.zeros((64, 64), bool)
            keep[rows, cols] = True
            inputs.append(prepare(release, stats, x[tile], keep))
            before.append(tile)
        cases.append(((2*k, *left[1:]), (2*k+1, *right[1:]), changed, center))
    inputs = np.stack(inputs)
    wide = run(tiles, margin=MARGIN)
    views = {"released": p[before], "shared_only": run(inputs),
             "released_canvas": wide[before],
             "shared_canvas": run(inputs, margin=MARGIN)}
    # Sanity check: the masked inputs really are translates of one another.
    for left, right, *_ in cases:
        a, b = inputs[left[0]][:, left[1], left[2]], inputs[right[0]][:, right[1], right[2]]
        source.require(np.array_equal(a, b), "Masked views carry different information")

    prev2, y2 = prev[before], y[before]
    tables, result = [], {}
    for name in CONDITIONS:
        rows = matched_counts(cases, prev2, y2, views[name], cut)
        n, pos, a, b, fa, fb = map(int, rows.sum(0))
        result[name] = dict(center_tp=a, outer_tp=b, center_fp=fa, outer_fp=fb)
        tables.append(rows)
    columns = np.column_stack([tables[0][:, 1], *(t[:, c] for t in tables for c in (2, 3))])
    draws = np.vstack(list(spatial.resample(columns)))
    draws = draws[draws[:, 0] > 0]
    gaps = {}
    for i, name in enumerate(CONDITIONS):
        gaps[name] = (draws[:, 1+2*i] - draws[:, 2+2*i]) / draws[:, 0]
        result[name]["gap_ci"] = spatial.interval(gaps[name])
        result[name]["change_from_released_ci"] = spatial.interval(gaps[name]-gaps["released"])
    # The canvas lowers all scores. Rule out a floor effect with a second cutoff that
    # gives the canvas maps as many new-fire alerts as the original maps. No labels are used.
    new = m & (prev == 0)
    core = np.zeros((64, 64), bool)
    core[24:40, 24:40] = True
    blocks = np.zeros((2, 3), int)  # middle 16x16 and the rest of the square, by (n, center, outer)
    for (i, yr, xr), (j, ys, xs), changed, center in pairs:
        fire = changed & (prev[i][yr, xr] == 0) & (y[i][yr, xr] == 1)
        a, b = p[i][yr, xr] >= cut, p[j][ys, xs] >= cut
        middle = np.where(center, core[yr, xr], core[ys, xs])
        for k, zone in enumerate((middle, ~middle)):
            f = fire & zone
            blocks[k] += [f.sum(), (f & np.where(center, a, b)).sum(), (f & np.where(center, b, a)).sum()]
    top = np.sort(tables[0][:, 1])[::-1]
    alerts = int((p[new].astype(float) >= cut).sum())
    equal = float(np.partition(wide[new], -alerts)[-alerts])
    matched = dict(cutoff=equal, alerts=alerts)
    for name in ("released_canvas", "shared_canvas"):
        rows = matched_counts(cases, prev2, y2, views[name], equal)
        d = np.vstack(list(spatial.resample(rows[:, 1:4])))
        d = d[d[:, 0] > 0]
        matched[name] = dict(center_tp=int(rows[:, 2].sum()), outer_tp=int(rows[:, 3].sum()),
                             gap_ci=spatial.interval((d[:, 1]-d[:, 2])/d[:, 0]))
    result_all = dict(canvas_ap=source.ap(wide[m], y[m] == 1), new_ap=source.ap(p[new], y[new] == 1),
                      canvas_new_ap=source.ap(wide[new], y[new] == 1),
                      canvas_alerts=int((wide[new].astype(float) >= cut).sum()))
    return dict(equal_alerts=matched, **result_all, top10_pair_positives=int(top[:10].sum()),
                blocks={k: dict(zip(("positives", "center_tp", "outer_tp"), map(int, v)))
                        for k, v in zip(("middle_16", "rest_of_square"), blocks)},
                placement=placements(release, run, stats, x, y, prev, cut), model=model, split=split, tiles=len(y), device=device, threshold=cut,
                draws=spatial.DRAWS, seed=spatial.SEED, margin=MARGIN, ap=ap,
                pairs=len(pairs), positive_pairs=int((tables[0][:, 1] > 0).sum()),
                eligible=n, positives=pos, conditions=result)


def audit(data, model=source.UNET):
    d, ref = data["test"], spatial.load()["matched"]
    published = source.load()["models"][model]["groups"]["overall"]["ap"]
    source.require((d["pairs"], d["eligible"], d["positives"])
                   == (ref["pairs"], ref["eligible"], ref["positives"]), "Different matched pixels")
    # GPU kernels differ between machines, so single pixels may cross the cutoff.
    source.require(abs(d["ap"]-published) < 1e-4, "Test map not reproduced")
    m, r = ref["models"][model], d["conditions"]["released"]
    for got, want in ((r["center_tp"], m["both"]+m["center_only"]),
                      (r["outer_tp"], m["both"]+m["outer_only"])):
        source.require(abs(got-want) <= 3, "Released view differs from the saved study")
    for d in data.values():
        source.require(d["model"] == model, "Record of another model")
        source.require(set(d["conditions"]) == set(CONDITIONS), "Missing condition")
        source.require(0 < d["canvas_ap"] < 1 and d["canvas_alerts"] <= d["equal_alerts"]["alerts"]
                       and len(d["placement"]["offsets"]) == 9
                       and sum(b["positives"] for b in d["blocks"].values()) == d["positives"],
                       "Invalid control record")
        for r in d["conditions"].values():
            source.require(0 <= r["outer_tp"] <= d["positives"] and 0 <= r["center_tp"] <= d["positives"]
                           and r["gap_ci"][0] <= r["gap_ci"][1], "Invalid counts")


def load(model=source.UNET):
    data = json.loads(JSON[model].read_bytes())
    audit(data, model)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Score the views again from the weights")
    parser.add_argument("--model", choices=JSON, default=source.UNET)
    parser.add_argument("--members", type=Path, default=ENSEMBLE, help="Unpacked four-model weights")
    parser.add_argument("--package", type=Path, default=PACKAGE)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    if args.run:
        data = {s: build(s, args.model, args.package, args.members, args.data) for s in ("test", "val")}
        audit(data, args.model)
        JSON[args.model].write_text(json.dumps(data, indent=2) + "\n", encoding="utf8", newline="\n")
    for split, d in load(args.model).items():
        print(f"{split} | {d['pairs']} pairs, {d['positive_pairs']} with fire | "
              f"{d['positives']:,} positives | AP {d['ap']:.5f}, canvas {d['canvas_ap']:.5f}")
        for name in ("released_canvas", "shared_canvas"):
            r = d["equal_alerts"][name]
            print(f"  {name} at equal alerts: center {r['center_tp']/d['positives']:.2%} | "
                  f"outer {r['outer_tp']/d['positives']:.2%} | gap CI {r['gap_ci']}")
        t = d["placement"]
        print("  placement recall:", [round(100*q["tp"]/t["positives"], 1) for q in t["offsets"]],
              t["tiles"], t["positives"], "| blocks", d["blocks"], "| top 10 pairs", d["top10_pair_positives"])
        for name, r in d["conditions"].items():
            c, o = r["center_tp"]/d["positives"], r["outer_tp"]/d["positives"]
            (lo, hi), (dl, dh) = r["gap_ci"], r["change_from_released_ci"]
            print(f"  {name}: center {c:.2%} | outer {o:.2%} | gap {100*(c-o):.2f} [{100*lo:.2f}, {100*hi:.2f}]"
                  f" | change [{100*dl:.2f}, {100*dh:.2f}] | false alerts {r['center_fp']}, {r['outer_fp']}")


if __name__ == "__main__":
    main()
