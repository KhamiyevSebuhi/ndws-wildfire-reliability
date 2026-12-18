"""Where do the two frozen ensembles miss new fire pixels on the official test?"""

import argparse
import json
from pathlib import Path

import numpy as np

from . import calibration_study as cs
from . import official_test as source
from .budget import budget_rows
from .inputs import digest
from .overlap import matched_counts, translated_pairs, windows_from_pairs
from .reproduce import BUNDLE, SHA256, check_record
from .strata import FEATURES, LEVELS, _medians, strata_from_medians

MODELS, DRAWS, SEED = cs.MODELS, cs.DRAWS, cs.SEED
ZONES = ("location/center", "location/outside")
BANDS = ("distance/adjacent", "distance/to_5px", "distance/over_5px", "distance/no_fire_tile")
JSON, PDF = (cs.OUT / f"spatial_study.{ext}" for ext in ("json", "pdf"))
require, equal = source.require, source.equal


def geometry(x):
    """Use the same input-only overlap graph as the calibration study."""
    indices = np.arange(len(x))
    edges = list(translated_pairs(x))
    ids, info = cs.connected(x, edges)
    pairs = windows_from_pairs(x.shape[-1], indices, ids, edges)
    return ids, (info, pairs, _medians(x, indices))


def training_reference():
    require(digest(BUNDLE) == SHA256, "Wrong training medians bundle")
    with np.load(BUNDLE, allow_pickle=False) as bundle:
        return {k: bundle[f"train_{k}"] for k in FEATURES}


def groups(masks, prev, y):
    """Every spatial and environmental slice uses the same new-fire definition."""
    new = (prev == 0) & (y != -1)
    yield "new_fire", new
    for key in (*ZONES, *BANDS):
        yield key, new & masks[key]
    for zone in ZONES:
        for band in BANDS:
            yield zone + "/" + band.split("/")[1], new & masks[zone] & masks[band]
    for name in FEATURES:
        for level in LEVELS:
            key = f"{name}/{level}"
            yield key, new & masks[key]


def resample(counts, draws=DRAWS, seed=SEED):
    """Sum all columns with the same resampled groups, in bounded batches."""
    n = len(counts)
    require(n >= 2 and draws > 0, "Insufficient resampling support")
    rng = np.random.default_rng(seed)
    for offset in range(0, draws, 128):
        size = min(128, draws-offset)
        pick = rng.integers(n, size=(size, n))
        freq = np.bincount((pick + np.arange(size)[:, None]*n).ravel(), minlength=size*n)
        yield freq.reshape(size, n).astype(float) @ counts


def interval(x):
    return np.quantile(x, [.025, .975]).tolist() if len(x) else None


def coverage(masks, prev, y, alerts, ids, draws=DRAWS):
    """Pooled ratios and joint uncertainty using connected components as units."""
    tables, result = [], {}
    hit = [alerts[k] & (y == 1) for k in MODELS]
    false = [alerts[k] & (y == 0) for k in MODELS]
    conditions = [y == 1, hit[0], false[0], hit[1], false[1]]
    for key, mask in groups(masks, prev, y):
        counts = np.column_stack([
            np.bincount(ids, weights=(mask & cond).sum((1, 2))) for cond in conditions
        ])
        tables.append(counts)
        n = int(mask.sum())
        pos, *values = map(int, counts.sum(axis=0))
        row = dict(pixels=n, positives=pos, tiles=int(mask.any((1, 2)).sum()),
                   positive_components=int((counts[:, 0] > 0).sum()), models={})
        for i, name in enumerate(MODELS):
            tp, fp = values[i*2:i*2+2]
            row["models"][name] = dict(tp=tp, fp=fp)
        result[key] = row
    samples = np.vstack(list(resample(np.column_stack(tables), draws)))
    for row, table in zip(result.values(), np.hsplit(samples, len(tables))):
        ok = table[:, 0] > 0
        pos, ta, fa, tb, fb = table[ok].T
        row["valid_draws"] = len(pos)
        row["recall_gap_ci"] = interval((tb-ta)/pos)
        for name, tp, fp in zip(MODELS, (ta, tb), (fa, fb)):
            row["models"][name].update(recall_ci=interval(tp/pos), f1_ci=interval(2*tp/(pos+tp+fp)))
    return result


def rates(row, name):
    """Zero support is undefined. No alerts also means undefined precision."""
    m = row["models"][name]
    tp, fp, n = m["tp"], m["fp"], row["positives"]
    return dict(recall=tp/n if n else None, precision=tp/(tp+fp) if tp+fp else None,
                f1=2*tp/(n+tp+fp) if n else None, fn=n-tp, tn=row["pixels"]-n-fp)


def positions(y, prev, alerts):
    """Pool counts first. Never give a sparse block the weight of a dense block."""
    n = y.shape[-1]
    require(n % 8 == 0 and y.shape[1:] == (n, n), "Need square tiles divisible by eight")
    r, c = np.indices((n, n))
    depth = np.minimum.reduce([r, c, n-1-r, n-1-c]) // 2
    fire = (prev == 0) & (y == 1)
    grid, rings = {}, {}
    for key, mask in [("positives", fire), *((k, fire & alerts[k]) for k in MODELS)]:
        cells = mask.sum(axis=0)
        grid[key] = cells.reshape(8, n//8, 8, n//8).sum((1, 3)).tolist()
        rings[key] = np.bincount(depth.ravel(), weights=cells.ravel()).astype(int).tolist()
    return dict(grid=grid, rings=rings)


def paired_views(pairs, previous, target, alerts, draws=DRAWS):
    """Compare both views of identical locations. Keep each selected pair intact."""
    tables, models = [], {}
    for name in MODELS:
        alert = alerts[name]
        rows = matched_counts(pairs, previous, target, alert, .5)
        require(len(rows) >= 2 and rows[:, 1].sum() > 0, "No supported paired views")
        if tables:
            require(np.array_equal(rows[:, :2], tables[0][:, :2]), "Different matched pixels")
        both = 0
        for left, right, changed, _ in pairs:
            require(np.array_equal(previous[left], previous[right]), "Previous views differ")
            positive = changed & (previous[left] == 0) & (target[left] == 1)
            both += int(np.count_nonzero(positive & alert[left] & alert[right]))
        n, pos, a, b, fa, fb = map(int, rows.sum(axis=0))
        models[name] = dict(both=both, center_only=a-both, outer_only=b-both,
                            neither=pos-a-b+both, center_fp=fa, outer_fp=fb)
        tables.append(rows)
    columns = np.column_stack([rows[:, 1], *(m[:, 2]-m[:, 3] for m in tables)])
    sample = np.vstack(list(resample(columns, draws)))
    valid = sample[sample[:, 0] > 0]
    gaps = valid[:, 1:] / valid[:, :1]
    for key, values in zip(MODELS, gaps.T):
        models[key]["gap_ci"] = interval(values)
    return dict(pairs=len(rows), positive_pairs=int((rows[:, 1] > 0).sum()), eligible=n,
                positives=pos, valid_draws=len(valid), models=models,
                gap_difference_ci=interval(gaps[:, 1]-gaps[:, 0]))


def budgets(p, y, prev, masks):
    """Keep the original fractional alert mass for both spatial policy comparisons."""
    rows = []
    for rate in (.01, .02):
        for share in (0., .10):
            table = budget_rows(p, y, prev, masks, rate, reserve=share)
            for row in table:
                if row["group"] in ("overall", "new_fire", "location/outside/over_5px"):
                    # Fractional tie weights can produce NumPy scalars under the reserve.
                    values = {k: v.item() if isinstance(v, np.generic) else v for k, v in row.items()}
                    rows.append(dict(reserve=share, **values))
    return rows


def build(root=source.HANDOFF):
    snapshot = source.load()
    maps, y, prev, ids, (info, pairs, sample) = cs.inputs(root, snapshot, geometry)
    masks, cuts = strata_from_medians(training_reference(), sample, prev, y)
    thresholds = {k: snapshot["models"][k]["fit"]["threshold"] for k in MODELS}
    alerts = {k: maps[k].astype(float) >= thresholds[k] for k in MODELS}
    return dict(snapshot=source.SNAPSHOT, split="NDWS official test", fit_tiles=789,
                draws=DRAWS, seed=SEED, overlap=info, thresholds=thresholds, terciles=cuts,
                coverage=coverage(masks, prev, y, alerts, ids),
                positions=positions(y, prev, alerts),
                matched=paired_views(pairs, prev, y, alerts),
                budgets={k: budgets(maps[k], y, prev, masks) for k in MODELS})


def verify_counts(rows):
    """Reconcile each partition, two-way table, alerts and recorded support."""
    def values(key):
        r = rows[key]
        return np.array([r["pixels"], r["positives"],
                         *(r["models"][k][f] for k in MODELS for f in ("tp", "fp"))])

    def split(parent, children):
        require(np.array_equal(values(parent), sum(values(k) for k in children)),
                f"Partition mismatch at {parent}")

    split("new_fire", ZONES)
    split("new_fire", BANDS)
    for feature in FEATURES:
        split("new_fire", [f"{feature}/{level}" for level in LEVELS])
    for zone in ZONES:
        split(zone, [zone + "/" + b.split("/")[1] for b in BANDS])
    for b in BANDS:
        split(b, [zone + "/" + b.split("/")[1] for zone in ZONES])
    for key, row in rows.items():
        n, pos, *rest = values(key)
        require(0 <= pos <= n and min(rest) >= 0, "Invalid counts")
        require(0 <= row["positive_components"] <= row["tiles"] <= 1689, "Tile count")
        require(row["valid_draws"] == (DRAWS if pos else 0), "Invalid resample count")
        for name in MODELS:
            m = row["models"][name]
            require(m["tp"] <= pos and m["fp"] <= n-pos, f"Invalid alerts at {key}")
            for f in ("recall_ci", "f1_ci"):
                ci = m[f]
                require((ci is None) if not pos else 0 <= ci[0] <= ci[1] <= 1, f"Bad {f}")
        ci = row["recall_gap_ci"]
        require((ci is None) if not pos else -1 <= ci[0] <= ci[1] <= 1, "Bad difference")


def verify_positions(record):
    rows = record["coverage"]
    for field, shape in (("grid", (8, 8)), ("rings", (16,))):
        table = record["positions"][field]
        for k in ("positives", *MODELS):
            a = np.array(table[k])
            require(a.shape == shape and a.dtype.kind in "iu" and a.min() >= 0
                    and np.all(a <= np.asarray(table["positives"])), "Invalid map counts")
            mid = a[2:6, 2:6].sum() if field == "grid" else a[8:].sum()
            for key, count in zip(ZONES, (mid, a.sum()-mid)):
                row = rows[key]
                reference = row[k] if k == "positives" else row["models"][k]["tp"]
                require(count == reference, "Map does not match zone")


def verify_budgets(table):
    lookup = {(r["budget"], r["reserve"], r["group"]): r for r in table}
    require(len(lookup) == len(table) == 12, "Incomplete budget table")
    far = "location/outside/over_5px"
    for b in (.01, .02):
        mass = b * source.SUPPORT["overall"][0]
        for reserve in (0., .1):
            group = [lookup[b, reserve, key] for key in ("overall", "new_fire", far)]
            require(abs(group[0]["alerts"]-mass) < 1e-6, "Changed alert mass")
            require(group[2]["alerts"] >= mass*reserve-1e-6, "Reserve violated")
            for r, ref in zip(group, ("overall", "new_fire", "outer_distant_new")):
                require((r["pixels"], r["fires"]) == source.SUPPORT[ref], "Budget support")
                require(0 <= r["tp"] <= r["fires"] and 0 <= r["fp"] <= r["pixels"]-r["fires"],
                        "Impossible expected counts")
                equal(r["tp"]+r["fp"], r["alerts"], "Expected alert count")
                equal(r["fires"]-r["tp"], r["fn"], "Expected misses")
                for k, v in source.scores_from_counts(r["tp"], r["fp"], r["fn"]).items():
                    equal(r[k], v, k)
            for field in ("tp", "fp"):
                require(group[0][field] >= group[1][field] >= group[2][field], "Nested groups")


SNAPSHOT = "cc2585a8a8c42d1c4395b5ed75bef315428b59a38c6622af4aa96b4eae4d1e87"


def audit(data):
    ref = source.load()
    require(data["snapshot"] == source.SNAPSHOT and data["split"] == "NDWS official test"
            and data["fit_tiles"] == 789 and data["draws"] == DRAWS and data["seed"] == SEED,
            "Unexpected evaluation protocol")
    require(data["overlap"] == cs.load()["overlap"], "Different overlap graph")
    rows = data["coverage"]
    verify_counts(rows)
    verify_positions(data)
    prior = json.loads((cs.OUT / "study/protocol.json").read_bytes())["terciles"]
    for name in FEATURES:
        t = data["terciles"][name]
        for field in ("lower", "upper", "train_counts", "channel", "unit"):
            require(t[field] == prior[name][field], "Training cut mismatch")
        require(sum(t["assessment_counts"].values()) == 1689, "Incomplete test tile partition")
    pair = data["matched"]
    require(0 < pair["positive_pairs"] <= pair["pairs"] <= data["overlap"]["components"]
            and 0 < pair["positives"] <= pair["eligible"] and pair["valid_draws"] == DRAWS,
            "Invalid pair sample")
    for k in MODELS:
        m = ref["models"][k]
        equal(data["thresholds"][k], m["fit"]["threshold"], "Threshold drift")
        for key, group in (("new_fire", "new_fire"), (BANDS[2], "distant_new"),
                           ("location/outside/over_5px", "outer_distant_new")):
            row = rows[key]
            require((row["pixels"], row["positives"]) == source.SUPPORT[group], "Test support")
            for field in ("tp", "fp"):
                equal(row["models"][k][field], m["groups"][group]["screened_"+field], "Test counts")
        table = pair["models"][k]
        cells = [table[f] for f in ("both", "center_only", "outer_only", "neither")]
        require(min(cells) >= 0 and sum(cells) == pair["positives"], "Mismatched paired counts")
        for f in ("center_fp", "outer_fp"):
            require(0 <= table[f] <= pair["eligible"]-pair["positives"], "Paired false alerts")
        require(-1 <= table["gap_ci"][0] <= table["gap_ci"][1] <= 1, "Invalid paired interval")
        verify_budgets(data["budgets"][k])


def load(path=JSON):
    data = json.loads(path.read_bytes())
    audit(data)
    require(source.fingerprint(data) == SNAPSHOT, "Spatial study fingerprint mismatch")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Recompute from the saved FP32 maps")
    parser.add_argument("--handoff", type=Path, default=source.HANDOFF)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--write", type=Path, metavar="DIR", help="Write aggregates and vector figures")
    target.add_argument("--check-pdf", action="store_true", help="Check the archived vector figures")
    args = parser.parse_args()
    if args.replay:
        fresh = build(args.handoff)
        audit(fresh)
        if JSON.exists():
            data = load()
            count = check_record(fresh, data, "spatial study")
            print(f"Verified {count:,} numeric fields against the two saved FP32 maps.")
        else:
            require(source.fingerprint(fresh) == SNAPSHOT, "Rebuild differs from reference")
            data = fresh
    else:
        data = load()
    if args.write or args.check_pdf:
        from .spatial_figures import render
        pdf = render(data)
        if args.write:
            args.write.mkdir(parents=True, exist_ok=True)
            (args.write / JSON.name).write_text(cs.output_text(data), encoding="utf-8", newline="\n")
            (args.write / PDF.name).write_bytes(pdf)
        else:
            require(PDF.read_bytes() == pdf, "Different rendering. Check plotting dependencies.")
    pair = data["matched"]
    print(f"{pair['pairs']} matched test pairs | {pair['positives']:,} paired new positives")
    for k in MODELS:
        m = pair["models"][k]
        gap = (m["center_only"]-m["outer_only"]) / pair["positives"]
        print(f"{k} | matched center minus outer recall {100*gap:.2f} pp")


if __name__ == "__main__":
    main()
