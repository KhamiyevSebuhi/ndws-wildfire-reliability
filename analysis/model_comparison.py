"""Rebuild the NDWS model and transfer comparison from frozen aggregates only."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median, stdev

from . import official_test as source
from .refresh import OUT, SEEDS
from .reproduce import check_record

UNET, TRIO = source.UNET, source.TRIO
PREDICTORS = (UNET, TRIO, *source.INDIVIDUAL)
MEASURES = ("ap", "new_ap", "recall_1pct")
REGIONS = ("overall", "new_fire", "distant_new")
JSON = OUT / "model_comparison.json"
PDF = OUT / "model_comparison.pdf"
# Normalize CRLF before hashing to allow Windows and Linux checkouts.
VALIDATION = {
    "comparison.json": "5df9060ee51e1df0994752f3afd82326b32eb7d1fa8d6b8fc9135d6f72f4c5d2",
    "phase10.json": "075bcccb70affd79f696dc075074acf81226f67fa06a82b774919da91f4faa2b",
    "fp32.csv": "f27d72e9adf9b057cb42267e82741465997b600df400d8587461f8269da295ee",
}


def archived(name):
    data = (OUT / name).read_text(encoding="utf-8").encode()
    source.require(hashlib.sha256(data).hexdigest() == VALIDATION[name], f"Changed input: {name}")
    return data


def full(row, prefix=""):
    return {k: float(row[prefix + col]) for k, col in zip(MEASURES, ("ap", "new_ap", "recall_0.01"))}


def paired(values, metric):
    """Pair runs by seed before differencing. Never pool seeds as independent pixels."""
    a, b = ([values[f"{arm}_seed{s}"][metric] for s in SEEDS] for arm in source.ARMS)
    source.require(all(type(x) is float and 0 <= x <= 1 for x in a + b), f"Invalid {metric}")
    diff = [y - x for x, y in zip(a, b)]
    omitted = [fmean(diff[:i] + diff[i+1:]) for i in range(len(diff))]
    return {
        "t0_mean": fmean(a), "t2_mean": fmean(b), "t0_sd": stdev(a), "t2_sd": stdev(b),
        "delta": diff, "mean": fmean(diff), "median": median(diff), "sd": stdev(diff),
        "wins": sum(d > 0 for d in diff), "losses": sum(d < 0 for d in diff),
        "leave_one_out": omitted,
    }


def verify_pairs(pairs, vref, test_summary):
    """Cross-check every pair and the three summaries against both original studies."""
    test_pairs, stats = source.paired_tables(test_summary)
    for metric in MEASURES:
        val, test = (pairs[s][metric] for s in ("validation", "test"))
        old = vref["transfer"]["recall_0.01" if metric == "recall_1pct" else metric]
        source.equal(val["mean"], old["T2_minus_T0"], metric)
        source.equal(val["wins"], old["improved"], metric)
        for key, col in (("mean", "paired_delta"), ("sd", "delta_sd"), ("wins", "positive_deltas")):
            source.equal(test[key], stats[metric][col], metric)
        for i, seed in enumerate(SEEDS):
            source.equal(val["delta"][i], old["paired_deltas"][i], f"validation/{metric}/{seed}")
            source.equal(test["delta"][i], test_pairs[metric, str(seed)]["T2_minus_T0"],
                         f"test/{metric}/{seed}")


def build():
    official = source.load()
    study = json.loads(archived("comparison.json"))
    vref = json.loads(archived("phase10.json"))["full_validation"]
    source.require(vref["paired_seeds"] == list(SEEDS) and vref["steps"] == 6552
                   and vref["tiles"] == 1877 and study["assessment"] == 625, "Unexpected design")
    fp32 = source.index_csv(archived("fp32.csv"), ("model",))
    validation = {name: full(fp32[name], "full_") for name in PREDICTORS if name != UNET}
    for key, value in full(study["models"][TRIO]["full"]).items():
        source.equal(validation[TRIO][key], value, key)
    validation[UNET] = full(study["models"][UNET]["full"])
    rows = source.metrics(official)
    summary = source.summaries(rows)
    test = {name: {k: summary[name][k] for k in MEASURES} for name in PREDICTORS}
    scores = {"validation": validation, "test": test}
    source.require(all(math.isfinite(v) and 0 <= v <= 1 for split in scores.values()
                       for row in split.values() for v in row.values()), "Invalid score")
    pairs = {split: {k: paired(data, k) for k in MEASURES} for split, data in scores.items()}
    verify_pairs(pairs, vref, summary)

    # Distant AP is available for the 625-tile assessment, not the full validation set.
    # Keep this matrix separate to prevent a join across different tile populations.
    gaps = {"assessment": {}, "test": {}}
    for region, field in zip(REGIONS, ("ap", "new_ap", "far_ap")):
        for split in gaps:
            if split == "assessment":
                prox, four = (study["models"][name]["assessment"][field] for name in (UNET, TRIO))
            else:
                prox, four = (rows[name, region]["ap"] for name in (UNET, TRIO))
            gaps[split][region] = {UNET: prox, TRIO: four, "four_minus_proximity": four - prox}
    return {
        "tiles": {"validation": 1877, "assessment": 625, "test": 1689},
        "seeds": list(SEEDS), "updates": vref["steps"], "predictors": list(PREDICTORS),
        "score_units": "AP and recall are fractions. Multiply recall differences by 100 for pp.",
        "scope": "Same test scenes for all models. Supplementary comparisons only. "
                 "SD and leave-one-out ranges describe seed sensitivity on these scenes.",
        "inputs": {**VALIDATION, "official_test.json": source.SNAPSHOT},
        "scores": scores, "ensemble_ap": gaps, "firecomp_t2_minus_t0": pairs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    dest = parser.add_mutually_exclusive_group()
    dest.add_argument("--write", type=Path, metavar="DIR", help="Export the JSON and five-page PDF.")
    dest.add_argument("--check-pdf", action="store_true", help="Also reproduce the vector PDF.")
    args = parser.parse_args()
    data = build()
    if args.write or args.check_pdf:
        from .comparison_figures import render
        pdf = render(data)
    if args.write:
        args.write.mkdir(parents=True, exist_ok=True)
        text = json.dumps(data, indent=2, allow_nan=False) + "\n"
        (args.write / JSON.name).write_text(text, encoding="utf-8", newline="\n")
        (args.write / PDF.name).write_bytes(pdf)
        print(f"Wrote {JSON.name} and {PDF.name} to {args.write}")
        return
    baseline = json.loads(JSON.read_bytes())
    count = check_record(data, baseline, "comparison")
    source.require(data == baseline, "Published values differ at full precision")
    if args.check_pdf:
        source.require(pdf == PDF.read_bytes(), "Different figure file. Check plotting versions.")
    print(f"Verified {count} values for 18 predictors and six matched seeds.")
    for split, stats in data["firecomp_t2_minus_t0"].items():
        print(f"{split}: mean paired AP {stats['ap']['mean']:+.5f}, "
              f"new-fire AP {stats['new_ap']['mean']:+.5f}, "
              f"recall at 1% {100*stats['recall_1pct']['mean']:+.2f} pp")


if __name__ == "__main__":
    main()
