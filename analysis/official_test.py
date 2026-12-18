"""Check the frozen NDWS test record offline, or replay the two saved FP32 maps."""

import argparse
import csv
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path
from statistics import fmean, stdev

import numpy as np

from src.metrics import scores_from_counts
from .comparison import VERSION, check_reference
from .fp32 import ARMS, MEMBERS, ap, full_metrics
from .inputs import ROOT, digest
from .refresh import OUT, SEEDS
from .reliability import calibration, validate
from .strata import _spatial_masks

SNAPSHOT = "42a4a7755ed12d2c4d3e250b85ec760485cd4d5cba138399b1142984efbc3552"
RECORD = OUT / "official_test.json"
PUBLIC = ROOT / "results/ferid_official_test"
HANDOFF = ROOT / "handoff"
TRIO, UNET = "trio_A1", "NDWS_v1"
INDIVIDUAL = (*MEMBERS, *(f"{arm}_seed{s}" for s in SEEDS for arm in ARMS))
SUPPORT = {
    "overall": (6727699, 84331),
    "new_fire": (6589342, 60758),
    "distant_new": (6124492, 25328),
    "outer_distant_new": (4748336, 7324),
}
PROTOCOL = {
    "split": "NDWS official test", "tiles": 1689, "fit_validation_tiles": 789,
    "alerts_1pct": 67276, "ece_bins": 15,
    "order": "trio_A1 first, 16 supplementary checkpoints, then NDWS_v1. "
             "The same test split was also used for earlier benchmarks. No selection or fitting.",
    "source_commit": "be5aeaa6bb5d00242356369a28288e465537c5c8", "unet_commit": VERSION,
}
FIT = ("threshold", "slope", "intercept")
ERRORS = ("raw_brier", "raw_ece", "scaled_brier", "scaled_ece")
COUNTS = ("fixed_tp", "fixed_fp", "screened_tp", "screened_fp")
# Original private inputs. Identity is checked before deserializing any array.
FILES = {
    "official_test/metrics.zip": "c2b7c67dbe12d16d48bf50c5bba518b49c6c2b1b5a4344afba24134963743efa",
    "official_test/trio_A1.zip": "87a4ce67b99395ae77614748b8d1f3e14c21df24c22bec80ad50e652b03f6b29",
    "NDWS_Sanan_v1/manifest.json": "2d9c4e77c55c4fa1536df3d86884c2a4d70ab3d4f766f7b8cf57c46c212c69c2",
    "NDWS_Sanan_v1/SHA256SUMS": "4778077575b64cb7362771cfd9aa18249d0b673a36efeb3b1cac490bf3fad0f8",
    "NDWS_Sanan_v1/output/test_infer.npy": "73b53bbb641b2e35597e96c0cdd63dbab94d593e5693efec4de26426e1b5f452",
    "NDWS_Sanan_v1/output/test_infer.json": "f6362f75b3f54060fdf3c203f61e74f03314dad914b26fe03349de1eb5800b34",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equal(actual, expected, key):
    """Reject absent, non-finite and out-of-tolerance fields, including booleans."""
    if isinstance(expected, str):
        require(actual == expected, f"{key}: expected {expected}, got {actual!r}")
        return
    try:
        value = float(actual)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{key}: invalid value {actual!r}") from exc
    tol = 0.0 if type(expected) is int else 1e-10
    require(not isinstance(actual, bool) and math.isfinite(value)
            and math.isclose(value, expected, abs_tol=tol, rel_tol=0),
            f"{key}: expected {expected}, got {actual!r}")


def index_csv(data, keys):
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    fields = reader.fieldnames or []
    require(set(keys) <= set(fields) and len(fields) == len(set(fields)), "Bad CSV header")
    rows = {}
    for row in reader:
        key = row[keys[0]] if len(keys) == 1 else tuple(row[k] for k in keys)
        require(None not in row and None not in row.values(), f"Incomplete row {key}")
        require(key not in rows, f"Duplicate row {key}")
        rows[key] = row
    return rows


def check_table(data, keys, expected):
    rows = index_csv(data, keys)
    require(rows.keys() == expected.keys(), f"Unexpected or missing {keys} in table")
    for key, wanted in expected.items():
        require(rows[key].keys() == wanted.keys(), f"Different fields at {key}")
        for field, value in wanted.items():
            equal(rows[key][field], value, f"{key}/{field}")


def fits():
    """Read only coefficients already selected on validation."""
    rows = index_csv((OUT / "fp32.csv").read_bytes(), ("model",))
    comp = json.loads((OUT / "comparison.json").read_bytes())
    require(comp["fit"] == 789 and comp["release"] == VERSION, "Wrong validation study")
    result = {}
    for name in (*INDIVIDUAL, TRIO, UNET):
        src = (comp["models"][name]["assessment"] if name == UNET else rows[name])
        fit = {k: float(src[k]) for k in FIT}
        require(all(math.isfinite(x) for x in fit.values()) and 0 < fit["threshold"] < 1
                and fit["slope"] > 0, f"{name}: invalid calibration")
        if name == TRIO:
            for k in FIT:
                equal(comp["models"][name]["assessment"][k], fit[k], k)
        result[name] = fit
    return result


def metrics(record):
    """Expand the compact record into the same decision columns as the public CSV."""
    rows = {}
    for name, model in record["models"].items():
        for group, obs in model["groups"].items():
            n, pos = SUPPORT[group]
            row = dict(model=name, group=group, valid=n, positive=pos, ap=obs["ap"],
                       overall_recall_at_1pct=model["recall_1pct"] if group == "overall" else "")
            for mode, cut in (("fixed", 0.5), ("screened", model["fit"]["threshold"])):
                tp, fp = obs[mode + "_tp"], obs[mode + "_fp"]
                fn, tn = pos - tp, n - pos - fp
                require(min(tp, fp, fn, tn) >= 0, f"{name}/{group}: invalid counts")
                values = dict(threshold=cut, tp=tp, fp=fp, fn=fn, tn=tn,
                              **scores_from_counts(tp, fp, fn))
                row.update({f"{mode}_{k}": v for k, v in values.items()})
            row.update({k: obs[k] for k in ERRORS})
            rows[name, group] = row
    return rows


def summaries(rows):
    result = {}
    for name, group in rows:
        if group != "overall":
            continue
        all_pixels, new = rows[name, group], rows[name, "new_fire"]
        result[name] = dict(
            model=name, ap=all_pixels["ap"], new_ap=new["ap"],
            recall_1pct=all_pixels["overall_recall_at_1pct"], new_screened_f1=new["screened_f1"],
            **{k: all_pixels[k] for k in ("fixed_f1", "screened_f1", *ERRORS)},
        )
    return result


def paired_tables(summary):
    """Pair by seed, then compute the mean and sample SD before rounding."""
    pairs, transfer = {}, {}
    for metric in summary[TRIO]:
        if metric == "model":
            continue
        a, b = ([summary[f"{arm}_seed{s}"][metric] for s in SEEDS] for arm in ARMS)
        delta = [y - x for x, y in zip(a, b)]
        for seed, x, y in zip(SEEDS, a, b):
            pairs[metric, str(seed)] = dict(metric=metric, seed=seed, T0=x, T2=y, T2_minus_T0=y - x)
        transfer[metric] = dict(
            metric=metric, T0=fmean(a), T0_sd=stdev(a), T2=fmean(b), T2_sd=stdev(b),
            paired_delta=fmean(delta), delta_sd=stdev(delta),
            positive_deltas=sum(d > 0 for d in delta),
        )
    return pairs, transfer


def check_tables(record, read):
    rows = {k: v for k, v in metrics(record).items() if k[0] != UNET}
    summary = summaries(rows)
    pairs, transfer = paired_tables(summary)
    check_table(read("metrics.csv"), ("model", "group"), rows)
    check_table(read("summary.csv"), ("model",), summary)
    check_table(read("paired_seeds.csv"), ("metric", "seed"), pairs)
    check_table(read("transfer.csv"), ("metric",), transfer)


def check_public(record, directory):
    """If PR #8 is present, check the actual checkout, including run identities."""
    check_tables(record, lambda n: (directory / n).read_bytes())
    source = json.loads((directory / "models.json").read_bytes())
    expected = dict(source=record["research_commit"], stats_sha256=record["stats_sha256"],
                    members=list(MEMBERS), ensemble=record["models"][TRIO]["fit"], models={})
    for name in INDIVIDUAL:
        expected["models"][name] = {**record["checkpoints"][name], **record["models"][name]["fit"]}
    require(source == expected, "Mismatched public run, member order, checkpoint or calibration")


def audit(record):
    require(record["protocol"] == PROTOCOL, "Wrong split, alert budget or evaluation order")
    require(record["support"] == {g: list(v) for g, v in SUPPORT.items()}, "Wrong test support")
    require(set(record["checkpoints"]) == set(INDIVIDUAL), "Expected 16 checkpoints")
    require(record["members"] == list(MEMBERS), "Wrong four-model ensemble")
    require([(c["seed"], c["epoch"]) for c in record["unet_members"]]
            == [(43, 5), (44, 7), (45, 3)], "Wrong proximity ensemble")
    locked = fits()
    require(record["models"].keys() == locked.keys(), "Wrong predictor inventory")
    for name, model in record["models"].items():
        require(model["fit"] == locked[name], f"{name}: changed validation fit")
        require(model["groups"].keys() == SUPPORT.keys(), f"{name}: wrong population inventory")
        for group, obs in model["groups"].items():
            require(set(obs) == {"ap", *ERRORS, *COUNTS}, f"{name}/{group}: unexpected fields")
            for value in [model["recall_1pct"], obs["ap"], *(obs[k] for k in ERRORS)]:
                require(type(value) is float and 0 <= value <= 1, f"{name}/{group}: invalid metric")
            require(all(type(obs[k]) is int for k in COUNTS), f"{name}/{group}: non-integer count")
    # Enforce nesting both between groups and between the two raw operating points.
    rows = metrics(record)
    for name in locked:
        parent = None
        for group in SUPPORT:
            row = rows[name, group]
            if parent:
                for kind in ("tp", "fp", "fn", "tn"):
                    require(all(row[m + kind] <= parent[m + kind] for m in ("fixed_", "screened_")),
                            f"{name}/{group}: counts exceed parent population")
            lower, higher = sorted(("fixed_", "screened_"), key=lambda m: row[m+"threshold"])
            for kind in ("tp", "fp"):
                require(row[lower+kind] >= row[higher+kind], f"{name}/{group}: reversed cutoffs")
            parent = row


def read_inputs(root):
    """No extraction, code execution, model inference or fitting."""
    for name, expected in FILES.items():
        require(digest(root / name) == expected, f"{name}: SHA-256 mismatch")
    package = root / "NDWS_Sanan_v1"
    manifest = json.loads((package / "manifest.json").read_bytes())
    lines = (package / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    sums = {name: h for h, name in (line.split() for line in lines)}
    members = [dict(seed=r["seed"], epoch=r["epoch"], checkpoint_sha256=sums[r["weights"]])
               for r in manifest["members"]]
    original = json.loads((package / "output/test_infer.json").read_bytes())
    scores = {UNET: np.load(package / "output/test_infer.npy", mmap_mode="r", allow_pickle=False)}
    with zipfile.ZipFile(root / "official_test/metrics.zip") as z:
        protocol = json.loads(z.read("protocol.json"))
        receipt = json.loads(z.read("receipt.json"))
        archived = index_csv(z.read("metrics.csv"), ("model", "group"))
    require(protocol["models"].keys() == set(INDIVIDUAL), "Wrong model inventory")
    with zipfile.ZipFile(root / "official_test/trio_A1.zip") as z:
        trio = json.loads(z.read("protocol.json"))

        def array(name, expected):
            raw = z.read(name)
            require(hashlib.sha256(raw).hexdigest() == expected, f"Different row order or file: {name}")
            return np.load(io.BytesIO(raw), allow_pickle=False)

        x = array("test_x.npy", protocol["x"])
        require(x.shape == (1689, 12, 64, 64) and x.dtype == np.float32, "Wrong test input")
        prev = x[:, 11].copy()
        del x
        y = array("test_y.npy", protocol["y"])
        scores[TRIO] = array("trio_A1.npy", receipt["previous_ensemble"])
    require(y.shape == (1689, 64, 64) and y.dtype == np.int8, "Wrong test labels")
    for p in scores.values():
        require(p.shape == y.shape and p.dtype == np.float32, "Expected FP32 test predictions")
        validate(p, y, prev)
    require([Path(r["filename"]).stem for r in trio["members"]] == list(MEMBERS),
            "Unexpected ensemble members")
    locked = fits()
    require(trio["raw_thresholds"] == [0.5, locked[TRIO]["threshold"]]
            and [trio["a"], trio["b"]] == [locked[TRIO]["slope"], locked[TRIO]["intercept"]],
            "Inconsistent four-model calibration")
    checkpoints = {}
    for name, info in protocol["models"].items():
        require({k: info[k] for k in FIT} == locked[name], f"{name}: changed validation fit")
        checkpoints[name] = {k: info[k] for k in ("run_id", "seed", "endpoint", "checkpoint_sha256")}
    for name, member in zip(MEMBERS, trio["members"]):
        for k in ("run_id", "endpoint", "checkpoint_sha256"):
            require(checkpoints[name][k] == member[k], f"{name}: inconsistent {k}")
    record = dict(protocol=PROTOCOL.copy(), support={k: list(v) for k, v in SUPPORT.items()},
                  test_sha256=dict(x=protocol["x"], y=protocol["y"]),
                  research_commit=protocol["source"], stats_sha256=protocol["stats_sha256"],
                  members=list(MEMBERS), checkpoints=checkpoints, unet_members=members,
                  unet_release=original, models={})
    hashes = {**receipt["prediction_sha256"], TRIO: receipt["previous_ensemble"],
              UNET: FILES["NDWS_Sanan_v1/output/test_infer.npy"]}
    for name, fit in locked.items():
        record["models"][name] = dict(fit=fit, prediction_sha256=hashes[name], groups={})
    return record, archived, scores, prev, y, manifest["thresholds"]["benchmark"]


def populations(prev, y):
    masks = _spatial_masks(prev, y)
    far = masks["distance/over_5px"]
    return {"overall": y != -1, "new_fire": (y != -1) & (prev == 0), "distant_new": far,
            "outer_distant_new": far & masks["location/outside"]}


def measure(s, labels, fit):
    """A single raw cutoff per model. Validation calibration affects only Brier and ECE."""
    from scipy.special import expit
    from .study import logits

    fire = labels == 1
    result = {"ap": ap(s, fire)}
    for mode, cut in (("fixed", 0.5), ("screened", fit["threshold"])):
        alert = s >= cut
        result[mode + "_tp"] = int(np.count_nonzero(alert & fire))
        result[mode + "_fp"] = int(np.count_nonzero(alert & ~fire))
    scaled = expit(fit["slope"] * logits(s) + fit["intercept"])
    for mode, values in (("raw", s), ("scaled", scaled)):
        stats, _ = calibration(values, labels)
        for key in ("brier", "ece"):
            result[mode + "_" + key] = float(stats[key])
    return result


def replay(root):
    record, archived, scores, prev, y, benchmark = read_inputs(root)
    groups = populations(prev, y)
    for group, mask in groups.items():
        require((int(mask.sum()), int((y[mask] == 1).sum())) == SUPPORT[group],
                f"{group}: test denominator mismatch")
    for name in INDIVIDUAL:
        model = record["models"][name]
        model["recall_1pct"] = float(archived[name, "overall"]["overall_recall_at_1pct"])
        for group in groups:
            row = archived[name, group]
            model["groups"][group] = {k: float(row[k]) for k in ("ap", *ERRORS)}
            model["groups"][group].update({k: int(row[k]) for k in COUNTS})
    for name, p in scores.items():
        model = record["models"][name]
        model["recall_1pct"] = full_metrics(p, y, prev)["recall_0.01"]
        for group, mask in groups.items():
            s, labels = p[mask], y[mask]
            model["groups"][group] = measure(s, labels, model["fit"])
        if name == UNET:
            for key, group in [("all", "overall"), ("new", "new_fire"), ("far", "distant_new")]:
                mask = groups[group]
                check_reference(p[mask], y[mask], benchmark[key], record["unet_release"][key])
    audit(record)
    with zipfile.ZipFile(root / "official_test/metrics.zip") as z:
        check_tables(record, z.read)
    return record


def fingerprint(record):
    data = json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def load(path=RECORD):
    """Validated public aggregates for later reporting. No access to private inputs."""
    record = json.loads(path.read_bytes())
    audit(record)
    require(fingerprint(record) == SNAPSHOT, "Official test snapshot has changed")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Verify both private prediction maps")
    parser.add_argument("--handoff", type=Path, default=HANDOFF, help="Private handoff directory")
    parser.add_argument("--public", type=Path, help="Directory containing the five PR #8 data files")
    parser.add_argument("--export", type=Path, help="Write a new aggregate JSON from --replay")
    args = parser.parse_args()
    if args.export and not args.replay:
        parser.error("--export requires --replay")
    try:
        record = replay(args.handoff) if args.replay else load()
        if args.public or PUBLIC.exists():
            check_public(record, args.public or PUBLIC)
            print("Verified PR #8 model identities and 17 / 68 / 60 / 10 table rows.")
        if args.export:
            payload = json.dumps(record, indent=2, allow_nan=False) + "\n"
            with args.export.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(payload)
            print("Exported", args.export, fingerprint(record))
        elif args.replay:
            from .reproduce import check_record
            count = check_record(record, load(), "official_test")
            print(f"Verified {count} numeric values against the public snapshot.")
    except (ValueError, KeyError, TypeError, OSError, csv.Error, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Official test verification failed: {exc}\n")
    print("NDWS official test | 1,689 tiles | 18 predictors | 4 populations | 72 rows")
    for name in (UNET, TRIO):
        m = record["models"][name]
        print(f"{name}: AP {m['groups']['overall']['ap']:.5f}, "
              f"new AP {m['groups']['new_fire']['ap']:.5f}, Recall@1% {m['recall_1pct']:.2%}")
    print("Verified frozen validation parameters. No fitting or model selection.")


if __name__ == "__main__":
    main()
