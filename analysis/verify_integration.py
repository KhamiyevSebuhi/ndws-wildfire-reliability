"""Verify the frozen NDWS study, its paper and optional validation replays.

Read committed blobs only. The primary audit needs Python 3.11+ and Git.
See docs/integration.md for the difference between a study and an integrated revision.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from statistics import fmean, stdev

# These identify the evidence being verified, independent of the checker revision.
BASE = "c6fa044d4660092b56239b1f1305e8533cc1ec9c"
STUDY = "42f1323e2a210f91edc0d49d964bf5902ea8df45"
RELEASE = "f3de413b80ebcbc4db676b1a05ac6cb8aa04cce5"
# The submission updates the paper without changing the frozen experiments.
SUBMISSION_PAPER = {
    "report/report.tex": "100644 blob 5231b803fc8b29c4ac2c70d450db2dd8e9f9a6a7",
    "report/report.pdf": "100644 blob 36f4dac48850f1a3c1c6e8311e1a64df17ff6cbf",
}
# The CPU replay refactors input handling without changing any published result.
# Accept the original study or this complete revision, never a partial upgrade.
REPLAY_EDITION = {
    "analysis/comparison.py": "100644 blob b4700dc82830c69105bc232b056220bbaf17959c",
    "analysis/fp32.py": "100644 blob 03284a4721e84fcc6f92337a43933cb689b162c1",
    "analysis/overlap.py": "100644 blob aaf2c0b8a5187509dd834aa8d2cce8cc7dbbb000",
    "analysis/strata.py": "100644 blob fe49218cb892b2388c68626973e3662c052d8621",
    "analysis/README.md": "100644 blob 84333c4398384a820fe25541f885e3d4ebebc539",
    "analysis/reproduce.py": "100644 blob 4177de61114ba514242baa2ce3e92bd5a24d34a5",
    "analysis/validation.npz": "100644 blob 915ef7e85c1b40a05cedf4e2b63e4250c880bf21",
    "tests/test_reproduce.py": "100644 blob 3597b03a8fba703a4b422fad4cd9470c67e1b663",
}
PACKAGE = "models/NDWS_Sanan_v1/"
RESULT = "results/reliability/"
PHASE10 = "results/phase10_final/"
DEFAULT_REPO = Path(__file__).resolve().parents[1]
SHARED_FILES = {
    "src/constants.py",
    "src/data.py",
    "src/metrics.py",
    "src/baselines.py",
    "runs/persistence/metrics.json",
    "report/references.bib",
    "report/ferid_references.bib",
    "report/figures/phase6a/validation_ap.pdf",
}
SHARED_DIRS = (
    "report/generated/",
    "report/tables/",
    "results/phase6a/",
    PHASE10,
    "results/phase5d/",
    "results/phase5f/",
    "results/phase5h/",
    "results/phase5j/",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Revision:
    """Inspect one resolved commit without checking it out or running code from it."""

    def __init__(self, repo, ref):
        self.repo = repo.resolve()
        self.sha = (
            self.git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}")
            .decode()
            .strip()
        )

    def git(self, *args):
        try:
            return subprocess.check_output(
                ["git", "-C", str(self.repo), *args],
                env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_NO_REPLACE_OBJECTS": "1"},
                stderr=subprocess.PIPE,
            )
        except subprocess.CalledProcessError as exc:
            detail = exc.stderr.decode(errors="replace").strip()
            raise ValueError(
                f"{detail}\nCheck the local refs and history in docs/integration.md."
            ) from exc

    def read(self, path, rev=None):
        return self.git("cat-file", "blob", f"{rev or self.sha}:{path}")

    def tree(self, rev=None):
        entries = self.git("ls-tree", "-rz", rev or self.sha).decode().split("\0")
        return {path: entry for entry, path in (line.split("\t", 1) for line in entries if line)}

    def records(self, path, rev=None):
        return list(csv.DictReader(io.StringIO(self.read(path, rev).decode("utf-8-sig"))))

    def result(self, name):
        return json.loads(self.read(RESULT + name + ".json"))


def snapshot(rev, tree, *, study_only=False):
    """Compare file modes and object IDs. Keep the verifier outside its own baseline."""
    supplied = rev.tree(STUDY)
    # Accept only a complete, matching source/PDF pair from either edition.
    if any(tree.get(p) != supplied[p] for p in SUBMISSION_PAPER):
        require(
            all(tree.get(p) == entry for p, entry in SUBMISSION_PAPER.items()),
            "Unrecognized paper pair. Check report/report.tex and report/report.pdf together.",
        )
        supplied.update(SUBMISSION_PAPER)
    base = rev.tree(BASE)
    delta = rev.git("diff", "--name-only", "--no-renames", "-z", BASE + "..." + STUDY)
    paths = set(delta.decode().split("\0")) - {"", "README.md"}
    require(len(paths) == 58, "Unexpected frozen study inventory")
    if any(tree.get(p) != supplied.get(p) for p in REPLAY_EDITION):
        supplied.update(REPLAY_EDITION)
        paths.update(REPLAY_EDITION)
        require(b"python -m analysis.reproduce" in rev.read("README.md"),
                "Missing offline reproduction command")
    inputs = SHARED_FILES | {p for p in base if p.startswith(SHARED_DIRS)}
    # The feature branch predates Phase 10. Never accept a partial or edited archive.
    if study_only and not any(p.startswith(PHASE10) for p in tree):
        external = {p for p in inputs if p.startswith(PHASE10)}
        inputs -= external
        print(f"Phase 10: {len(external)} external files at {BASE[:7]}. Integration not assessed.")
    changed = sorted(
        [p for p in paths if tree.get(p) != supplied[p]]
        + [p for p in inputs if tree.get(p) != base[p]]
    )
    require(
        not changed, f"{len(changed)} missing or changed files. Recheck: " + ", ".join(changed[:6])
    )
    readme = rev.read("README.md")
    require(
        all(
            p in readme
            for p in (b"analysis/README.md", b"report/report.pdf", b"analysis.comparison")
        ),
        "Missing validation guide links",
    )
    print(
        f"Frozen study: {len(paths)} files and README links. Shared files in target: {len(inputs)}."
    )
    return {p.removeprefix(RESULT) for p in paths if p.startswith(RESULT)}


def release_package(rev, tree):
    """Verify the external release and reject a different or partial bundled copy."""
    source = {k: v for k, v in rev.tree(RELEASE).items() if k.startswith(PACKAGE)}
    bundled = {k: v for k, v in tree.items() if k.startswith(PACKAGE)}
    require(not bundled or source == bundled, "NDWS v1 package changed or incomplete")
    sums = rev.read(PACKAGE + "SHA256SUMS", RELEASE).decode().splitlines()
    hashes = {}
    for line in sums:
        checksum, filename = line.split(maxsplit=1)
        hashes[filename] = checksum
    require(len(hashes) == len(sums) == 25, "Unexpected package inventory")
    require(
        set(source) == {PACKAGE + p for p in [*hashes, ".gitattributes", "SHA256SUMS"]},
        "Unlisted files in NDWS v1",
    )
    for path, expected in hashes.items():
        data = rev.read(PACKAGE + path, RELEASE)
        require(hashlib.sha256(data).hexdigest() == expected, f"Hash mismatch: {path}")
    saved = rev.result("comparison")
    require(
        saved["release"] == RELEASE
        and saved["prediction_sha256"]["NDWS_v1"] == hashes["val_pred.npy"],
        "Study uses another prediction revision",
    )
    print(
        f"NDWS v1: {len(hashes)} SHA-256 checks passed.",
        "Packaged in target." if bundled else "External pinned release.",
    )
    return bool(bundled)


def check_fp32_csv(saved, new):
    """Allow one binary64 step for the archived recall calculation only."""
    old, fresh = [list(csv.reader(io.StringIO(buf.decode()))) for buf in (saved, new)]
    require(old and fresh and old[0] == fresh[0], "FP32 column mismatch")
    for before, after in zip(old[1:], fresh[1:], strict=True):
        for col, a, b in zip(old[0], before, after, strict=True):
            if a == b:
                continue
            # Earlier versions converted hit counts to a mean and back before division.
            message = f"FP32 mismatch: {before[0]} {col}"
            require(col == "full_recall_0.01", message)
            x, y = float(a), float(b)
            require(0 <= x <= 1 and 0 <= y <= 1 and x != y and math.nextafter(x, y) == y, message)
            print(f"One binary64 step in {before[0]} {col}: {a} -> {b}")


def check_replay(rev, folder, paths):
    """Compare a separately generated output tree with the tracked results."""
    require(folder.is_dir(), f"Replay directory not found: {folder}")
    require(folder.resolve() != (rev.repo / RESULT).resolve(), "Select independent replay output")
    seen = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    require(seen == paths, f"Replay inventory differs: {sorted(paths ^ seen)[:6]}")
    for name in sorted(paths):
        saved, new = rev.read(RESULT + name), (folder / name).read_bytes()
        if name.endswith((".json", ".csv")):
            saved, new = (v.replace(b"\r\n", b"\n") for v in (saved, new))
        if saved != new and name == "fp32.csv":
            check_fp32_csv(saved, new)
        else:
            require(saved == new, "Replay differs: " + name)
    print(f"Replay files verified: {len(paths)} (text line endings normalized).")


def table_fields(tex, name):
    """Extract numeric cells after the heading from this report's tabular layouts."""
    marker = r"\label{tab:" + name + "}"
    require(tex.count(marker) == 1, f"Missing or duplicate table: {name}")
    block = tex.split(marker)[1].split(r"\end{tabular}")[0]
    rows = [
        line.strip()[:-2].split("&")
        for line in block.splitlines()
        if "&" in line and line.strip().endswith("\\\\")
    ]
    for fields in rows[2 if name == "aux" else 1 :]:
        start = 2 if name in ("reserve", "benchmark", "budgets") else 1
        values = []
        for cell in fields[start:]:
            cell = cell.strip().replace("$", "").replace(r"\pm", " ")
            for token in cell.strip("[]").replace(", ", " ").replace(",", "").split():
                require(re.fullmatch(r"[+-]?(?:\d*\.)?\d+", token), f"{name}: unexpected {token}")
                values.append(token)
        yield fields[0].strip(), values


def transfer_archive(rev):
    """Recompute three treatment means from the pinned 18-run transfer experiment."""
    archive = rev.result("phase10")
    require(archive["source_commit"] == BASE, "Unexpected transfer revision")
    transfer = archive["full_validation"]
    seeds = transfer["paired_seeds"]
    arms = ("T0", "T1", "T2")
    require(seeds == [42, 43, 44, 101, 202, 303], "Unexpected transfer seeds")
    rows = {}
    for row in rev.records(PHASE10 + "transfer.csv", BASE):
        if row["arm"] not in arms:
            continue
        key = row["arm"], int(row["seed"])
        require(
            key not in rows and row["policy"] == "terminal" and int(row["steps"]) == 6552,
            f"Duplicate or unmatched training endpoint: {key}",
        )
        rows[key] = row
    require(set(rows) == {(a, s) for a in arms for s in seeds}, "Incomplete transfer archive")
    for metric, summary in transfer["transfer"].items():
        for arm in arms:
            sample = [float(rows[arm, s][metric]) for s in seeds]
            require(
                abs(fmean(sample) - summary["means"][arm]) < 1e-12,
                f"Archive mean differs: {arm} {metric}",
            )
    return transfer


def benchmark_tables(rev, table):
    """Compare the original three-seed benchmark and single-seed screens."""
    archive = {
        (r["configuration"], int(r["seed"])): r for r in rev.records("results/phase6a/per_run.csv")
    }
    models = (
        "Standard U-Net",
        "ResNet18 U-Net scratch",
        "ResNet18 U-Net ImageNet full",
        "ResNet18 U-Net ImageNet frozen",
        "SegFormer-B0 scratch",
        "SegFormer-B0 ImageNet shared LR",
    )
    seeds = (42, 43, 44)
    metrics = ("overall_ap", "new_fire_ap", "fixed_f1", "budget_0.01_recall")
    averages = []
    for model in models:
        row = []
        for metric in metrics:
            sample = [float(archive[model, seed][metric]) for seed in seeds]
            row.extend((fmean(sample), stdev(sample)))
        averages.append(row)
    table("ferid-final-validation", averages)
    screens = [
        (f"U-Net {loss}", models[0]) for loss in ("bce_unweighted", "bce_pos3", "focal_pos3", "bce")
    ]
    screens += [
        ("SegFormer-B0 ImageNet differential LR", models[5]),
        ("ResNet18 U-Net ImageNet differential LR", models[2]),
        ("Independent hybrid", models[2]),
    ]
    table(
        "ferid-final-screens",
        [
            [
                (float(archive[a, 42][k]) - float(archive[b, 42][k])) * scale
                for k, scale in zip((metrics[0], metrics[1], metrics[3]), (1, 1, 100), strict=True)
            ]
            for a, b in screens
        ],
    )


def spatial_tables(rev, table):
    """Verify threshold, calibration, coverage and fixed-budget measurements."""
    focal = [f"phase4_unet_focal_fp32_seed{seed}" for seed in (42, 43, 44)]
    summary = {(r["run_id"], r["population"]): r for r in rev.records(RESULT + "study/summary.csv")}

    def avg(runs, key, area="overall"):
        return fmean(float(summary[run, area][key]) for run in runs)

    table(
        "decision",
        [
            [avg(runs, k) for k in ("precision", "recall", "f1")]
            + [avg(runs, "recall", "new_fire")]
            for runs in (["persistence"], ["logreg"], ["logreg_nbr"], focal)
        ],
    )
    spatial = rev.result("study/spatial")
    cal = [spatial["calibration"][run] for run in focal]
    scales = (100, 100, 1, 1)
    table(
        "calibration",
        [
            [
                100 * avg(focal, "mean_score"),
                100 * avg(focal, "ece"),
                avg(focal, "brier"),
                avg(focal, "ap", "new_fire"),
            ],
            *[
                [
                    scale * fmean(c[mode][k] for c in cal)
                    for scale, k in zip(
                        scales, ("mean_score", "ece", "brier", "ap_new"), strict=True
                    )
                ]
                for mode in ("pooled", "spatial")
            ],
        ],
    )

    strata = {
        (r["run_id"], r["group"]): r
        for r in rev.records(RESULT + "study/strata.csv")
        if r["population"] == "new_fire"
    }
    groups = [
        "location/center",
        "location/outside",
        "distance/adjacent",
        "distance/to_5px",
        "distance/over_5px",
    ]
    groups += [
        f"{var}/{level}"
        for var in ("wind", "elevation", "ndvi")
        for level in ("low", "middle", "high")
    ]
    conditions = []
    for group in groups:
        rows = [strata[run, group] for run in focal]
        positives = {int(r["tp"]) + int(r["fn"]) for r in rows}
        require(len(positives) == 1, f"Different denominators for {group}")
        conditions.append(
            [
                positives.pop(),
                100 * fmean(float(r["recall"]) for r in rows),
                fmean(float(r["f1"]) for r in rows),
            ]
        )
    table("conditions", conditions)

    comparison = rev.result("comparison")
    pair = [comparison["models"][model] for model in ("NDWS_v1", "trio_A1")]
    views = []
    for name in ("logreg_nbr", "unet_mean"):
        r = spatial["matched"][name]
        views.append([r["center_recall"], r["outside_recall"], r["gap"], *r["gap_interval"]])
    for model in pair:
        m = model["assessment"]
        views.append(
            [
                m[key]
                for key in (
                    "matched_center_recall",
                    "matched_outside_recall",
                    "matched_gap",
                    "gap_lo",
                    "gap_hi",
                )
            ]
        )
    table("views", [[100 * x for x in row] for row in views])

    budgets = {
        (r["run_id"], float(r["budget"]), r["group"]): r
        for r in rev.records(RESULT + "study/budget.csv")
    }
    outer = "location/outside/over_5px"
    fields = (("overall", "f1", 1), ("new_fire", "recall", 100), (outer, "recall", 100))
    pooled = []
    for pct in (1, 2):
        for runs in (["logreg_nbr"], focal):
            pooled.append(
                [
                    scale * fmean(float(budgets[run, pct / 100, group][key]) for run in runs)
                    for group, key, scale in fields
                ]
            )
        pooled.append(
            [
                scale * fmean(c["outer_far_reserve"][f"top_{pct}pct"][group][key] for c in cal)
                for group, key, scale in fields
            ]
        )
    table("budgets", pooled)


def ensemble_tables(rev, table):
    """Check both released ensembles against identical populations and alert budgets."""
    comparison = rev.result("comparison")
    pair = [comparison["models"][model] for model in ("NDWS_v1", "trio_A1")]
    outer = "location/outside/over_5px"
    ensemble_rows, reserve = [], []
    for model in pair:
        m, s = model["assessment"], model["strata"]
        ensemble_rows.append(
            [
                model["full"]["ap"],
                m["ap"],
                m["new_ap"],
                m["far_ap"],
                m["threshold"],
                m["fixed_f1"],
                m["selected_f1"],
                100 * m["selected_recall"],
                100 * m["new_selected_recall"],
                *[100 * s[k]["recall"] for k in ("distance/over_5px", "wind/low", "wind/high")],
                s["all"]["fp"],
                m["raw_brier"],
                m["scaled_brier"],
                100 * m["raw_ece"],
                100 * m["scaled_ece"],
            ]
        )
        for fraction in (0, 0.1):
            b = {
                r["group"]: r
                for r in model["budgets"]
                if r["reserve"] == fraction and r["budget"] == 0.02
            }
            reserve.append([b[outer]["tp"], b["overall"]["tp"], b["overall"]["f1"]])
    table("ensembles", zip(*ensemble_rows, strict=True))
    table("reserve", reserve)

    fp32 = {r["model"]: r for r in rev.records(RESULT + "fp32.csv")}
    transfer = transfer_archive(rev)
    arms = ("T0", "T2")
    keys = ("full_ap", "full_new_ap", "full_brier", "scaled_brier", "selected_f1")
    means = [
        [
            fmean(float(fp32[f"{arm}_seed{s}"][key]) for s in transfer["paired_seeds"])
            for arm in arms
        ]
        for key in keys
    ]
    for key, row in zip(keys[:3], means[:3], strict=True):
        reference = transfer["transfer"][key.removeprefix("full_")]["means"]
        require(
            all(abs(x - reference[arm]) < 1e-8 for x, arm in zip(row, arms, strict=True)),
            f"Transfer means differ for {key}",
        )
    table("transfer", means)


def companion_tables(rev, table):
    """Use the pinned research reports for aggregate-only comparisons."""
    # The mixing rows have only published aggregate evidence.
    experiment = rev.read("docs/sanan_report.md", RELEASE).decode()
    candidates = json.loads(rev.read(PACKAGE + "comparison.json", RELEASE))["candidates"]
    choice = []
    for name in ("NDWS only", "NDWS + FireComp"):
        lines = [line for line in experiment.splitlines() if line.startswith(f"| {name} |")]
        require(len(lines) == 1, f"Expected one mixing row for {name}")
        choice.append([float(x) for x in lines[0].split("|")[2:4]])
    choice.extend(
        [[candidates[k]["holdout"][area] for area in ("new", "far")] for k in ("Base", "H1")]
    )
    table("choice", choice)

    evidence = rev.result("study/benchmark")
    table(
        "aux",
        [
            [
                r[arm][key]
                for key in ("ap_new", "alerts_on_zero_growth_tiles")
                for arm in ("baseline", "aux_count")
            ]
            for r in evidence["paired_validation"]["pairs"]
        ],
    )
    features = [evidence["input_sensitivity"]["models"][k] for k in ("concat", "attention")]
    table(
        "features",
        [[r["ap_new"] for r in features]]
        + [
            [r["delta_ap_new"][f] for r in features]
            for f in ("wind", "temperature", "humidity", "vegetation", "terrain")
        ],
    )
    history = evidence["historical_test"]
    table(
        "benchmark",
        [
            [history[model][area][k] for k in ("auc_pr", "precision", "recall", "f1")]
            for model in ("attention_mean", "auxiliary_seed42")
            for area in ("all", "new")
        ],
    )


def check_paper(rev):
    tex = rev.read("report/report.tex").decode()
    for filename in ("ferid_final_validation", "ferid_final_screens"):
        block = r"\input{tables/" + filename + "}"
        require(block in tex, f"Missing {block}")
        tex = tex.replace(block, rev.read(f"report/tables/{filename}.tex").decode())

    counts = {}

    def table(name, rows):
        n = 0
        for (label, tokens), targets in zip(table_fields(tex, name), rows, strict=True):
            for token, target in zip(tokens, targets, strict=True):
                places = len(token.partition(".")[2])
                require(
                    float(token) == float(f"{target:.{places}f}"),
                    f"Table {name}, row {label}: printed {token}, source {target}",
                )
                n += 1
        require(n, "Empty table: " + name)
        counts[name] = n

    benchmark_tables(rev, table)
    spatial_tables(rev, table)
    ensemble_tables(rev, table)
    companion_tables(rev, table)
    require(len(counts) == 14 and sum(counts.values()) == 281, "Incomplete table coverage")
    require(len(counts) == tex.count(r"\begin{tabular}"), "Unexpected table inventory")
    print(
        f"TeX: {sum(counts.values())} rounded numbers in {len(counts)} tables match their sources."
    )


def check_maps(rev, root):
    """Independent pixel cross-check. No imports from the repository."""
    import numpy as np
    from scipy.ndimage import distance_transform_edt
    from scipy.special import expit, logit
    from sklearn.metrics import average_precision_score, brier_score_loss, f1_score

    comparison = rev.result("comparison")
    idx = np.sort(np.random.default_rng(2026).permutation(1877)[:625])
    require(
        hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest()
        == comparison["split"]["assessment"],
        "Different assessment index",
    )
    manifest = json.loads(rev.read(PACKAGE + "manifest.json", RELEASE))
    require(idx.tolist() == manifest["holdout_tiles"], "Different release index")

    def load(path, expected):
        with path.open("rb") as fh:
            require(
                hashlib.file_digest(fh, "sha256").hexdigest() == expected,
                f"Input fingerprint mismatch: {path.name}",
            )
        return np.load(path, allow_pickle=False, mmap_mode="r")

    def validation(name):
        return load(root / "data/processed" / name, manifest["validation_sha256"][name])

    y = validation("val_y.npy")[idx]
    prev = validation("val_x.npy")[idx, 11]
    valid = y != -1
    new = valid & (prev == 0)
    far = new.copy()
    for i, tile in enumerate(prev):
        far[i] &= (tile == 1).any() & (distance_transform_edt(tile != 1) > 5)
    require(
        (valid.sum(), new.sum(), (y[far] == 1).sum()) == (2504914, 2443112, 14411),
        "Different assessment population",
    )

    for name in ("NDWS_v1", "trio_A1"):
        if name == "NDWS_v1":
            # release_package has already checked this blob against the manifest.
            raw = rev.read(PACKAGE + "val_pred.npy", RELEASE)
            pred = np.load(io.BytesIO(raw), allow_pickle=False)
        else:
            pred = load(root / "handoff/trio_A1.npy", comparison["prediction_sha256"][name])
        require(pred.shape == (1877, 64, 64) and pred.dtype == np.float32, "Expected FP32 tiles")
        p = pred[idx].astype(float)
        reference = comparison["models"][name]
        m = reference["assessment"]
        decision = p >= m["threshold"]
        observed = {}
        for key, area, mask in (
            ("ap", "all", valid),
            ("new_ap", "new", new),
            ("far_ap", "distance/over_5px", far),
        ):
            observed[key] = average_precision_score(y[mask], p[mask])
            codes = 2 * y[mask].astype(int) + decision[mask]
            counts = np.bincount(codes, minlength=4)
            expected = [reference["strata"][area][k] for k in ("tn", "fp", "fn", "tp")]
            require(counts.tolist() == expected, f"{name}: {area} decision counts changed")
        observed["selected_f1"] = f1_score(y[valid], decision[valid])
        observed["fixed_f1"] = f1_score(y[valid], p[valid] >= 0.5)
        corrected = expit(m["slope"] * logit(np.clip(p[valid], 1e-6, 1 - 1e-6)) + m["intercept"])
        for stage, scores in (("raw", p[valid]), ("scaled", corrected)):
            observed[stage + "_brier"] = brier_score_loss(y[valid], scores)
            bins = np.minimum((scores * 15).astype(int), 14)
            residual = np.bincount(bins, weights=scores - y[valid], minlength=15)
            observed[stage + "_ece"] = np.abs(residual).sum() / scores.size
        error = max(abs(float(v) - m[k]) for k, v in observed.items())
        require(
            all(abs(float(v) - m[k]) < 1e-10 for k, v in observed.items()),
            f"{name}: independent metrics disagree ({error:.3g})",
        )
        print(f"{name}: {len(observed)} independent metrics, 12 counts, max error {error:.3g}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo", type=Path, default=DEFAULT_REPO, help="Repository containing the commits"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--study-only", action="store_true", help="Audit HEAD with the external Phase 10 archive"
    )
    mode.add_argument("--ref", help="Check a combined revision, e.g. FETCH_HEAD or origin/main")
    parser.add_argument("--replay", type=Path, help="Fresh results from a separate replay")
    parser.add_argument(
        "--require-package", action="store_true", help="Require NDWS v1 inside this commit"
    )
    parser.add_argument(
        "--maps", type=Path, help="Root of local validation inputs and four-model predictions"
    )
    args = parser.parse_args()

    ref = "HEAD" if args.study_only else args.ref
    rev = Revision(args.repo, ref)
    print(f"Checking {ref} at {rev.sha}")
    tree = rev.tree()
    files = snapshot(rev, tree, study_only=args.study_only)
    bundled = release_package(rev, tree)
    require(not args.require_package or bundled, "NDWS v1 is still external to this revision")
    check_paper(rev)
    if args.maps:
        check_maps(rev, args.maps)
    if args.replay:
        check_replay(rev, args.replay, files)
    if not (args.maps or args.replay):
        print("Stored evidence only. No pixel or replay checks requested.")
    scope = "Study" if args.study_only else "Combined revision"
    print(f"{scope} checks passed for {rev.sha[:12]}.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, IndexError, ImportError, csv.Error) as error:
        sys.exit(f"CHECK FAILED: {error}")
