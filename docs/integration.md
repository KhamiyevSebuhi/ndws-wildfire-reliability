# Verifying the NDWS reliability study

[Paper](../report/report.pdf) · [Analysis protocol](../analysis/README.md) ·
[Ensemble results](../results/reliability/comparison.json) ·
[Verification script](../analysis/verify_integration.py)

The study asks whether a model that ranks fire pixels well also detects
distant fires at a chosen decision threshold. Both ensembles use the same
625 assessment tiles. The threshold and calibration function for each model
were fitted on 789 separate tiles after screening for spatial overlap.

## Recompute the main comparison

Run `python -m analysis.reproduce` in the [CPU environment](../analysis/README.md#7-compare-the-two-released-ensembles).
This works with a clean source archive. It verifies the two prediction maps,
refits calibration and thresholds and checks all 1,368 numbers without a download.
The Git checks below are separate provenance checks for the full repository.

## Review the evidence

Use a full Git clone with Python 3.11 or later. Run the following from the
repository root on the study branch. The first check uses the standard
library and local Git objects. It requires no private prediction archive.

```sh
python -m analysis.verify_integration --study-only
```

This checks committed `HEAD`. It compares the original 58 study files and
accepts the offline replay revision only as a complete set of pinned files.
The published results stay identical for both revisions. The verifier checks
the analysis links in the README, verifies 25 release checksums and
recomputes 281 printed values across 14 LaTeX tables. It also checks the
three treatment means for each of five metrics against 18 matched training
runs. The paper must match either the original study or the submission
edition. The verifier checks the source and PDF as a pair using their Git
object IDs. A mix of editions or a newly generated PDF fails this check.
Both editions use the same results and table checks.

### Check a combined revision

Check the combined revision on the default branch. Run the second command
only if the fetch succeeds.

```sh
git fetch --no-tags origin main
python -m analysis.verify_integration --ref FETCH_HEAD
```

Record the commit ID printed by the verifier. A later fetch can replace
`FETCH_HEAD`. The verifier reads Git blobs without changing branches or
running training code. It exits with a nonzero status on a mismatch.

| Check | Study branch | Combined revision |
|---|---|---|
| Frozen analysis, tests, results and report | Required | Required |
| Shared data, metrics and report sources | 56 files | 56 files |
| Phase 10 archive | May be external at the pinned revision | All 46 files required in the target |
| NDWS v1 | Verified at the pinned revision | Same check, plus exact agreement if bundled |

A partial archive or a different bundled model package fails verification.
Add `--require-package` when the target is expected to contain the full
`models/NDWS_Sanan_v1` directory. The default allows the package to stay
on its own branch. A passing check concerns the study files in the selected
commit. It does not establish review approval, training compatibility or
the merge status of another branch.

### Source revisions

| Source | Frozen revision | Purpose |
|---|---|---|
| Reliability study | [42f1323](https://github.com/KhamiyevSebuhi/ndws-wildfire-reliability/commit/42f1323e2a210f91edc0d49d964bf5902ea8df45) | Analysis code, tests, evidence and IEEE paper |
| Phase 10 | [c6fa044](https://github.com/KhamiyevSebuhi/ndws-wildfire-reliability/commit/c6fa044d4660092b56239b1f1305e8533cc1ec9c) | Shared inputs and transfer experiments |
| NDWS v1 | [f3de413](https://github.com/KhamiyevSebuhi/ndws-wildfire-reliability/commit/f3de413b80ebcbc4db676b1a05ac6cb8aa04cce5) | Model package, validation scores and comparison records |

If a source is missing, fetch the corresponding branch or commit and its
history. A shallow clone also needs the common ancestor of the study and
Phase 10 revisions. The checker itself does not fetch missing objects.
A change to a pinned input calls for reviewing the affected results before
updating the reference.

## Optional independent checks

### Recompute the two ensemble comparisons

Install NumPy, SciPy and scikit-learn for this step. The input root must
contain the original `data/processed/val_x.npy`, `data/processed/val_y.npy`
and `handoff/trio_A1.npy`. The proximity predictions come from the
checksum-verified Git release. Keep local data and archives outside Git.

```sh
python -m analysis.verify_integration --study-only --maps .
```

The verifier checks input hashes and assessment indices, computes distance
from the current fire mask and checks nine metrics and twelve confusion
counts per ensemble. It uses the stored thresholds and calibration
coefficients. Counts must match exactly. The absolute metric tolerance
is 1e-10. No test arrays are read.

### Compare a complete replay

Follow the [reproduction guide](../analysis/README.md) in a separate
checkout. Direct all generated outputs to a fresh directory with the same
structure as [the published results](../results/reliability/). Supply
that directory to the verifier from the original checkout.

```sh
python -m analysis.verify_integration --study-only --replay ../replay
```

The replay must contain exactly the 24 expected files. CSV and JSON line
endings are normalized. Figures are compared byte for byte, so use the
same plotting environment. A one-step difference between adjacent binary64
values is reported and accepted only in the `full_recall_0.01` column of
`fp32.csv`. The earlier calculation converted hits to a mean and back.
For T2 seed 42 the count remains 30,019 hits among 102,594 positives.

## Interpreting the results

| Internal assessment | Proximity U-Net | Four-model ensemble |
|---|---:|---:|
| Overall average precision | 0.30840 | 0.32364 |
| New-fire average precision | 0.26402 | 0.27689 |
| Distant new-fire average precision | 0.20585 | 0.22459 |
| Fitted threshold | 0.40120 | 0.41156 |
| F1 at that threshold | 0.35500 | 0.36508 |
| True positive pixels | 13,291 | 13,287 |
| False positive pixels | 25,046 | 22,960 |
| Distant positives detected out of 14,411 | 2,848 | 2,466 |
| Distant recall | 19.76% | 17.11% |
| Raw Brier score | 0.021511 | 0.014038 |
| Calibrated Brier score | 0.011871 | 0.011760 |

The four-model ensemble produced 2,086 fewer false positives and four
fewer true positives overall. The proximity ensemble detected 382 more
distant positive pixels at its fitted threshold. Average precision
summarizes ranking across thresholds. Recall describes the decisions
at one threshold. Both thresholds were selected for overall F1.

Calibration reduced the Brier score for each ensemble. The paired
difference after calibration (four-model minus proximity) was −0.000111.
Its 95% interval [−0.000252, +0.000030] spans zero across 1,000 paired
resamples of 472 spatial components. The relative advantage remains uncertain.

Across six matched seeds, FireComp pretraining improved full-validation AP
in all six comparisons, from 0.29866 to 0.30946 on average. The mean F1
on the 625 assessment tiles changed from 0.34195 to 0.34153. These
comparisons reuse validation data during model development. Pixel counts
can include multiple observations of a single incident. Historical test
entries in the paper are checked from archived summaries only.
