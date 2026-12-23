# How reliable are next-day fire probabilities?

[Integrated IEEE report](../report/report.pdf) ·
[Official test explorer](https://ndws-wildfire.pages.dev/) ·
[22-slide presentation](../presentation/presentation.pdf) ·
[Earlier validation results in Azerbaijani](../report/reliability/overview.html) ·
[Validation study](#4-spatial-overlap-and-reliability) ·
[Official test](#8-official-test-results) ·
[Model comparison](#9-model-comparison-and-firecomp-transfer) ·
[Calibration and alerts](#10-calibration-and-alert-thresholds) ·
[Spatial coverage](#11-spatial-coverage-on-the-official-test) ·
[Reproduce the paper](#12-reproduce-the-official-test-paper)

Sections 1–7 use NDWS validation labels for new measurements. Training inputs define the
environmental groups. The histogram and pixel-level analyses use different
bins and tile sets. Section 5 also audits previously published aggregate
benchmark scores. The optional replays in sections 8, 10, 11 and 12 open saved test arrays, and the position and
retraining modules in section 12 score the test tiles again.

For the current paper, start with [section 12](#12-reproduce-the-official-test-paper).
For the earlier validation comparison, see
[section 7](#7-compare-the-two-released-ensembles). Sections 1–6 cover supporting experiments.

## 1. What can we tell from the committed results?

From the repository root, run `python -m analysis.archived` with Python 3.11+,
NumPy and Matplotlib. No downloads or checkpoints are required.
The [figure](../results/reliability/archived/bounds.png),
[bounds](../results/reliability/archived/bounds.csv) and
[operating points](../results/reliability/archived/operating_points.csv)
cover 11 distinct seed-42 runs from Phases 5D, 5F, 5H and 5J, plus persistence.
They cover all 1,877 validation tiles, with 102,594 fires in 7,500,385 observed pixels.

| U-Net loss | AP | Mean predicted probability | ECE bounds in percentage points |
|---|---:|---:|---:|
| Focal | 0.31457 | 6.89–9.19% | 5.54–7.83 |
| Unweighted BCE | 0.31458 | 0.88–1.17% | 0.31–0.54 |
| BCE, positive weight 3 | 0.31674 | 2.09–2.78% | 0.73–1.42 |

Focal and unweighted BCE gave nearly identical AP. The mean Focal score
exceeded the observed fire rate of 1.37% by at least 5.52 percentage points.
The two ECE intervals are disjoint. The conclusion is specific to these
checkpoints, seed and binning scheme. Replication would be needed for a
general claim about losses.

### Derivation

The FP32 validation summaries preserve the positive and negative counts
in each of 64 logarithmic score bins. For a bin with edges L and U, k
fires among n pixels, and total score S, we have nL ≤ S ≤ nU. This bin's
contribution to binary ECE is |S − k| / N, where N counts all observed pixels.

* Lower contribution = max(0, nL − k, k − nU) / N.
* Upper contribution = max(|nL − k|, |nU − k|) / N.
* Bound the Brier sum by evaluating squared errors at the bin endpoints.
  The error increases with score for label 0 and decreases for label 1.

Sum across bins. Use zero as the first lower edge because scores were floored
at 1e-8 for binning. Bounds express missing within-bin information. They have
no confidence level. For binary persistence both ECE and Brier equal (FP + FN) / N.
Tail counts are exact at the stored internal edges. The 0.5 row comes directly
from the recorded metrics. The grid does not identify an exact F1 optimum.

## 2. How do the baselines behave at a threshold selected on different tiles?

Run in a separate environment using `python -m pip install -r analysis/requirements.txt`.
Use a clean train/validation data directory and the repository root as working directory.
The first command downloads the official v2 archive and extracts just the 17 train/eval files.
Skip data preparation if those arrays and their matching fingerprint already exist.

```bash
python -m src.download_data --train-val-only
python -m src.prepare_data --train-val-only
python -m analysis.baselines
python -m analysis.reliability
python -m pytest -q tests/test_archived.py tests/test_reliability.py
```

The exporter reuses the shared baseline training functions and configuration.
It saves FP32 maps, weights and hashes under the ignored `handoff/baselines/`.
The original `runs/` directory is unchanged. The local CPU replay reproduced
persistence exactly. For both logistic models the full-validation AP differed
from the archived values by less than 0.00001. Keep the two runs distinct.

| Model | Threshold | Precision | Recall | F1 | False positive pixels |
|---|---:|---:|---:|---:|---:|
| Persistence | 0.5000 | 0.2469 | 0.1883 | 0.2136 | 20,984 |
| Pixelwise logistic | 0.5000 | 0.2826 | 0.0004 | 0.0007 | 33 |
| Pixelwise logistic | 0.1512 | 0.2763 | 0.1823 | 0.2197 | 17,449 |
| Logistic with 3×3 context | 0.5000 | 0.3165 | 0.0201 | 0.0378 | 1,585 |
| Logistic with 3×3 context | 0.0317 | 0.2417 | 0.2525 | 0.2470 | 28,956 |

The 3×3 model detected 8,493 additional fire pixels at the validation-selected
threshold and generated 27,371 additional false positive pixels. On pixels
observed as clear today, it detected only 2,373 of 29,504 next-day fires
(8.04% recall). Pixelwise logistic and persistence detected none of these
fires at their respective selected or fixed thresholds. A useful threshold
depends on the acceptable false alarm burden. Pixel counts do not measure incidents.

[Summary and intervals](../results/reliability/baseline/summary.csv) ·
[3×3 diagnostics](../results/reliability/baseline/logreg_nbr.png) ·
[Pixelwise diagnostics](../results/reliability/baseline/logreg.png) ·
[Protocol and hashes](../results/reliability/baseline/protocol.json)

### Protocol

1. Verify hashes of the raw validation inputs and labels against the Phase 6A
   manifest. Exclude unknown targets. New-fire evaluation additionally requires
   raw `PrevFireMask == 0`. Unknown previous fire is excluded from that subset.
2. Reuse the tile partition in [Sənan's trainer](https://github.com/KhamiyevSebuhi/ndws-wildfire-reliability/blob/dd5a523/src/train.py#L239-L246).
   The first 625 indices of the NumPy seed-2026 permutation form the assessment
   group. Select the maximum micro F1 threshold on the other 1,252 tiles
   using all observed targets and the shared metrics implementation. Keep tied
   scores together. Prefer the highest threshold in a tie. Persistence stays at 0.5.
3. Evaluate on the 625 assessment tiles at 0.5 and the selected threshold.
   A score equal to the threshold counts as an alert. Use the same threshold for
   all observed pixels and the new-fire subset. The shared convention for zero
   predicted positives sets precision and F1 to zero.
4. Compute positive-class ECE from 15 equal-width bins, left inclusive, with 1
   included in the last bin. Retain support and empty bins in `bins.csv`.
   Also report mean squared probability error (Brier), prevalence and AP.
   `curves.csv` samples thresholds for plotting. AP uses every distinct score.
   The precision–recall plot omits thresholds with no predictions.
5. Report 95% percentile intervals for F1 and recall using 1,000 whole-tile bootstrap
   resamples (seed 2026), conditional on the model and threshold. Tiles can share
   an incident. Checkpoints already used validation data, so these are internal
   diagnostics. This analysis makes no claim of independent test performance.

## 3. Applying the protocol to model exports

Keep the prediction archives private and outside Git. The following commands
accept the original Phase 6A ZIP and check its recorded SHA-256. Only the
25 validation score arrays are extracted. Each array is verified individually.

```powershell
python -m analysis.unpack "$HOME/Downloads/ndws_validation_v2_25runs.zip"
python -m analysis.reliability --source handoff --directory handoff/validation_v2
```

Those arrays are float16. Rounding can move scores across a threshold or
create ties. Treat the resulting thresholds as diagnostics. Keep the 18 runs
with three seeds separate from the seven single-seed experiments. Retain all
seeds when summarizing a replicated configuration.

For sequential FP32 validation exports, place each file at
`handoff/fp32/<run_id>/val_pred.npy` and specify the available IDs. The
loader supports the 25 Phase 6A IDs and Sənan’s seed-42 auxiliary count model.

```bash
python -m analysis.reliability --source replay --directory handoff/fp32 --runs unet_focal_distance_aux_count
```

The replay check compares full validation TP and FP at 0.5 and AP (absolute
tolerance 1e-8) to the source records. This is a consistency check. Confirm
checkpoint identity and row order with the producer before interpreting a replay.
Neither FP16 conversion nor recasting is a substitute for an original FP32 export.

## 4. Spatial overlap and reliability

[Validation report (PDF)](../report/reliability/validation_reliability.pdf) ·
[Interactive overview in Azerbaijani](../report/reliability/overview.html)

Open the HTML file in a local checkout to switch between the overall and
new-fire populations. To rebuild the standalone report, run
`tectonic validation_reliability.tex` from `report/reliability/` with
the study figures in place.

Use the train/validation arrays, baseline exports and verified archive from
sections 2 and 3. After unpacking, the following command reads the maps
directly. Generating individual handoff plots is optional.

```bash
python -m analysis.study
python -m pytest -q tests/test_study.py tests/test_strata.py tests/test_gallery.py
```

[Summary](../results/reliability/study/summary.csv) ·
[Strata](../results/reliability/study/strata.csv) ·
[Protocol](../results/reliability/study/protocol.json) ·
[Diagnostics](../results/reliability/study/diagnostics.png) ·
[Gallery](../results/reliability/study/gallery.png) ·
[Gallery counts](../results/reliability/study/gallery.csv)

### Spatial dependence

The unmodified permutation separates tile indices. To check for shared
content, search integer translations of the raw inputs. A match requires
an overlap of at least 2,048 pixels and exact equality in all 12 channels
throughout that rectangle. The anchor hash only proposes candidates.
The grouping does not use targets. We found 1,917 validation pairs, 882
crossing the partition. Of 625 assessment tiles, 320 were directly matched
and five more were linked indirectly. No train/validation pairs met this
criterion. Smaller overlaps, shared incidents and changed observations
can go undetected.

Keep all 625 assessment tiles. Remove all 463 selection tiles in components
that intersect assessment. The positive rate changes from 1.322% on the
original 1,252 selection tiles to 0.505% on the remaining 789, versus 1.459%
on assessment. Changes in performance therefore mix two effects, less
overlap and a different population for fitting.

### Reading the outputs

* In the summary, unprefixed decisions use the threshold fitted on 789
  tiles, `fixed_*` uses 0.5 and `initial_*` uses the original selection
  tiles. AP, ECE and Brier use raw scores on the same 625 assessment
  tiles. The `tiles` column counts tiles with eligible pixels. Two have
  no observed target. Each model uses one threshold for both populations.
* For the neural runs, fit a positive-slope affine transform of the logit,
  then apply the sigmoid. Clip input probabilities to [1e-6, 1-1e-6].
  Minimize observed-pixel log loss on the retained selection tiles.
  `scaled_*` measures probability quality only. The baselines are left
  unscaled. Protocol records contain coefficients, hashes and the 15-bin
  overall reliability diagrams for the three standard U-Net runs.
* Environmental groups use training terciles of tile medians. Ties go to
  the lower group. Missing groups are recorded in the protocol. Empty
  pixel subsets have no metric row. Spatial comparisons concern new-fire
  candidates only. Center denotes the central 32 by 32 pixels. Distance
  is Euclidean to the nearest observed current fire within the tile.
  Adjacent includes diagonals. The middle band extends through five pixels.
  Intersections such as `location/outside/over_5px` are exploratory.
* The 95% percentile intervals resample 472 connected components with
  replacement 1,000 times (seed 2026), at a fixed threshold. They exclude
  draws with no positives and condition on the trained models. Components
  can still share events. The gallery ranks the 431 tiles with at least
  ten observed fire pixels by tile F1 for seed 42, breaking ties by index.

### Results on the 625 assessment tiles

| Model | Overall F1 | New-fire recall | Raw ECE | Scaled ECE |
|---|---:|---:|---:|---:|
| Logistic, 3×3 context | 0.2466 | 7.96% | 0.00416 | — |
| Standard U-Net, mean of seeds 42–44 | 0.3402 | 22.45% | 0.06956 | 0.00543 |
| U-Net, unweighted BCE, seed 42 only | 0.3503 | 23.62% | 0.00422 | 0.00517 |

Recalibration increased ECE in the unweighted BCE run. Check calibration
on held data for each loss before choosing a transformation.

At the screened thresholds, mean new-fire recall for standard U-Net was
30.44% in the center and 4.63% outside. Among the 4,725 positive outer
pixels more than five pixels from current fire, the three seeds detected
3, 4 and 0. Within the same distance band the center had 9,686 positives
and mean recall of 20.88%. These are associations at specific thresholds.
An equal-alert-budget comparison on independent events would help
separate ranking errors from the effects of threshold selection.

As a sensitivity check for these three runs, randomly partition the 472
assessment components into five folds. For each fold, remove only its
linked components from the original selection tiles. No assessment tile
enters any fit. The five fits use 1,136–1,180 tiles each. Pool held-fold
decisions before averaging across seeds. Overall F1 is 0.3556 and new-fire
recall is 31.72%. Each fold uses its own threshold. See `sensitivity` in
the protocol for the separate fits. All these results remain internal
validation diagnostics because checkpoints already used validation scores.

## 5. Reproduce the integrated results

To read the report or open the HTML overview, no environment or downloads
are required. To reproduce the additional tables, use the repository root
and the environment in section 2. The pinned companion commit must exist
locally for the archive audit. A shallow or single-branch clone may need
`git fetch origin dd5a5231d6b96cb6ecabc78063a98a794ac84c9d` first.
The audit reads JSON and text directly from Git without switching branches.

```bash
python -m analysis.evaluation
python -m pytest -q tests/test_budget.py tests/test_evaluation.py
```

For a full calculation with the local inputs from sections 2 and 3, run
the following in order. The final command also checks the documented
FP16 minus FP32 AP for each export against the measured difference.

```bash
python -m analysis.study
python -m analysis.budget
python -m analysis.spatial
python -m analysis.evaluation --verify-maps
```

Build the paper with `tectonic report.tex` from `report/`. The source
uses the IEEEtran conference class, shared dataset statistics, model
tables and bibliographies. The shorter report in `report/reliability/`
documents the earlier validation-only experiment. The integrated report
covers the subsequent checks below.

### Matched windows and spatial calibration

[Paired measurements and fitted parameters](../results/reliability/study/spatial.json)
use at most one pair of assessment views per component. Select the largest
number of locations switching between central and outer zones, omitting
the one-pixel rim of both tiles. Resolve ties by scan order before checking
labels. Verify label agreement and retain only observed targets with
previous mask zero. Resample 88 pairs jointly across seeds and views.
The 95% interval for the mean recall difference is 12.90–30.15 percentage
points. Local context is aligned, though the surrounding window changes.

The spatial transform uses the original 789 selection tiles for all fits.
Fit one curve for current fire and six for previously clear pixels
(two positions by three distance bands). Unknown current observations,
no prior fire in the window and unsupported groups use the global fit.
Mean Brier score is 0.011930 versus 0.011954 for global scaling. The
screened threshold results from section 4 continue to use raw scores.

### Same number of alerts

The [budget table](../results/reliability/study/budget.csv) ranks all
observed assessment pixels, with the unallocated fraction divided equally
among ties. The 1% and 2% budgets use no positive labels for ranking.
The exploratory reserve in `spatial.json` retains the same total and assigns
at least 10% of that total to distant outer candidates. The pooled rule is
unchanged if it already meets the floor. At 2%, mean U-Net detections in
this group increase from 6.3 to 137.3, while overall F1 changes from
0.3568 to 0.3390. The floor is illustrative. The pooled rule remains the
reference comparison.

### Archive audit

[Benchmark records](../results/reliability/study/benchmark.json) identify
the source revision. The paired validation comparison verifies the 625
indices, AP-new checkpoint selection and ranking counts for six runs.
It uses 1% of clear-today candidates only, unlike the pooled budgets.
The environmental comparisons replace inputs at inference with training
means. The historical test rows use independent cuts for overall and
new-fire populations. We check their confusion counts, derived metrics
and seed means. The archived test scores do not evaluate the new
calibration or reserve policies. An optional original seed-42 auxiliary
FP32 map can be checked via the replay command in section 3.

## 6. Refresh a validation comparison after a new training run

Run `python -m analysis.refresh` in a normal Git clone containing the
[Phase 10 revision](https://github.com/KhamiyevSebuhi/ndws-wildfire-reliability/tree/c6fa044d4660092b56239b1f1305e8533cc1ec9c).
This reproduces the [archive comparison](../results/reliability/phase10.json)
from the published CSVs in that commit. An older clone may need
`git fetch origin main` first. The command needs no private predictions.
The revision is pinned so new results cannot change this study silently.

For 1,877 NDWS validation tiles, compare six matched U-Net seeds after
6,552 updates. T0 trained on NDWS alone. T1 and T2 used the earlier and
expanded FireComp pretraining sets before NDWS fine-tuning, respectively.

| Validation metric | T0 | T1 | T2 | T2 better than T0 |
|---|---:|---:|---:|---:|
| Overall AP | .29866 | .30576 | .30946 | 6/6 |
| New-fire AP | .24856 | .25721 | .26074 | 6/6 |
| Recall at 1% | .28623 | .28785 | .29022 | 5/6 |
| F1 at 0.5 | .34561 | .34723 | .34915 | 4/6 |
| Brier (lower is better) | .012964 | .012907 | .012878 | 4/6 |

The AP gain was more consistent than the reduction in probability error.
A separate, exploratory comparison adds expanded SegFormer to the same
three-member ensemble. AP increased from .32934 to .33290 while raw
Brier worsened from .012458 to .013029 and F1 at 0.5 fell from .34234
to .32325. Neither ranking nor Brier alone establishes calibration.
The archived spatial slice covered three T2 seeds. Section 7 checks
the new FP32 maps separately, including the four-model ensemble. All these comparisons reuse validation data.

### Original FP32 maps

Keep new handoff archives outside Git. Confirm the producer's run ID,
checkpoint and row order against the NDWS validation arrays. With the data
from sections 2–4, run for example:

```bash
python -m analysis.refresh --run trio_A1 --prediction handoff/trio_A1.npy --out handoff/review/trio_A1
```

Use the exact name from Phase 10 `transfer.csv` or group from `ensembles.csv`.
For a new model add `--reference handoff/reference.json`. Provide JSON keys
`run_id`, `threshold` (0.5), `tp`, `fp`, `ap` and optionally `new_ap` from the
producer's full validation evaluation at full precision. Supply an unused
output directory for each revision. Expected shape is (1877, 64, 64) with
an optional singleton channel after the first axis. Check these are original
probabilities before thresholding. Counts and AP are consistency checks,
not proof of sample order.

The command verifies the archived split fingerprints, fits a threshold
and calibration on the same 789 tiles, and computes overall and new-fire
metrics, calibration bins, spatial and environmental slices, and 1% and 2%
alert budgets on 625 separate tiles. It writes `validation.json` and
`diagnostics.png`. Review the comparison before revising the paper. If
validation inputs, labels or ordering change, establish a new shared
protocol and repeat the comparison for every included model.

## 7. Compare the two released ensembles

[Validation evidence](../results/reliability/comparison.json) ·
[Calibration figure](../results/reliability/comparison.png) ·
[FP32 comparisons](../results/reliability/fp32.csv)

### Offline pixel replay

From the repository root, use Python 3.11.9, NumPy 2.4.6 and SciPy 1.17.1.
Install the two libraries once with `python -m pip install numpy==2.4.6 scipy==1.17.1`.
No network, GPU, Git history, local handoff or raw dataset is needed during replay.

```bash
python -m analysis.reproduce
```

The input file `analysis/validation.npz` (49.6 MiB) contains both original
FP32 probability maps for all 1,877 validation tiles, the previous and next
fire masks, 1,917 exact matches between translated tiles, three reference
thresholds from the U-Net release and per-tile wind, elevation and NDVI
medians for train and validation. The medians and matches are derived from
the original inputs. The application uses no training labels or test data.

The replay verifies the bundle and both original prediction hashes. It
rebuilds the connected groups, removes 463 overlapping tiles from the fit
set, computes the training terciles and selects 88 matched evaluation pairs.
It refits both thresholds and calibration curves on 789 tiles. The three
release thresholds apply only to the independent check of earlier metrics.
It then recomputes the 625-tile comparison, including 1,000 grouped bootstrap
draws, spatial errors and the two alert budgets. It checks every field in
`results/reliability/comparison.json` (1,368 numbers). Counts must match
exactly and floating-point values must agree within 1e-8 absolute error.
The archive stores inputs only. No report files are rewritten.

The source is [Huot et al., Next Day Wildfire Spread](https://www.kaggle.com/datasets/fantineh/next-day-wildfire-spread)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). We extracted
validation masks and computed matches and tile medians from the supplied
grids. The project ensembles supplied the predictions. See below for
the original model release and four-model export.

### Optional checks

For a quick aggregate check with NumPy, use `python -m analysis.comparison`.
It checks confusion counts, calibration bins, alert totals and paired Brier
differences and prints the recorded AP and threshold results. To regenerate
the figure add `--plot results/reliability/comparison.png` with Matplotlib
installed. This path audits aggregates without using the replay bundle.

The comparison pins the [NDWS v1 package](https://github.com/KhamiyevSebuhi/ndws-wildfire-reliability/tree/f3de413b80ebcbc4db676b1a05ac6cb8aa04cce5/models/NDWS_Sanan_v1)
and the four-model probability mean from section 6. Ensure the clone contains
the pinned commits. The narrow fetch for the proximity ensemble is
`git fetch origin feat/sanan-unet`. The reader checks the package hashes
and reads only data blobs. It never imports the remote training code.

To cross-check the bundled inputs against their sources, prepare the NDWS
data as in section 2. Put the original four-model FP32 mean in `handoff/trio_A1.npy` (SHA-256
`1f7359cd5681ae0fee4559209fdf18786931940d074e2099fe551ce8bd11610e`).
From the repository root with the analysis dependencies installed, run

```bash
python -m analysis.reproduce --check-originals handoff/trio_A1.npy
```

This also verifies all arrays against the original maps, recomputed tile
matches and medians before scoring. To rebuild the input archive in a
separate directory from those same sources, run this in Python. Different
compression libraries may change the archive hash. Compare decoded arrays
with the check above and keep the tracked file intact.

```python
from pathlib import Path
import numpy as np
from analysis.comparison import original_inputs

inputs, _ = original_inputs(Path("handoff/trio_A1.npy"))
with Path("handoff/validation.npz").open("xb") as output:
    np.savez_compressed(output, **inputs)
```

To regenerate the original comparison and plot from the source arrays, run

```bash
python -m analysis.comparison --ensemble handoff/trio_A1.npy --plot results/reliability/comparison.png
```

The comparison reads the tracked four-model receipt and FP32 table for
consistency checks. To regenerate that table from the original 17-map ZIP,
run `python -m analysis.fp32 handoff/validation.zip` after placing the
complete package at that path. Its SHA-256 is pinned in the reader.
The per-run archive requires AP, new-fire AP, recall at 1% and F1. The
ensemble and FP32 records also require precision and recall. Missing,
non-finite or out-of-range values fail validation. Manifest and CSV values
must agree exactly. Recomputed scores use an absolute tolerance of 1e-8.
The process reads arrays in memory, reconstructs the four-member mean
exactly, and evaluates a three-member control. The CSV therefore has
18 rows. Private data and weights stay outside Git.

### What changes between comparisons?

- The archived FP32 full-validation comparison uses the Phase 7 ranking
  rule for recall at 1%. It floors the alert count to 75,003 for 7,500,385
  observed targets and divides any remaining slots equally among pixels
  tied at the cutoff. This makes recall independent of file order.
- The release check reconstructs all six sets of metrics with the original
  three region-specific thresholds. Its top 1% ranks each region separately
  with seeded tie handling. Full-validation scores include the fitting set.
- For common assessment, we fit one cutoff and one increasing calibration
  function per ensemble on 789 screened tiles. All area-specific decisions
  reuse the same raw cutoff within a model. Budgets rank all observed pixels
  together and share boundary ties. Each calibrated Brier interval resamples
  472 connected groups in pairs, holding the fitted parameters fixed.
- The two model releases used validation during development. The 625 tiles
  are an internal assessment, never an independent test. Pixel counts
  describe satellite detections and can share the same underlying fire.

| Same 625 tiles | Proximity U-Net ensemble | Four-model ensemble |
|---|---:|---:|
| AP overall | .30840 | .32364 |
| AP on new detections | .26402 | .27689 |
| AP beyond five pixels | .20585 | .22459 |
| Recall beyond five pixels at the screened cut | 19.76% | 17.11% |
| Screened F1 | .35500 | .36508 |
| Brier before scaling | .021511 | .014038 |
| Brier after scaling | .011871 | .011760 |

The four-model ensemble ranked distant candidates better. The proximity
ensemble reached more distant positives at its screened cutoff. The
paired calibrated Brier difference was −.000111 (95% interval −.000252
to +.000030). The small point difference is uncertain.

Run `python -m unittest discover -s tests -p test_refresh.py` for the
lightweight checks. From `report/`, `tectonic report.tex` builds the paper.

## 8. Official test results

The [aggregate record](../results/reliability/official_test.json) covers 1,689 NDWS
test tiles. It combines the [16 checkpoints and four-model mean in PR #8](https://github.com/KhamiyevSebuhi/ndws-wildfire-reliability/tree/be5aeaa6bb5d00242356369a28288e465537c5c8/results/ferid_official_test)
with the [frozen proximity ensemble](https://github.com/KhamiyevSebuhi/ndws-wildfire-reliability/tree/f3de413b80ebcbc4db676b1a05ac6cb8aa04cce5/models/NDWS_Sanan_v1).
The team evaluated `trio_A1` first, then the 16 fixed checkpoints, then
`NDWS_v1`. Earlier benchmarks also used these test tiles. Treat subsequent
comparisons as descriptive. The analysis performs no fitting, threshold search
or model selection on test labels.

### Verify the published results

Run these commands from the repository root with Python 3.11+ and NumPy.
The regression tests also use SciPy and pytest.

```bash
python -m analysis.official_test
python -m pytest -q tests/test_official_test.py
```

The first command reads only aggregates. It checks the snapshot fingerprint,
population counts, nested regions, predictor identities and validation fits.
If `results/ferid_official_test/` exists, it also checks all four CSV tables
and `models.json`. Use `--public PATH` to require that check against a separate
copy of the PR #8 directory. The four CSVs contain 17 summaries, 68 model and
region combinations, 60 paired measurements and 10 transfer summaries.
Seed differences use unrounded values. The sample SD describes variation
across seeds evaluated on the same scenes.

### Read the 72 rows

```python
from analysis.official_test import load, metrics, summaries

record = load()
rows = metrics(record)
print(rows["NDWS_v1", "overall"]["screened_f1"])
print(summaries(rows)["trio_A1"]["recall_1pct"])
```

The record stores each population's support as [observed pixels, fire pixels].
The reader derives FN, TN, precision, recall, F1 and IoU from support, TP and FP.
Unknown next-day labels are excluded. The groups nest as follows.

| Group | Observed | Fire | Eligibility |
|---|---:|---:|---|
| overall | 6,727,699 | 84,331 | Known next-day label |
| new_fire | 6,589,342 | 60,758 | Also clear today |
| distant_new | 6,124,492 | 25,328 | Also more than five pixels from a visible fire in this tile |
| outer_distant_new | 4,748,336 | 7,324 | Also outside the central 32 × 32 pixels |

- `fixed` uses raw scores ≥ 0.5. `screened` uses each model's overall F1 cutoff
  from 789 validation tiles for all four groups. The validation coefficients
  come from [fp32.csv](../results/reliability/fp32.csv) and
  [comparison.json](../results/reliability/comparison.json).
- Brier and 15-bin ECE use raw probabilities and the frozen sigmoid transform.
  It clips scores to [0.000001, 0.999999] before applying the logit.
- AP groups tied raw scores. Overall Recall@1% allocates 67,276 alerts across
  observed pixels and shares ties uniformly. Subgroup cells are intentionally
  empty. The fractional reserve experiment in section 7 uses a different budget.
- `unet_release` preserves the original CPU FP32 result from seeds 43, 44 and 45.
  It uses region-specific benchmark cutoffs and ranks the top 1% within each
  region with seeded tie breaking. Use the shared rows for model comparisons.

### Optional replay with private data

Keep all original inputs under the ignored `handoff/` directory. The replay
verifies SHA-256 before reading the archives. It reads arrays in memory and
never runs archived code or model inference.

```text
handoff/
  official_test/
    metrics.zip          # 16 individual predictors and trio_A1
    trio_A1.zip          # original test_x.npy, test_y.npy and trio_A1.npy
  NDWS_Sanan_v1/
    manifest.json
    SHA256SUMS
    output/
      test_infer.npy
      test_infer.json
```

```bash
python -m analysis.official_test --replay
```

This recomputes both ensembles from the two saved FP32 probability maps,
checks the original proximity release metrics, then verifies the four source
tables and the published record. The 16 individual models have aggregate
evidence only. Their confusion counts and paired statistics can be checked,
but their pixel-level scores cannot be reconstructed from these tables.
Use `--handoff PATH` for another input root. To inspect a regenerated JSON,
add `--export PATH` with a new filename. The command refuses to overwrite files.

## 9. Model comparison and FireComp transfer

[Five vector figures](../results/reliability/model_comparison.pdf) ·
[Full-precision measurements](../results/reliability/model_comparison.json)

Run from the repository root. The comparison uses only frozen aggregate
records. It never loads test pixels or chooses a checkpoint.

```bash
python -m analysis.model_comparison
python -m analysis.model_comparison --check-pdf
python -m pytest -q tests/test_model_comparison.py
```

The first command verifies the inputs and reproduces the numbers. For the PDF
use the plotting dependencies in `analysis/requirements.txt`. The renderer
embeds subsets of Space Grotesk, Inter and IBM Plex Mono from `website/assets`.
To regenerate both files in a separate directory, run
`python -m analysis.model_comparison --write handoff/figures`.
If Poppler is installed, export the five pages to PNG with
`pdftoppm -png -scale-to 3840 handoff/figures/model_comparison.pdf handoff/figures/figure`.

### Reading the figures

1. **Final ensembles.** Compare AP within each of two tile sets. Positive
   gaps favor the four-model mean. Distant new-fire AP favored that model
   by 0.01875 on the 625 assessment tiles. Proximity U-Net led by 0.01106
   on the 1,689 test tiles. The direction changed across these samples.
2. **18 predictors.** Full validation includes all 1,877 tiles, including
   those used for selection. Each line connects the same predictor across
   splits. The four individual components follow the ensemble rows. The
   remaining 12 rows form six pairs. The three-member validation control
   has no official test result and is excluded.
3. **Test scatter.** Every point uses the same 6,727,699 observed pixels
   for overall AP and 6,589,342 previously clear pixels for new-fire AP.
   The zoom excludes only SegFormer-B0. It keeps all point positions exact.
4. **Matched FireComp runs.** T0 trains on NDWS alone. T2 first trains
   on FireComp, then fine-tunes on NDWS. Each pair shares a seed and a
   budget of 6,552 updates per run. Changes use unrounded T2 minus T0
   scores. Both panels span 0.03 AP units with different starting values.
5. **Seed sensitivity.** Each small circle represents one paired change.
   The diamond and line give the mean and one sample standard deviation on
   either side. Removing one pair at a time leaves a mean test AP gain between
   0.00413 and 0.00632. This checks dependence on any individual seed.
   These ranges and standard deviations do not give confidence intervals for
   future incidents. Test scenes were reused, so all comparisons are descriptive.

| Mean paired change | Full validation | Official test | Test increases |
|---|---:|---:|---:|
| Overall AP | +0.01080 | +0.00512 | 5/6 |
| New-fire AP | +0.01218 | +0.00729 | 5/6 |
| Recall at 1%, percentage points | +0.399 | +0.583 | 6/6 |

Test seed 202 is the exception for both AP measures. The means describe
the six individual runs under each training strategy. They do not measure
a new ensemble. The JSON retains recall as a fraction. Each list of
paired differences and leave-one-out means follows the recorded seed order.

## 10. Calibration and alert thresholds

[Seven vector figures](../results/reliability/calibration_study.pdf) ·
[Aggregate test diagnostics](../results/reliability/calibration_study.json)

A fire score serves two purposes. Calibration asks whether a score matches
the observed fire rate. A threshold decides which pixels trigger an alert.
The following checks keep these questions separate. The two ensembles use
the same 1,689 official test tiles. These are supplementary diagnostics on
a previously used split. We kept both predictors and every fitted parameter
fixed. No test labels were used to select an operating point.

### Reproduce and verify

From the repository root, use the packages in `analysis/requirements.txt`.

```bash
python -m analysis.calibration_study
python -m analysis.calibration_study --check-pdf
python -m pytest -q tests/test_calibration_study.py
```

These commands use the published aggregates. They check the two populations,
counts, model-specific cuts, AP, Brier, ECE, confidence intervals and chart
data. The PDF uses the same typefaces and rendering code as section 9.
To regenerate copies of the JSON and PDF, use
`python -m analysis.calibration_study --write handoff/figures`.
For separate high-resolution charts, Poppler can render all seven pages.

```bash
pdftoppm -png -scale-to 3840 results/reliability/calibration_study.pdf handoff/figures/calibration
```

For a full numerical replay from the original private score maps, run
`python -m analysis.calibration_study --replay`. It reads the verified
`official_test/trio_A1.zip` and `NDWS_Sanan_v1/output/test_infer.npy`
from the handoff directory in section 8. The ZIP supplies the matching
input maps, targets and four-model predictions. No retraining, model
inference or calibration fitting occurs. Use `--handoff PATH` to change
the private input directory. No prediction maps are written to the output.

### Probability calibration

We apply the increasing map `sigmoid(a * logit(p) + b)` after clipping
the original probability to [0.000001, 0.999999]. The slope, intercept
and overall F1 threshold for each model come from the same 789 screened
validation tiles. We retain full precision in the calculations.

| Model | Raw cutoff | Equivalent calibrated cutoff | Raw Brier | Calibrated Brier |
|---|---:|---:|---:|---:|
| Proximity U-Net | 0.40120 | 0.16792 | 0.019772 | 0.009587 |
| Four-model ensemble | 0.41156 | 0.18511 | 0.012267 | 0.009445 |

For each model, the replay checks that transforming the cutoff together
with the scores leaves every alert unchanged. A threshold of 0.50 on
calibrated scores would define a different policy.

Brier is mean squared probability error. ECE is the count-weighted mean
absolute difference between the average forecast and the observed rate
in each of 15 equal-width bins. Bins include the lower edge. The final
bin also includes 1. Empty bins have no estimated rate. More than 96% of
each model's calibrated scores fall in the first bin. Inspect the support
and the gaps in higher bins alongside ECE.

Figure 2 bins each score scale separately. Figure 3 instead holds the
pixels fixed within a raw-score band. For example, on 148,733 pixels
in the proximity model's [4/15, 5/15) band, the mean raw score was 29.74%,
the mean calibrated score was 5.34% and the measured fire rate was 6.83%.
The adjustment reduced the error in this band, with some underprediction remaining.

### From ranking to alerts

There are 6,727,699 observed targets and 84,331 fire pixels. The new-fire
subset requires an observed clear prior. It has 6,589,342 targets and
60,758 positives. We exclude unknown next-day labels in both populations.

- AP uses all distinct positive score levels and counts ties together.
  The precision-recall display uses the first attainable recall at or above
  each of 501 grid values. Each `pr` row gives [true positives, false positives].
- Each `sweep` row contains [raw cutoff, true positives, false positives].
  The full diagnostic grid runs from 0 to 1 in steps of 0.0025 and includes
  both validation cutoffs in their respective model records. The figure
  displays the 0.10 to 0.70 range. No test optimum is reported.
- Decisions use raw score ≥ cutoff. Both groups share the same overall
  cutoff within each model. At the validation cut, the four-model ensemble
  detected 12,005 more positive pixels and issued 36,187 more false alerts
  than at 0.50. Proximity U-Net gained 31,744 detections and 67,642 false
  alerts. These are pixel counts. An incident may appear in multiple tiles.

### Paired uncertainty

The input-only overlap screen connected 1,204 pairs with an exact translated
match across all 12 channels covering at least half a tile. This gave 1,090
connected components, including 773 isolated tiles. We drew 1,090 components
with replacement 10,000 times (seed 2026), applying the same draws to both
models and both policies. Each draw recomputes pooled ratios from summed
counts. The intervals use the 2.5th and 97.5th percentiles.

Both within-model Brier changes are below zero and both F1 changes above
zero throughout their overall intervals. The four-model minus proximity
intervals for calibrated Brier and thresholded F1 both include zero.
The data do not establish a clear winner on these measures. Intervals are
conditional on fixed models and the detected overlap. Other dependencies
between tiles and variation from retraining remain outside this calculation.

## 11. Spatial coverage on the official test

[Seven vector figures](../results/reliability/spatial_study.pdf) ·
[Aggregate counts and intervals](../results/reliability/spatial_study.json)

Where do alerts miss new fire pixels? We reuse the two prediction maps and
the raw cutoffs in section 10. Only pixels with a clear previous mask and
a known next-day label qualify. There are 60,758 positives among 6,589,342
eligible pixels. A new fire pixel can belong to a spreading fire. Counts
are pixel observations and can include repeated views of the same event.

### Reproduce and inspect

From the repository root, the first command needs only NumPy. It verifies
the spatial record against sections 8 and 10, including counts for the
nested distant groups, partitions, pooled alert mass and training cuts.

```bash
python -m analysis.spatial_study
python -m pytest -q tests/test_spatial_study.py
python -m analysis.spatial_study --check-pdf
python -m analysis.spatial_study --replay --check-pdf
```

Use the section 2 environment for the tests, PDF and full replay. Only
`--replay` reads private test inputs. It uses the same hash-checked files
as section 10 and the training medians in the verified validation bundle.
Use `--handoff PATH` for another input directory or `--write DIR` to export
the aggregate JSON and PDF. All models, thresholds, distance bands and
reserve fractions stay fixed. This is descriptive follow-up on a test
split already used by the project.

### Position and distance

| New fire pixels on test | Positives | Proximity hits | Recall | Four-model hits | Recall |
|---|---:|---:|---:|---:|---:|
| All | 60,758 | 20,468 | 33.69% | 21,140 | 34.79% |
| Central 32 × 32 square | 43,706 | 18,657 | 42.69% | 18,638 | 42.64% |
| Outside the square | 17,052 | 1,811 | 10.62% | 2,502 | 14.67% |
| Adjacent to observed fire | 16,876 | 9,916 | 58.76% | 11,098 | 65.76% |
| Beyond adjacent to 5 pixels | 18,554 | 4,737 | 25.53% | 5,649 | 30.45% |
| Beyond 5 pixels | 25,328 | 5,815 | 22.96% | 4,393 | 17.34% |
| Outside and beyond 5 pixels | 7,324 | 0 | 0.00% | 0 | 0.00% |

Position and distance partition the same population separately. The last
row intersects the two partitions. All distant hits were inside the square.
The outer distant region received zero proximity alerts and 67 four-model
alerts, all false. A zero count describes these observations at these cuts.
Even a bootstrap interval of [0, 0] cannot establish zero future recall.

- Figure 1 pools hits and positives before division in each 8 × 8 block of
  the 64 × 64 input. Rows and columns follow the stored array. The maps
  show relative tile positions. Figure 2 measures depth in two-pixel bands
  from the closest border, including the outer rim at depth zero.
- Figure 3 uses Euclidean distance to the closest observed fire within each
  tile. Diagonal neighbors count as adjacent. Pixels without an observed
  fire in the tile have their own group with no support in this test set.
- Figure 6 uses the same three training-defined groups as section 4. We
  take tile medians before grouping and keep ties in the lower group.
  Weather medians exclude missing observations. Each factor partitions the
  same positives. Environmental contrasts cannot identify causal effects.

For each supported group, `coverage` stores TP and FP. The function
`rates(row, model)` derives FN, TN, recall, precision and F1. It leaves
precision undefined for zero alerts and recall undefined for zero positives.
The 95% percentile intervals resample all 1,090 linked tile groups 10,000
times with seed 2026. Each draw uses the same groups for both models and
recomputes pooled metrics. `recall_gap_ci` uses four-model minus proximity
recall. Intervals describe individual comparisons without simultaneous
coverage or retraining uncertainty.

### Same locations in two views

Figures 4 and 5 apply the paired-window method in section 5. Input matching
requires exact equality across all 12 channels over at least half a tile.
Among 1,204 overlapping tile pairs we select at most one per linked group,
using the largest number of central-to-outer switches before reading labels.
We exclude the one-pixel rim in each view and check aligned labels.
The 292 selected pairs contain 151,424 eligible positions. Of these,
2,691 were positive across 98 pairs. Each positive contributes once in
each view. The paired subset has a different denominator from Figure 1.

| Ensemble | Both | Center only | Outer only | Neither | Center recall | Outer recall | Gap in points (95% interval) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Proximity U-Net | 319 | 869 | 11 | 1,492 | 44.15% | 12.26% | 31.88 [25.47, 39.46] |
| Four-model | 466 | 737 | 24 | 1,464 | 44.70% | 18.21% | 26.50 [20.08, 34.18] |

We compute center minus outer recall from unrounded counts. The paired
gap was 28.63 and 22.98 points on the 88 internal validation pairs,
respectively. The direction is the same on the official test. The
test gap for the four-model ensemble was 5.39 points smaller than for
proximity U-Net (four-model minus proximity, 95% interval −7.72 to −3.16
points). We resample 292 whole pairs 10,000 times, keeping both models
and both views together. The surrounding scene changes with position.
This comparison alone does not identify the source of the gap. The controls in
section 12 test it. Independence across events is not guaranteed.

### Equal alert capacity

Figure 7 replays the exploratory rule in section 5 on all 6,727,699 known
targets. A 1% or 2% allowance gives expected totals of 67,276.99 and
134,553.98 alerts. Boundary ties split the remaining allowance equally.
Section 8 uses 67,276 whole slots for the benchmark at 1%. Keep these
conventions distinct. The reserve assigns at least 10% of the same
allowance to the distant outer group without using next-day outcomes
for ranking. The same candidate mask applies to both models.

At 2%, the proximity ensemble gained 395 distant outer detections while
overall F1 fell from 0.41504 to 0.39711. The four-model ensemble went
from 6 to 587 distant outer detections and overall F1 fell from 0.41922
to 0.40282. Both also lost new-fire recall. The pooled rule remains the
reference. The test results do not set an operational alert policy.

## 12. Reproduce the official test paper

[IEEE paper](../report/report.pdf) · [TeX source](../report/report.tex) ·
[Generated rows](../report/reliability/test_results.tex) ·
[Result plots](../report/figures/test_diagnostics.pdf)

From the repository root, run `python -m analysis.paper` for the offline
calculation. It checks the records in sections 8–11, derives the main
results, rebuilds all 19 table bodies in memory and compares the rows
to the TeX source. It also checks the two architecture drawings by hash.
This is an aggregate check with NumPy and SciPy. The historical integration checker
in section 5 belongs to the earlier validation manuscript.

For full verification install the pinned analysis dependencies first.
The replay also needs the private files in section 10.

```bash
python -m analysis.paper --check-figures
python -m pytest -q tests/test_paper.py
python -m analysis.paper --replay --check-figures
```

The replay checks the two original official-test maps and the persistence
rule against their archived results. For the sixteen individual predictors
only aggregate test evidence is available. The replay does not train a
model or choose parameters. Use `--handoff PATH` to change the input root.
For a separate export of table rows and result plots, use
`python -m analysis.paper --write handoff/paper`. The four plot panels
are pages 1–4 in the figure PDF. The separate model diagrams use validation
tile 1370 only to illustrate the network and the averaging operation.

### Source and interpretation

- Tables I–II use the internal validation assessment. The old 25 runs and
  auxiliary ablation remain validation results.
- Tables III–VI compare the frozen predictors and matched
  seeds. The test persistence control is computed directly from the
  official masks. It predicts fire exactly when today's fire mask equals
  one, then drops unknown next-day labels as in the team baseline.
  The confusion counts in TN, FP, FN, TP order are 6,601,972, 41,396,
  61,328 and 23,003. For this binary score, AP equals precision times
  recall plus the positive fraction times one minus recall. New-fire AP
  equals the positive fraction because all eligible scores are zero.
- Tables XVI–XVIII and Figure 6 use the calibration and cutoff definitions in
  section 10. The paired differences keep both models in every draw.
- Tables VII–IX, Table XIX and Figure 3 use section 11. The paired sample contains
  2,691 positive locations, a subset of 60,758 new positives. The whole-slot
  ranking benchmark and fractional budget experiment have separate rules.
- Table X comes from `analysis.context_control`, Table XI from `analysis.padding_control`, and
  Figure 4 from both. Table XII comes from `analysis.shift_training` and Table XIII from
  `analysis.retraining_checks`. Figure 5 uses the last two records. Table XV comes from
  `analysis.offcenter`, `analysis.window_average` and `analysis.today_center`. The terrain clusters, the single networks on
  shifted windows and the AP intervals between the ensembles come from `analysis.dependence`. Its `--moved`, `--away` and
  `--share` update one part of the record each. Without `--run`, these modules only read the saved records. Table XIV comes from `analysis.segformer_training`, which repeats the three schemes and the checks with
  SegFormer-B0. `--train --part 0 2` and `--train --part 1 2` share one GPU, then run `--evaluate`. It needs the
  pinned `nvidia/mit-b0` file at the path and SHA-256 in `src/models/segformer.py`.
  `python -m analysis.shift_training --train` trains the nine networks on a GPU and
  `--evaluate` scores them. Weights go to the ignored `handoff/shift_training/`,
  and the saved record holds their hashes.
- The position-only row of Table III comes from `analysis.position_prior`, Table IV from
  `analysis.huot_comparison` and the terrain, cutoff and overlap numbers from `analysis.split_audit`.

### Weights for the position analyses

Without `--run` these modules only read their saved records. A new run needs these files.

| Files | Expected location |
|---|---|
| Processed NDWS arrays | `../ndws-wildfire-reliability/data/processed` |
| Proximity release (commit `f3de413`, `models/NDWS_Sanan_v1`) | `../ndws-wildfire-reliability/models/NDWS_Sanan_v1` |
| Four-model weights (GitHub release `trio-a1-weights`, unpacked) | `handoff/trio_A1_weights` |

Run the modules in this order. `offcenter` reads the networks of both training modules.

```bash
python -m analysis.position_prior --run
python -m analysis.huot_comparison --run
python -m analysis.split_audit --run
python -m analysis.context_control --run
python -m analysis.context_control --run --model trio_A1
python -m analysis.padding_control --run
python -m analysis.shift_training --train
python -m analysis.shift_training --evaluate
python -m analysis.retraining_checks --run
python -m analysis.segformer_training --train
python -m analysis.segformer_training --evaluate
python -m analysis.offcenter --train unet
python -m analysis.offcenter --train segformer
python -m analysis.offcenter --run
python -m analysis.window_average --run
python -m analysis.today_center --run
python -m analysis.dependence --run
```

One U-Net takes about 5 to 8 minutes and one SegFormer about 5 on a laptop RTX 4050.
`python -m analysis.context_control --run` covers proximity. Add `--model trio_A1` for the
four-model ensemble. Every run that uses this ensemble or a SegFormer also needs `transformers==4.57.3`,
which `analysis/requirements.txt` does not install. The retrained networks
were trained with Python 3.14 and PyTorch 2.13 on one CUDA GPU. A repeated training run may not match bit for bit.

For the manuscript, run `tectonic report.tex` in `report/` with IEEEtran
available. The standalone typesetting step uses the saved rows and plots.
Times New Roman was used for the checked PDF. Font substitutions can
change the pagination.

## IGARSS version

`report/igarss/hajiyev.tex` is the four-page conference version of the report. `igarss.py` draws its three figures and writes the rows of
both tables from the saved records. `tests/test_igarss.py` compares the text with the records and the PDF with the paper kit.

```bash
python -m analysis.igarss --write report/igarss
cd report/igarss && xelatex hajiyev && bibtex hajiyev && xelatex hajiyev && xelatex hajiyev
```

`--example` scores the two test tiles of its first figure again. It needs a GPU, the original data and the released weights.
