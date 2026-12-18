# How reliable are next-day fire probabilities?

[Integrated IEEE report](../report/report.pdf) ·
[Interactive results in Azerbaijani](../report/reliability/overview.html) ·
[Validation study](#4-spatial-overlap-and-reliability)

All new measurements use NDWS validation labels. Training inputs define the
environmental groups. The histogram and pixel-level analyses use different
bins and tile sets. Section 5 also audits previously published aggregate
benchmark scores. None of these commands opens test arrays or runs test inference.

To reproduce the main comparison on CPU, start with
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
