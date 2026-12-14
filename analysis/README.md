# How reliable are next-day fire probabilities?

This analysis uses the NDWS validation split only. The two experiments answer
different questions. Their ECE values use different bins and tile sets.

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
