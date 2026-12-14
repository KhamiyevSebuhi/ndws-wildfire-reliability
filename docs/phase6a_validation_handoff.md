# NDWS validation handoff, version 2

This local package covers the 25 completed Phase 4–5 validation runs. Each
run directory retains the resolved YAML, official metrics computed from
FP32 scores, provenance, and the original sigmoid probabilities. The
manifest gives exact hashes, checkpoint identifiers, prediction and metric
precision, and the originating verification records. It provides checkpoint
references for reproducibility. Checkpoints, upstream weights, and datasets
are excluded. Phase 5I is blocked and outside the completed inventory.

## Verify and align

1. Transfer the ZIP and the archive SHA-256 from the repository verification
   receipt through the team's approved channel. Check the archive hash.
   Extract into a new directory and run
   `python verify_handoff.py <extracted-directory>` with Python 3.11 or newer.
2. Use official NDWS v2 and the same train/validation-only conversion as the
   original runs. If the arrays already exist, compare their hashes to
   `manifest.json` first. With the official train/validation TFRecords in
   `data/raw`, run
   `python -m src.prepare_data --raw-dir data/raw --out-dir data/processed --train-val-only`
   from the project root with the project's preparation dependencies.
   Verify the fingerprint and SHA-256 of `val_x.npy`, `val_y.npy` and
   `stats.json` against the manifest. Keep the converter and official file
   ordering fixed. Do not reconstruct by sorting or shuffling individual tiles.
3. Prediction row i corresponds to processed validation row i. All 1,877
   rows appear once, in sequential order. Arrays are NumPy float16 with shape
   (1877, 64, 64). The observed-target mask is y != -1. The new-fire population
   intersects it with observed raw previous fire equal to zero. Obtain the
   channel index from `src/constants.py` and the previous-fire raster from the
   unnormalized input. Use `np.load(..., mmap_mode="r", allow_pickle=False)`.

## Score precision and release scope

Training-time validation metrics used float32 scores. Casting the archive
arrays back to float32 preserves the stored float16 grid and cannot restore the
lost score precision. Quantization can create ties or change decisions near
an operating threshold. The manifest gives the measured AP difference for each
run. The compact archive is suitable for alignment and initial diagnostics.
Use verified FP32 replay for exact threshold comparisons, calibration inputs
if required by the analysis, or other boundary-sensitive work. Replaying all
25 would require 1,475 sequential batch-32 validation iterations and roughly
733 MiB for the bare FP32 prediction payload if retained. Store any future FP32
export separately.

Freeze and record calibration-fitting and evaluation groups before analysis.
A threshold fitted on a validation subset is a fitted quantity.
Keep validation-fitted diagnostics distinct from independent evaluation.

This is a local internal noncommercial research handoff. NVIDIA SegFormer
terms restrict the licensed material and derivatives; pretrained weights,
fine-tuned checkpoints and model code are outside this prediction package.
The package contains model outputs and experiment records only. The team
should review terms before any external release, including any checkpoint
transfer. The archive was prepared locally and has not been sent.
