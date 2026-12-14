# Yaqub handoff for NDWS validation analysis

The lossless ZIP contains 15 official validation prediction arrays, resolved
YAMLs, full-precision official metrics, verification receipts, provenance,
a per-run CSV, and a manifest. The manifest lists model, seed, checkpoint
identity, array shape, dtype, validation order, and SHA-256 hashes. Paths
are repository-relative. Weights, datasets, test information and credentials
are excluded.

Transfer the ZIP through a team-approved channel. Compare its SHA-256 with
the sender's checksum before opening it. Extract to a fresh directory and
run `python verify_handoff.py` there. Verification uses Python 3.11 or
later and the standard library. Each array is `(1877,64,64)`, float16,
with index i corresponding to original validation tile i. The trainer
used a sequential validation loader without dropping samples.

## Reconstruct validation inputs locally

Reuse existing official NDWS v2 processed train and validation files if
they match the manifest. Otherwise, from the project checkout, prepare
the original train and validation records in fresh directories:

```powershell
$py = '.\.venv-gpu\Scripts\python.exe'
& $py -m src.download_data --train-val-only --keep-zip
& $py -m src.prepare_data --raw-dir data/raw --out-dir data/processed --train-val-only
```

Confirm dataset fingerprint
`22579572b1e1d013130e043df4fd092a015955307b317da7f580a6345b64bc9d`.
Compare the SHA-256 values under `validation_reconstruction_hashes` with
local `val_x.npy`, `val_y.npy` and `stats.json`. Preserve the original
validation index. Read the raw previous-fire channel before normalization:

```python
from src.constants import PREV_FIRE_IDX
from src.data import load_split, targets

raw_x, raw_y = load_split("val", "data/processed")
y, valid = targets(raw_y)
previous = raw_x[:, PREV_FIRE_IDX]
eligible_new_fire_pixels = (previous == 0) & valid
```

Retain unknown previous fire (-1) separately from observed absence of
fire. The existing validation spread evaluator reads `val_pred.npy` from
each run directory and takes validation labels and inputs from the prepared
dataset. Fetched refs exposed no Yaqub-owned analysis branch, so his
calibration interface remains unverified. Confirm it before writing an adapter.

## Precision, checkpoints and scope

`metrics.json` records float32 evaluation before serialization. The
portable arrays are float16, which can create score ties and round values
across thresholds. Receipts show separate metrics. Casting the arrays to
float32 in memory cannot recover the original scores.

If the receiver requires full-precision scores, regenerate validation
predictions from the AP-selected `best.pt` files using the same config,
fingerprint and sequential loader. Store the results under a separate
directory. The manifest inventories each best checkpoint and checksum.
Transfer only the selected best checkpoints separately if inference is
needed. Last checkpoints are for training continuation. Regeneration covers
28,155 tiles and 885 forward batches at batch size 32. The float32 payload
is 461,291,520 bytes (439.92 MiB), or 230,645,760 bytes more than the float16
payload, excluding NumPy headers and compression.

Use all families and seeds for validation diagnostics. Separate fitted
calibration and threshold selection from evaluation on independent examples.
Checkpoint selection already used this full validation split, so diagnostics
on it remain validation evidence. The real test split remains sealed.
