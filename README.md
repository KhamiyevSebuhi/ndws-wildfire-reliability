# Beyond Accuracy: Reliability and Failure Analysis of Next-Day Wildfire Spread Prediction

Deep Learning final project (Track 2: Applied / domain research).
Team: Səbuhi, Sənan, Yaqub, Fərid.

**Research question:** how reliable are satellite-based wildfire spread models for real decisions, and under
which conditions (wind, terrain, vegetation) do they fail?

## Quick start

```bash
pip install -r requirements.txt        # Python >= 3.10; on the GPU server install the CUDA torch build (see requirements.txt)
python -m src.download_data            # ~2.2 GB zip from Kaggle, no login needed today (token only if Kaggle asks)
python -m src.reproduce                # (download) -> data -> tests -> EDA -> baselines -> all models
python -m src.reproduce --final-test   # + the one-time test-set evaluation (after the code freeze)
```

## Data

[Next Day Wildfire Spread](https://www.kaggle.com/datasets/fantineh/next-day-wildfire-spread)
(Huot et al., 2022, Google Research). 64×64 km tiles at 1 km resolution, 12 input channels, target = fire mask on the next day.
No labeling needed. The Kaggle archive holds 19 TFRecord files (train 15, eval 2, test 2); together with the
converted arrays, budget about 8 GB of disk. `python -m src.prepare_data` converts the TFRecords to `.npy` (no TensorFlow needed) and writes
`docs/data_notes.md` locally (not in git), which records the confirmed channel names, split sizes, the share of
unknown (-1) pixels, missing weather pixels and the split-overlap check.

Confirmed on the real data (2026-12-02): 18,545 tiles (train 14,979 / val 1,877 / test 1,689), no overlap between
splits, no NaNs, 1.10% fire among valid train pixels, 2.35% unknown labels. In ~0.3% of pixels all weather channels
are stored as 0 (e.g. 0 K temperature). These pixels are treated as missing: they are excluded from the statistics and
set to the train mean (0 after normalization).

| idx | channel | meaning | idx | channel | meaning |
|---|---|---|---|---|---|
| 0 | elevation | terrain height | 6 | pr | precipitation |
| 1 | th | wind direction | 7 | pdsi | drought index |
| 2 | vs | wind speed | 8 | NDVI | vegetation |
| 3 | tmmn | min temperature | 9 | population | population density |
| 4 | tmmx | max temperature | 10 | erc | energy release component |
| 5 | sph | humidity | 11 | PrevFireMask | fire today (binary input) |

Target `FireMask`: 1 fire, 0 no fire, **-1 unknown → excluded from loss and metrics** through the `valid` mask.
Normalization: clip each channel to its train 0.1–99.9 percentile, then standardize with the **train-only** mean/std.

## Team interfaces (frozen on day 2)

| Component | Contract | Owner |
|---|---|---|
| Dataloader | `get_dataloaders()` → batches `(x, y, valid)`: x `(B,12,64,64)`, y `(B,1,64,64)`, valid `(B,1,64,64)` bool | Səbuhi |
| Model | `model(x)` → logits `(B,1,64,64)` | Sənan, Fərid |
| Metrics | `compute_metrics(prob, y, valid, threshold)` → precision, recall, f1, iou, auc_pr | Səbuhi |
| Run outputs | `runs/<name>/`: `config.yaml`, `best.pt`, `val_pred.npy`, `test_pred.npy`, `metrics.json` | everyone |
| Training | `python -m src.train --config configs/<name>.yaml` | Sənan |

```python
from src.data import get_dataloaders
from src.metrics import compute_metrics

loaders = get_dataloaders(batch_size=64, num_workers=4, crop_size=32, seed=42)  # test only with include_test=True
for x, y, valid in loaders["train"]:
    logits = model(x)
    loss = (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * valid).sum() / valid.sum()

m = compute_metrics(torch.sigmoid(logits), y, valid, threshold=0.5)
```

Channel indices and the ablation groups (wind, temperature and humidity, NDVI, terrain, previous fire) are in
[`src/constants.py`](src/constants.py). Use those names and indices; don't hard-code them.

## Repository layout

```
src/            constants, download_data, tfrecord_io, prepare_data, data, metrics, baselines, eda, fake_data, reproduce
                (+ models/, train.py: Sənan; second models: Fərid; analysis/: Yaqub)
configs/        one YAML per experiment
tests/          pytest: metrics checked by hand, full pipeline on fake TFRecords
runs/           one folder per run (big .npy/.pt files are git-ignored)
results/        tables (markdown + csv)
report/         IEEE report: sections/, figures/, generated/ (numbers written by code)
```

## Baselines

* **Persistence:** tomorrow's fire = today's fire.
* **Logistic regression:** a linear model per pixel on the 12 normalized channels (`logreg`), and the same model
  with the 3×3 neighborhood mean of every channel added (`logreg_nbr`).

The decision threshold is picked on validation (max F1) and reused on test. Results go to `results/baselines_val.csv`.

| Model (validation) | Precision | Recall | F1 | IoU | AUC-PR |
|---|---|---|---|---|---|
| persistence | 0.261 | 0.187 | 0.218 | 0.122 | (binary, not comparable) |
| logreg | 0.292 | 0.179 | 0.222 | 0.125 | 0.091 |
| logreg_nbr | 0.251 | 0.248 | 0.250 | 0.143 | 0.103 |

## Rules

* The test set is evaluated **once**, after the code freeze (`--final-test`).
* Every result is compared with the baselines; seeds are fixed; configs are saved with every run.
* Branches `feat/<name>-<task>` with pull requests, reviewed crosswise (Səbuhi ↔ Sənan, Yaqub ↔ Fərid).
* `python -m pytest -q tests` must pass before merging.

## Developing without the real data

```bash
python -m src.fake_data --out data/raw_fake --tiles 64
python -m src.prepare_data --raw-dir data/raw_fake --out-dir data/processed_fake --notes data/processed_fake/notes.md
```
Then pass `data_dir="data/processed_fake"`. The fake values are random, so **never report them**.

## SegFormer-B0 (Ferid, phase 0–1)

`src.models.segformer.SegFormerB0` wraps the official Hugging Face
`SegformerForSemanticSegmentation`, initialized directly from `SegformerConfig`.
It does not download weights or use image processors. Install the pinned requirements
in a virtual environment; Transformers 4.57.3 is the only new direct dependency.

```python
import torch
from src.data import get_dataloaders
from src.models.segformer import SegFormerB0

torch.manual_seed(42)  # set before constructing the model
model = SegFormerB0()
loaders = get_dataloaders(crop_size=None, seed=42, include_test=False)
# logits = model(x)  # normalized (B,12,64,64) -> raw (B,1,64,64)
```

The architecture is canonical MiT-B0: four stages, widths `[32,64,160,256]`,
depths `[2,2,2,2]`, heads `[1,2,5,8]`, reduction ratios `[8,4,2,1]`, patch sizes
`[7,3,3,3]`, strides `[4,2,2,2]`, MLP ratios `[4,4,4,4]`, and decoder width 256.
The only architecture adaptations are 12 input channels (from `src/constants.py`)
and one output channel. Other Hugging Face B0 defaults remain unchanged, including
drop path 0.1, classifier dropout 0.1, GELU, and LayerNorm epsilon 1e-6.
The wrapper restores input resolution with bilinear interpolation and
`align_corners=False`, preserving gradients. Apply sigmoid externally.
See the [official configuration](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512/blob/main/config.json)
and [versioned implementation](https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/segformer).

Full 64×64 tiles are the primary experiment: use **`crop_size=None`** (YAML `null`
when a trainer schema exists). The canonical implementation also supports 32×32:
its first feature map is 8×8, sufficient for reduction ratio 8. Each input axis
must be at least 29; smaller inputs receive an actionable error. Tests cover the
29-pixel boundary, 32×32, and a non-square 65×61 input without architecture changes.
Recommend a matched full-resolution U-Net control even though 32×32 is supported.

### Shared training integration still required

At the audited commit `00ad41b`, there is no `src/train.py`, `src/losses.py`, model
factory, or neural training configuration schema. The documented training CLI is
not implemented. No replacement framework or speculative runnable YAML is added:
`src.reproduce` automatically dispatches every non-baseline YAML to the future trainer.
The baseline L-BFGS settings are not a neural-model training protocol.

When Senan supplies the framework:

1. Map architecture name `segformer_b0` to `SegFormerB0()` in the shared factory.
   Record random initialization, seed 42, full input resolution, and `crop_size: null`.
2. Pass the existing normalized `x` directly, with all channels in constants order.
   Compute shared loss externally from `(logits, y, valid)`; never pass labels to HF.
   Sanitize invalid targets before elementwise BCE and agree on an all-invalid
   batch policy. The README's earlier division by `valid.sum()` is undefined when
   that sum is zero. Tests use a local helper returning differentiable zero for this
   case; it is **not** the missing shared loss or a confirmed training policy.
3. Use the validation loader unchanged (`shuffle=False`, no cropping, no dropped
   samples). Concatenate sigmoid probabilities in iteration order, remove only the
   singleton channel axis, and save float16 `(N,64,64)` to `val_pred.npy`. Compute
   metrics in float32 before storage quantization, pooling the entire split rather
   than averaging batch F1/AP. AP is NaN if there are no valid positive labels.
4. Save `runs/<experiment>/config.yaml`, `best.pt`, `metrics.json`, and `val_pred.npy`.
   The wrapper supports ordinary `state_dict` serialization. Save the resolved
   model config, package versions, seeds, and agreed optimizer/schedule/budget too.
5. Agree on loss, optimizer, learning rate, batch size, epoch/compute budget, early
   stopping, and checkpoint selection before training. None is established here.

Existing normalization is train-only clipping/standardization, with previous fire
kept binary and missing weather mapped to normalized zero. No ImageNet normalization
is appropriate. Metrics are pooled valid-pixel precision, recall, F1, IoU and
average precision. New-fire-spread metrics and calibration need the shared team
evaluation pipeline; they are not implemented by this wrapper.

### Correctness and local timing

```bash
python -m pytest -q tests/test_segformer.py
python -m pytest -q tests
python -m src.benchmark_segformer --device cpu
# Only on a verified CUDA environment:
python -m src.benchmark_segformer --device cuda
```

All model tests use synthetic inputs; construction tests forbid network connections
and pretrained loading. The DataLoader integration uses temporary fake TFRecords
and converts train/validation only. Existing pipeline tests also exercise a temporary
synthetic test split; they do not access real test data. Checkpoints are temporary.
Seed equality is checked within one CPU runtime, not across devices or platforms.
The timing utility uses batch 2, FP32, two warmups and five measured iterations,
two CPU threads, eval/no-grad forward and train-mode forward+BCE+backward with gradient
clearing. CUDA timing synchronizes and reports peak allocated memory. It performs no
optimizer steps, includes no data-loading costs, and cannot estimate training duration.

Local verification on 2026-12-06: Windows 11 Pro, Ryzen 9 8940HX, Python 3.13.14,
PyTorch 2.15.0+cpu and Transformers 4.57.3 in ignored `.venv/`; `pip check` passed.
The pre-change suite passed 19 tests; the focused model suite passed 16 tests;
the final combined suite passed all 35 tests (no failures or skips).
CPU benchmark: 3,728,513 total/trainable parameters; median forward 13.153 ms
(range 13.083–13.629), forward+BCE+backward 51.098 ms (50.900–53.308).
These are five local samples under the configuration above, not research results.
The machine reports an RTX 5060 Laptop GPU (8151 MiB, driver 596.13), but this
PyTorch build has no CUDA: GPU timings, GPU peak memory and CUDA BF16 were not verified.
No real dataset arrays were opened. During the audit, the existing aggregate
`results/eda_stats.json` was read, including its test-summary entries; no test
predictions, visualization, or model selection were performed.

### Controlled comparisons for later phases

The planned matrix is A: standard U-Net/random, B: B0/random, C: ResNet18 U-Net/random,
D: identical ResNet18 U-Net/ImageNet/full fine-tuning, E: identical pretrained model
with partially frozen encoder. Attention U-Net remains a fallback. C versus D most
directly tests initialization; A versus B tests architecture under a matched protocol.
Use identical official splits, normalization, resolution, losses and metric definitions;
fix seeds, validation-only selection and early-stopping rules; record optimizer,
learning-rate policy, parameter counts, elapsed time and memory. Equal epochs do not
establish equal compute budgets. No later-phase model or experiment is implemented here.

Do not run `src.reproduce`, `src.prepare_data`, or `src.eda` on real data for this phase:
the first can download/train and the latter two inspect every split, even without
`--final-test`. The existing report's 20 GB GPU/BF16 claim is not a verified description
of the local machine. Existing dataset counts and validation baseline scores are
reported artifacts, not independently reproduced by these synthetic checks.

## License / citation

Check the dataset license on the Kaggle page and cite: F. Huot et al., "Next Day Wildfire Spread: A Machine Learning
Dataset to Predict Wildfire Spreading From Remote-Sensing Data," *IEEE TGRS*, 2022.
