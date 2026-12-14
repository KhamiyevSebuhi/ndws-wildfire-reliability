# NDWS seed-42 matched comparison

These experiments use official NDWS v2 training and validation data with dataset
fingerprint `22579572b1e1d013130e043df4fd092a015955307b317da7f580a6345b64bc9d`.
Model selection uses validation AP. Secondary pixel metrics use threshold 0.5
on the trainer's float32 scores. The real test split remains sealed.

Each run uses batch 32, all 12 channels at 64×64, training-only normalization,
no crop or engineered features, seed 42, AdamW (learning rate 0.001, weight
decay 0.0001), no scheduler, and 30 epochs maximum with patience six. For a
valid pixel with unweighted binary cross entropy `b`, the trainer computes
`b × (1 − exp(−b))²`. There is no alpha or positive-class weight. The batch
reduction divides the masked loss sum by the count of valid pixels.

## Reproduction and provenance

The training entry point remains `python -m src.train --config <yaml>
--record-experiment`. Each run needs a new directory and a distinct identity.
The Phase 4 configurations live under [configs/phase4](../configs/phase4).
Run one model at a time. Keep the shared FP32 precision policy, device, and
runtime settings for matched experiments.

The new runs used Python 3.13.14, torch 2.11.0+cu128, torchvision 0.26.0+cu128,
CUDA 12.8, cuDNN 9.19.0, and an RTX 5060 Laptop GPU. AMP was disabled,
float32 matmul precision was `highest`, and cuDNN kept its TF32 allowance.
OMP and MKL were limited to two threads. Available host RAM at preflight
was 5.20 GiB out of 15.21 GiB, with 164.69 GiB disk free.

For the equivalent telemetry setup, point `PYTHONPATH` at
`tools/phase4` and set `NDWS_OFFICIAL_TELEMETRY=1` for the training process.
Use `TORCH_HOME=.torch-cache` (or its absolute path) for the verified official
ImageNet cache. Run `python -m tools.phase4.verify_run <run_dir> <yaml>` for
the verification pass after completion, with telemetry disabled. Convert
verified run metadata into [CSV](../results/phase4_seed42_comparison.csv)
and [JSON](../results/phase4_seed42_comparison.json) with
`python -m tools.phase4.compare`.

The tracked [timing observer](../tools/phase4/sitecustomize.py) is a copy
of the SegFormer observer. It wraps the shared trainer's loader, training,
validation and checkpoint calls and writes after each epoch checkpoint.
It does not perform model operations, draw random values, change precision,
or alter optimization. Timing includes Python wrapper overhead. Device
transfers and synchronization are included in the training loop. The
reported GPU peaks are cumulative allocator high-water marks. Differences
in Windows file cache, background load and GPU clocks can affect the
comparison. Host working sets can include mapped data pages.

The [initialization record](../results/phase4_seed42_initialization.json)
contains SHA-256 fingerprints for the cached official ImageNet checkpoint,
initial model states, ResNet tensor shapes and decoder/head groups. C/D/E
have identical decoder and head initialization. D/E start from identical
complete tensors. C/D differ in encoder initialization, including the
12-channel stem adaptation. E freezes `encoder.layer1` and `encoder.layer2`
and holds their BatchNorm statistics fixed. The adapted stem remains trainable.

## Limitations

The matched protocol tests complete model configurations under shared settings.
It does not establish a best loss, quantify architecture-specific tuning
headroom, or generalize to all CNNs and Transformers. A single seed gives
no estimate of seed-to-seed variance or statistical significance. Parameter
counts and compute differ, and validation early stopping changes realized
steps and exposure. ImageNet and multispectral weather/fire channels have a
domain mismatch. D versus C estimates the combined effect of ImageNet
initialization and its required input adaptation.

The validation positive rate is about 1.37% of valid pixels. AP measures
ranking, while the 0.5 metrics depend on score scale. Low fixed-threshold
recall warrants calibration and threshold analysis but does not measure
calibration error. Float16 serialization can introduce score ties and round
values across 0.5. Use the official float32 metrics when comparing the
trainer evaluations and keep any export-based metrics separate.

## Validation results

All five official runs finished and passed artifact verification. A, C, D and E
stopped after six epochs without a strict AP improvement. B reached the epoch cap.
AP determines the selected checkpoint. F1, IoU, precision and recall below are
from the same checkpoint at threshold 0.5 and float32 evaluation.

| ID and model | Best / completed | Updates | AP | F1 | IoU | Precision | Recall | TP / FP / FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A Standard U-Net | 13 / 19 | 8,892 | 0.31457 | 0.19720 | 0.10939 | 0.55050 | 0.12011 | 12,323 / 10,062 / 90,271 |
| B SegFormer-B0 scratch | 29 / 30 | 14,040 | 0.22054 | 0.00001949 | 0.00000975 | 1.00000 | 0.00000975 | 1 / 0 / 102,593 |
| C ResNet18 U-Net scratch | 6 / 12 | 5,616 | 0.29234 | 0.18994 | 0.10494 | 0.53844 | 0.11531 | 11,830 / 10,141 / 90,764 |
| D ResNet18 U-Net ImageNet full | 5 / 11 | 5,148 | 0.28765 | 0.13489 | 0.07233 | 0.56013 | 0.07668 | 7,867 / 6,178 / 94,727 |
| E ResNet18 U-Net ImageNet frozen | 4 / 10 | 4,680 | 0.28889 | 0.12680 | 0.06769 | 0.55828 | 0.07152 | 7,338 / 5,806 / 95,256 |

| ID | Total / trainable parameters | Wall s | Mean epoch s | Train / end-to-end tiles/s | GPU peak allocated / reserved MiB | Host peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| A | 7,765,633 / 7,765,633 | 321.86 | 16.68 | 1159.64 / 884.06 | 464.62 / 630.00 | 4.38 |
| B | 3,728,513 / 3,728,513 | 1027.71 | 33.23 | 515.31 / 437.17 | 238.57 / 288.00 | 4.64 |
| C | 12,505,249 / 12,505,249 | 284.66 | 23.10 | 798.47 / 631.31 | 285.95 / 318.00 | 4.32 |
| D | 12,505,249 / 12,505,249 | 281.40 | 24.95 | 735.02 / 585.42 | 285.95 / 318.00 | 4.36 |
| E | 12,505,249 / 11,831,713 | 208.61 | 20.18 | 934.71 / 717.91 | 280.80 / 312.00 | 4.38 |

### Architecture and transfer comparisons

- **A versus B.** U-Net has **+0.09403 AP (+42.64% relative to B)** and 4,037,120
  more parameters. A reached AP 0.27979 at epoch 1 and peaked at 13, while
  B started at 0.15835 and continued improving through epoch 29. A finished
  705.84 s sooner and its mean epoch was 16.55 s shorter. It used 226.06 MiB
  more allocated and 342 MiB more reserved GPU memory. This compares the two
  complete configurations and their validation stopping behavior.
- **D versus C.** Full ImageNet initialization with the adapted stem yielded
  **−0.00469 AP (−1.61%)**. D peaked at epoch 5 versus C at 6. D took
  1.85 s more per epoch on average and 3.27 s less in total with one fewer
  epoch. Allocated and reserved GPU peaks were equal. D's threshold-0.5 F1
  decreased by 0.05505 and recall fell from 0.11531 to 0.07668.
- **E versus D.** Freezing yielded **+0.00125 AP (+0.43%)** and moved the
  peak from epoch 5 to 4. Trainable parameters fell by 673,536 (5.39%).
  E took 72.79 s less overall, 4.77 s less per epoch, and used 5.15 MiB
  less allocated and 6 MiB less reserved GPU memory. E also ran one fewer
  epoch and had faster loader fetches, so total wall time includes more
  than the effect of freezing. E's F1 dropped from 0.13489 to 0.12680.
  Both selected and final E checkpoints preserved all 54 frozen parameter
  and BatchNorm tensors exactly, and saved AdamW state covers the 59
  trainable tensors only.

The CNN configurations reached earlier AP peaks, followed by lower final AP
despite falling training loss. This is consistent with validation-side
overfitting or run-to-run variation. One seed cannot distinguish those
effects reliably. A had the highest observed AP among these runs.

### Historical validation baselines

| ID | AP difference vs logistic regression + neighbors (0.1033) | F1 arithmetic difference vs logistic regression (0.2495) | F1 difference vs persistence (0.2175) |
|---|---:|---:|---:|
| A | +0.21127 | −0.05230 | −0.02030 |
| B | +0.11724 | −0.24948 | −0.21748 |
| C | +0.18904 | −0.05956 | −0.02756 |
| D | +0.18435 | −0.11461 | −0.08261 |
| E | +0.18559 | −0.12270 | −0.09070 |

Logistic regression's F1 uses its validation-selected threshold of 0.0317.
The neural F1 values and persistence use 0.5, so only the persistence F1
comparison is threshold-matched. The AP comparison uses the same valid-pixel
ranking metric. All five neural models ranked pixels above the logistic
regression AP baseline, and all five had worse F1 than persistence at 0.5.

## Yaqub handoff

Use the selected checkpoint and corresponding float16 `val_pred.npy` below.
Arrays have shape `(1877,64,64)` in original official validation order with
no shuffle or dropped samples. Each receipt verifies exact export replay
and records SHA-256 hashes and both precision variants of the metrics.

| ID | Best checkpoint | Probability array | Exported range | Verification |
|---|---|---|---:|---|
| A | [best.pt](../runs/phase4_unet_focal_fp32_seed42/best.pt) | [val_pred.npy](../runs/phase4_unet_focal_fp32_seed42/val_pred.npy) | 0.00000614–0.96436 | [receipt](../runs/phase4_unet_focal_fp32_seed42/verification.json) |
| B | [best.pt](../runs/phase4_segformer_focal_fp32_seed42/best.pt) | [val_pred.npy](../runs/phase4_segformer_focal_fp32_seed42/val_pred.npy) | 0.00269699–0.50146 | [receipt](../runs/phase4_segformer_focal_fp32_seed42/verification.json) |
| C | [best.pt](../runs/phase4_resnet18_unet_scratch_focal_fp32_seed42/best.pt) | [val_pred.npy](../runs/phase4_resnet18_unet_scratch_focal_fp32_seed42/val_pred.npy) | 0.00012201–0.71094 | [receipt](../runs/phase4_resnet18_unet_scratch_focal_fp32_seed42/verification.json) |
| D | [best.pt](../runs/phase4_resnet18_unet_pretrained_focal_fp32_seed42/best.pt) | [val_pred.npy](../runs/phase4_resnet18_unet_pretrained_focal_fp32_seed42/val_pred.npy) | 0.00000161–0.62256 | [receipt](../runs/phase4_resnet18_unet_pretrained_focal_fp32_seed42/verification.json) |
| E | [best.pt](../runs/phase4_resnet18_unet_frozen_focal_fp32_seed42/best.pt) | [val_pred.npy](../runs/phase4_resnet18_unet_frozen_focal_fp32_seed42/val_pred.npy) | 0–0.64941 | [receipt](../runs/phase4_resnet18_unet_frozen_focal_fp32_seed42/verification.json) |

The official float32 scores are in each run's `metrics.json` and the table
above. Float16 replay changed AP by −0.000127 to −0.000176 and changed F1 by
+0.000019 to +0.000368. B rounded a second true-positive pixel across 0.5.
Use all five models for calibration and threshold analysis, prioritizing B
for its single detected pixel and D/E for recall below 8%. A and C also
missed about 88% of positive pixels at 0.5. No calibration error was
measured, and no thresholds were optimized here.

## Multi-seed plan

Pre-register two additional paired seeds, for example 43 and 44, with this
protocol and validation AP as the primary metric. Run A/B first to
replicate the largest architecture contrast, then C/D/E to assess the
smaller transfer differences. Report individual runs, paired AP deltas,
dispersion, and realized updates. Based on seed-42 wall times, two more
A/B pairs would take about 45 minutes, and two C/D/E sets about 26 minutes.
The combined estimate is about 71 minutes of training on this GPU, plus
verification, with variation from early stopping and system load. These
runs have not been started.
