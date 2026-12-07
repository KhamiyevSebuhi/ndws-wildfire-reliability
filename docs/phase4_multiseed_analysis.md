# NDWS controlled replication across seeds 42, 43 and 44

Validation average precision (AP) is primary. The remaining metrics use the
fixed 0.5 threshold on float32 validation probabilities. All results use
official NDWS v2 train and validation data with fingerprint
`22579572b1e1d013130e043df4fd092a015955307b317da7f580a6345b64bc9d`.
The real test split remains sealed.

The [preregistration](phase4_multiseed_preregistration.md) records the four
questions and sequential run order. The [seed-42 report](phase4_seed42_analysis.md)
describes the matched training protocol. Seeds 43 and 44 preserve the resolved
YAML settings except the seed and output path. The shared loss is unweighted
pixel BCE times `(1 − exp(−BCE))²`, reduced over valid pixels. Three runs per
model quantify sensitivity to initialization and data order under this
protocol. All share one dataset and validation split.

## Reproduction and fairness checks

The [replication tool](../tools/phase4/replicate.py) generates the next-seed
YAMLs from the verified seed-42 run configs and applies the preregistered
order. It uses the existing shared trainer and opens one GPU training process
at a time. It validates completed runs instead of duplicating them. The
[initialization and sampler record](../results/phase4_multiseed_initialization.json)
contains expected ordered hashes for all 30 epochs of each new seed.

The trainer gives the training sampler a private generator seeded with
`seed + epoch − 1`. Model construction draws from the global Torch stream.
Preflight inspected the actual DataLoader index iterator, including its
private seed draw, and checked the order after perturbing the global RNG.
The timing observer hashes the standardized sequence of the 14,976 indices
actually consumed by each completed epoch. The seed-42 monitor predates this
index observer, so the recorded sampler evidence for seed 42 is the shared
implementation rather than contemporaneous per-batch hashes.

The additive seed rule creates shifted reuse across seeds. All 29 comparable
preflight hashes for seed 43 epochs 2–30 equal seed 44 epochs 1–29, while
the same-numbered epochs differ across seeds. Model initialization is fresh,
but the data-order paths are not fully independent across seeds. This is
the seed-42 protocol and was preserved to keep the comparisons matched.

The ResNet architecture and feature shapes match across C/D/E. The
decoder/head initialization matches within each seed, and D/E share full
initial states within a seed. The pretrained encoder hash matches across
seeds. The scratch encoder and randomly initialized decoders can vary
with seed. The frozen scope remains `encoder.layer1` and `encoder.layer2`.
Checkpoint verification compares frozen parameters and BatchNorm buffers with
initialization and checks saved optimizer state against the trainable policy.

The runtime matches seed 42: RTX 5060 Laptop GPU, Python 3.13.14, PyTorch
2.11.0+cu128, torchvision 0.26.0+cu128, CUDA 12.8, cuDNN 9.19.0, AMP disabled,
float32 matmul precision `highest`, and the default cuDNN TF32 allowance.
The batch-index observer adds hashing overhead to loader time. Timings
include file cache, process load, device transfer and GPU clock variation.
These are measured run costs on this laptop, with differing realized
training budgets.

After all receipts are available, run
`python -m tools.phase4.analyze_multiseed` to verify checksums and regenerate
the tables and figures. It reads validation artifacts only.

## Interpretation limits

Three seeds are descriptive. Shared hyperparameters can favor one complete
configuration, and differences in parameter count and early stopping change
realized compute and exposure. Validation is used for checkpoint selection
and for this comparison, so these scores do not constitute independent final
evaluation. Comparisons of CNN and Transformer configurations here do not
establish a general architecture result.

The D−C contrast includes both ImageNet initialization and the required
RGB-to-12-channel adaptation. Heterogeneous weather, vegetation and fire input
channels differ from ImageNet RGB. The E−D contrast estimates the specified
freezing and BatchNorm policy under matched initialization. Small AP
differences may be dominated by seed variation. A stable AP direction across
three seeds is not an equivalence or significance test.

Pixel class imbalance makes recall an important complement to AP. Low recall
at 0.5 can coexist with better ranking and does not measure calibration error.
Exported float16 scores can tie or cross 0.5 when rounded. Keep export-based
metrics separate from the official float32 metrics.

## Results and preregistered questions

All 15 runs are complete. The ten new jobs followed the preregistered sequence
and consumed 76.15 minutes of trainer wall time, excluding verification.
The [per-run CSV](../results/phase4_multiseed_runs.csv) includes validation
confusion counts, update budgets, timing, memory, parameters, provenance, and
the artifact paths. The [summary CSV](../results/phase4_multiseed_summary.csv)
provides mean, sample standard deviation, median, minimum and maximum for
each numeric measure. Calculations use unrounded official metrics.

| Model | Mean AP | Sample SD | Median AP | AP range | Mean F1 at 0.5 | Mean recall at 0.5 |
|---|---:|---:|---:|---:|---:|---:|
| A Standard U-Net | 0.31232 | 0.00263 | 0.31294 | 0.30944–0.31457 | 0.17129 | 0.10190 |
| B SegFormer-B0 | 0.24078 | 0.01758 | 0.24963 | 0.22054–0.25217 | 0.03450 | 0.01827 |
| C ResNet scratch | 0.29821 | 0.00542 | 0.29925 | 0.29234–0.30303 | 0.17084 | 0.10149 |
| D ResNet ImageNet full | 0.28844 | 0.00357 | 0.28765 | 0.28534–0.29234 | 0.14387 | 0.08274 |
| E ResNet ImageNet frozen | 0.28695 | 0.00529 | 0.28890 | 0.28097–0.29100 | 0.14497 | 0.08386 |

| Paired AP contrast | Seed 42 | Seed 43 | Seed 44 | Mean | Sample SD | Range | Seeds favoring left / right |
|---|---:|---:|---:|---:|---:|---:|---:|
| A − B | +0.09403 | +0.06077 | +0.05980 | +0.07153 | 0.01949 | +0.05980 to +0.09403 | 3 / 0 |
| D − C | −0.00469 | −0.01069 | −0.01391 | −0.00976 | 0.00468 | −0.01391 to −0.00469 | 0 / 3 |
| E − D | +0.00125 | −0.00134 | −0.00437 | −0.00149 | 0.00281 | −0.00437 to +0.00125 | 1 / 2 |

- **H1.** A exceeded B in all three paired seeds. It used 7,765,633
  parameters against B's 3,728,513, trained faster per epoch in all three,
  and used more peak GPU memory. The AP gap narrowed in both replication
  seeds, so the larger seed-42 gap alone overstates the observed mean.
- **H2.** C exceeded D in all three seeds. Under this protocol, ImageNet
  initialization with the required adaptation did not improve AP. This
  result does not establish that pretraining is ineffective in general.
- **H3.** E reduced trainable parameters by 673,536, peak GPU allocation by
  5.15 MiB, and mean epoch time in all three pairs. Total wall time was lower
  in two seeds and higher by 25.7 seconds in seed 44, where E ran two more
  epochs. AP differences changed sign, and their sample SD exceeds the
  magnitude of the mean. The results support lower per-epoch cost and leave
  AP preservation unresolved.
- **H4.** All 15 AP values exceed the logistic regression with neighbors
  baseline of 0.1033. Every selected checkpoint had recall at or below
  0.12109 at threshold 0.5, and every neural F1 was below persistence's
  0.2175 at the same threshold. SegFormer's recall ranged from about 0.00001
  to 0.02981. Its seed-43 and seed-44 F1 improved over seed 42, but recall
  remained low. This supports the fixed-threshold concern.

The mean AP gains over the logistic regression baseline were A +0.20902,
B +0.13748, C +0.19491, D +0.18514 and E +0.18365. Its F1 of 0.2495 uses a
validation-selected 0.0317 threshold. The directly matched F1 comparison
at 0.5 is with persistence, with mean differences A −0.04621, B −0.18300,
C −0.04666, D −0.07363 and E −0.07253. Baseline seed uncertainty is unknown.

## Convergence and efficiency

| Model | Best epochs (42, 43, 44) | Completed epochs | Reached cap | Mean total s | Mean epoch s | Mean training / end-to-end tiles/s | Mean GPU allocated / reserved MiB |
|---|---|---|---:|---:|---:|---:|---:|
| A | 13, 9, 10 | 19, 15, 16 | 0/3 | 315.0 | 18.75 | 1025.9 / 792.9 | 464.6 / 630 |
| B | 29, 26, 30 | 30, 30, 30 | 3/3 | 1107.6 | 36.31 | 473.2 / 406.7 | 238.6 / 288 |
| C | 6, 8, 5 | 12, 14, 11 | 0/3 | 277.2 | 21.93 | 850.1 / 666.4 | 286.0 / 318 |
| D | 5, 10, 5 | 11, 16, 11 | 0/3 | 289.9 | 22.50 | 833.3 / 653.0 | 286.0 / 318 |
| E | 4, 6, 7 | 10, 12, 13 | 0/3 | 241.5 | 20.13 | 941.3 / 723.0 | 280.8 / 312 |

Each completed epoch had 468 optimizer updates. B used 14,040 each seed,
while the other runs used 4,680–8,892 and stopped by patience. All B peaks
were in the last five epochs, including one at the cap. This warrants a
separately preregistered longer-budget sensitivity study if the team needs
to distinguish slow convergence from architecture performance. It leaves
the current capped comparison intact.

Figures show individual validation observations. Error bars in the AP plot
are sample standard deviations, with no confidence-interval interpretation.
Convergence curves end at the last observed epoch, without forward filling.

- [AP by model and seed](../report/figures/phase4_multiseed/ap_observations.pdf)
- [Paired AP differences](../report/figures/phase4_multiseed/paired_ap.pdf)
- [Convergence curves](../report/figures/phase4_multiseed/convergence.pdf)
- [AP versus wall time](../report/figures/phase4_multiseed/ap_vs_time.pdf)
- [AP versus parameter count](../report/figures/phase4_multiseed/ap_vs_parameters.pdf)
- [Recall at threshold 0.5](../report/figures/phase4_multiseed/recall_at_05.pdf)

## Yaqub handoff

Use the per-run table below with the [per-run official float32 metrics](../results/phase4_multiseed_runs.csv).
All arrays are `float16` with shape `(1877,64,64)` in original sequential
validation order. The dataset fingerprint is at the top of this report.
Every receipt gives both metric precisions and checksums. All ten new
checkpoints reproduced the saved export exactly on validation replay.
Float16 exports moved AP by −0.000176 to −0.000096 and F1 by +0.000019 to
+0.000398 across these runs.

Apply a consistent calibration, threshold-selection and new-fire-spread
protocol across families. Use the same validity and prior-fire masking
rules and retain the per-seed grouping. Explicitly separate any calibration
or threshold fitting on validation from evaluation on independent examples.
This handoff neither fits calibration nor releases the real test split.

| Model | Seed | Best checkpoint | Validation probabilities | Verification |
|---|---:|---|---|---|
| A | 42 | [best.pt](../runs/phase4_unet_focal_fp32_seed42/best.pt) | [val_pred.npy](../runs/phase4_unet_focal_fp32_seed42/val_pred.npy) | [receipt](../runs/phase4_unet_focal_fp32_seed42/verification.json) |
| A | 43 | [best.pt](../runs/phase4_unet_focal_fp32_seed43/best.pt) | [val_pred.npy](../runs/phase4_unet_focal_fp32_seed43/val_pred.npy) | [receipt](../runs/phase4_unet_focal_fp32_seed43/verification.json) |
| A | 44 | [best.pt](../runs/phase4_unet_focal_fp32_seed44/best.pt) | [val_pred.npy](../runs/phase4_unet_focal_fp32_seed44/val_pred.npy) | [receipt](../runs/phase4_unet_focal_fp32_seed44/verification.json) |
| B | 42 | [best.pt](../runs/phase4_segformer_focal_fp32_seed42/best.pt) | [val_pred.npy](../runs/phase4_segformer_focal_fp32_seed42/val_pred.npy) | [receipt](../runs/phase4_segformer_focal_fp32_seed42/verification.json) |
| B | 43 | [best.pt](../runs/phase4_segformer_focal_fp32_seed43/best.pt) | [val_pred.npy](../runs/phase4_segformer_focal_fp32_seed43/val_pred.npy) | [receipt](../runs/phase4_segformer_focal_fp32_seed43/verification.json) |
| B | 44 | [best.pt](../runs/phase4_segformer_focal_fp32_seed44/best.pt) | [val_pred.npy](../runs/phase4_segformer_focal_fp32_seed44/val_pred.npy) | [receipt](../runs/phase4_segformer_focal_fp32_seed44/verification.json) |
| C | 42 | [best.pt](../runs/phase4_resnet18_unet_scratch_focal_fp32_seed42/best.pt) | [val_pred.npy](../runs/phase4_resnet18_unet_scratch_focal_fp32_seed42/val_pred.npy) | [receipt](../runs/phase4_resnet18_unet_scratch_focal_fp32_seed42/verification.json) |
| C | 43 | [best.pt](../runs/phase4_resnet18_unet_scratch_focal_fp32_seed43/best.pt) | [val_pred.npy](../runs/phase4_resnet18_unet_scratch_focal_fp32_seed43/val_pred.npy) | [receipt](../runs/phase4_resnet18_unet_scratch_focal_fp32_seed43/verification.json) |
| C | 44 | [best.pt](../runs/phase4_resnet18_unet_scratch_focal_fp32_seed44/best.pt) | [val_pred.npy](../runs/phase4_resnet18_unet_scratch_focal_fp32_seed44/val_pred.npy) | [receipt](../runs/phase4_resnet18_unet_scratch_focal_fp32_seed44/verification.json) |
| D | 42 | [best.pt](../runs/phase4_resnet18_unet_pretrained_focal_fp32_seed42/best.pt) | [val_pred.npy](../runs/phase4_resnet18_unet_pretrained_focal_fp32_seed42/val_pred.npy) | [receipt](../runs/phase4_resnet18_unet_pretrained_focal_fp32_seed42/verification.json) |
| D | 43 | [best.pt](../runs/phase4_resnet18_unet_pretrained_focal_fp32_seed43/best.pt) | [val_pred.npy](../runs/phase4_resnet18_unet_pretrained_focal_fp32_seed43/val_pred.npy) | [receipt](../runs/phase4_resnet18_unet_pretrained_focal_fp32_seed43/verification.json) |
| D | 44 | [best.pt](../runs/phase4_resnet18_unet_pretrained_focal_fp32_seed44/best.pt) | [val_pred.npy](../runs/phase4_resnet18_unet_pretrained_focal_fp32_seed44/val_pred.npy) | [receipt](../runs/phase4_resnet18_unet_pretrained_focal_fp32_seed44/verification.json) |
| E | 42 | [best.pt](../runs/phase4_resnet18_unet_frozen_focal_fp32_seed42/best.pt) | [val_pred.npy](../runs/phase4_resnet18_unet_frozen_focal_fp32_seed42/val_pred.npy) | [receipt](../runs/phase4_resnet18_unet_frozen_focal_fp32_seed42/verification.json) |
| E | 43 | [best.pt](../runs/phase4_resnet18_unet_frozen_focal_fp32_seed43/best.pt) | [val_pred.npy](../runs/phase4_resnet18_unet_frozen_focal_fp32_seed43/val_pred.npy) | [receipt](../runs/phase4_resnet18_unet_frozen_focal_fp32_seed43/verification.json) |
| E | 44 | [best.pt](../runs/phase4_resnet18_unet_frozen_focal_fp32_seed44/best.pt) | [val_pred.npy](../runs/phase4_resnet18_unet_frozen_focal_fp32_seed44/val_pred.npy) | [receipt](../runs/phase4_resnet18_unet_frozen_focal_fp32_seed44/verification.json) |

Recommend the calibration and new-fire-spread handoff next. Keep the test split
sealed and defer architecture or training-budget changes to a separately
registered study.
