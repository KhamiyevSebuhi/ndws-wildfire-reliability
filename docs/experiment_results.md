# Wildfire spread experiments and results

The project evaluates next-day fire segmentation on NDWS and five-day fire history on WSTS/WSTS+. The WSTS+ distant-fire experiments use a fixed five-day U-Net with same-day wind as the reference. It was trained on 95 events and 566 windows from 2019 and 2021 for 680 optimizer steps per seed. The three seeds are 42, 43, and 44.

## NDWS benchmark

The test split contains 1,689 tiles. These are pooled pixel-level scores with unknown targets excluded. Each decision threshold maximizes F1 on validation and is frozen for test. AP-new further restricts evaluation to pixels known to have no fire today.

| Model | AP on all valid pixels | Precision | Recall | AP-new |
|---|---:|---:|---:|---:|
| Cross-attention with slope and wind, three-seed mean | 0.317547 | 0.299337 | 0.550782 | 0.235419 |
| Demo U-Net with distance and auxiliary fire count, seed 42 | 0.362328 | 0.290605 | 0.602317 | 0.274858 |
| Huot et al. convolutional autoencoder, published PR-AUC | 0.284 | 0.336 | 0.431 | — |

The demo's numerical gap to Huot et al. is +0.0783. Our code computes stepwise average precision. The paper's PR-AUC implementation and decision threshold may differ, so the published values provide context for the comparison. [Huot et al., Table II](https://arxiv.org/pdf/2112.02447#page=10)

## WSTS+ distant-fire benchmark

The primary metric pools valid pixels more than five pixels from today's observed fire where the same pixel had no observed fire in the preceding four days. The target is a next-day active-fire detection. The distance reference ranks pixels by proximity to today's nearest active fire.

| Test sample | Windows | U-Net primary AP-new | Nearest-fire primary AP-new |
|---|---:|---:|---:|
| 2016 | 164 | 0.014655 | 0.011363 |
| 2022 | 84 | 0.003158 | 0.001696 |
| 2023 original sample | 133 | 0.010346 | 0.003410 |
| 2023 additional events | 191 | 0.002369 | 0.002956 |

The additional 2023 sample excludes all 24 event IDs selected for the original sample. Of its 44 eligible events, 37 produced evaluation windows. The primary region contains 877 positive pixel observations. At a 1% alert budget within this region, the base model's mean precision was 0.385% and recall was 13.15%. These are repeated evaluations of the same development benchmark.

| Variant on the additional 2023 events | Primary AP-new |
|---|---:|
| Five-day U-Net reference | 0.002369 |
| Annual MODIS land cover only | 0.001895 |
| Terrain only | 0.001710 |
| Current-day NDVI and EVI2 | 0.001553 |
| Four-day NDVI and EVI2 endpoint differences | 0.001779 |
| Four adjacent daily differences | 0.001656 |
| Five daily values plus four adjacent differences | 0.001620 |
| Temporal attention over the five daily values | 0.002295 |
| Temporal attention over the values and daily differences | 0.001924 |

Temporal attention over the daily values was the strongest vegetation variant on this sample. The reference model is retained for the project's distant-fire metric.

## Published WSTS U-TAE

Gerard et al. reported 0.372 AP for their five-day vegetation U-TAE across their original WSTS cross-validation folds and over the next-day active-fire target. The authors' public repository provides the architecture and training configuration. We did not locate the original trained weights, so the same-window comparison on the project's distant-fire metric remains open. The public WSTS+ checkpoints correspond to the follow-up study's models. [Original paper](https://papers.neurips.cc/paper_files/paper/2023/file/ebd545176bdaa9cd5d45954947bd74b7-Paper-Datasets_and_Benchmarks.pdf) · [Original code](https://github.com/SebastianGer/WildfireSpreadTS) · [WSTS+ checkpoints](https://huggingface.co/saadlahrichi/WSTSPlus)

## Code and detailed results

Run `python -m docs.final_benchmark` from the repository root after preparing the datasets and the checkpoints listed in the script. The published summaries contain the measured results. Inference and retraining require local data and model weights.

- [Final benchmark metrics](../results/final_model_benchmark/summary.json)
- [NDWS experiments](ndws_experiments.md) and [factor attention experiments](ndws_factor_attention.md)
- [WSTS training-data, weather, terrain and vegetation experiments](wsts_learning_curve.md)
- [Decoder attention](decoder_attention_experiments.md) and [pooling experiments](pooling_experiments.md)
