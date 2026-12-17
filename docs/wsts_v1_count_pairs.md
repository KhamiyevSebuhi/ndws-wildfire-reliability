# Auxiliary far-pixel count loss on V1 and distance-band attention

Keep both original models for ranking. The auxiliary objective consistently reduced estimated count MAE, but both point estimates of AP on the additional 2023 cohort declined. Both paired intervals include zero.

## Protocol

Matched saved controls and new fits use 566 windows, seeds 42–44, 680 updates, dropout 15%, cosine scheduling, no SSL or augmentation. Each new model selected steps 680/510/680 using the original validation rule. V1 with count won 2018 validation. The additional 2022 holdout was unused.

The existing count_loss adds 0.01 times Smooth L1 between log1p predicted and observed counts per window. Predictions sum sigmoid(logit − log(20)) over valid pixels farther than 5 pixels from current fire with no fire detected there in the preceding four days. This offset adjusts for positive weighting but does not guarantee calibration. Estimate counts per seed before averaging. AP ranks the original ensemble scores. No additional prediction head was used.

## Far AP-new

| Cohort | V1 | V1 + count | Bands | Bands + count |
|---|---:|---:|---:|---:|
| Validation 2018 | .069227 | .072294 | .071421 | .067366 |
| Additional 2023 | .002592 | .002274 | .002774 | .002380 |
| Original 2023 | .018368 | .018356 | .022265 | .019278 |
| 2022 | .004430 | .004393 | .003918 | .004090 |
| 2016 | .018240 | .019443 | .018481 | .018777 |

On the 191 additional windows (877 positives) the paired 95% percentile intervals for AP change against each respective control were [−.000794, +.000350] and [−.000815, +.000010]. These use 2,000 paired event resamples and condition on the fitted ensembles. Repeated development comparisons limit inference.

| Model | Count MAE per window | Mean signed error | Hits in 29,975 alerts | False alerts |
|---|---:|---:|---:|---:|
| V1 | 35.10 | +33.26 | 102 | 29,873 |
| V1 + count | 33.37 | +31.25 | 114 | 29,861 |
| Bands | 34.14 | +32.26 | 113 | 29,862 |
| Bands + count | 32.57 | +30.41 | 106 | 29,869 |

Count MAE improved in all five cohorts for both architectures. False alerts at a fixed top 1% budget measure a single cutoff, while AP summarizes ranking across cutoffs. On 2022, hits fell from 133 to 113 and 129 to 113 respectively.

## Overfitting checks

Mean seed metrics from step 340 to 680, measured without the auxiliary penalty. V1 + count train far AP rose from .05972 to .07125 and validation from .06336 to .06443. Bands + count train rose from .05722 to .06996 and validation from .06005 to .06184. At 680, train / validation weighted BCE was .13780 / .13575 and .13783 / .13618. No sustained validation BCE deterioration, but training AP gains outpaced validation. The 2018 winner did not transfer reliably.

Run python -m docs.wsts_v1_count_pairs then python -m docs.wsts_v1_count_pairs_eval with the original V1 and band checkpoints. [Curves](../runs/wsts_v1_count_pairs/training.json) · [Metrics](../runs/wsts_v1_count_pairs/evaluation.json)
