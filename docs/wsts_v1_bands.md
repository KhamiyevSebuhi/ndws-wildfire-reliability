# Distance-band attention for V1

Keep this candidate for replication alongside the supervised control. On the additional 2023 cohort two of three seeds improved. The paired difference interval includes zero and performance fell in 2022.

## Design

Distances from each 8 × 8 destination cell center to the active-pixel centroid of each source cell are in input pixels. Select up to four nearest sources independently per band [0,5], (5,15], (15,infinity). Sum the usual gated messages per band, then mix the sums with learned attention conditioned on the destination and band sum. Empty bands receive zero weight. This changes both source selection and aggregation, so any gain cannot be attributed solely to attention.

The reference uses the cached three-seed V1 dropout recipe. Both use the same 566 windows, seeds 42–44, 680 supervised updates per seed, cosine schedule, 15% bottleneck dropout, no pretraining or augmentation. Checkpoints maximize validation far AP within 5% of minimum validation BCE. Reference steps were 680/510/510, candidate steps 680/680/680.

## AP-new for valid pixels over five pixels from current fire and unseen at that pixel in the previous four days

| Cohort | Reference | Bands | Relative delta | Top 1% hits, reference / bands |
|---|---:|---:|---:|---:|
| Validation 2018 | .069227 | .071421 | +3.17% | 312 / 311 |
| Additional 2023 | .002592 | .002774 | +7.01% | 102 / 113 |
| Original 2023 | .018368 | .022265 | +21.22% | 292 / 286 |
| 2022 | .004430 | .003918 | −11.56% | 133 / 129 |
| 2016 | .018240 | .018481 | +1.32% | 946 / 1035 |

On the 191 additional windows, top 1% recall rose from 11.63% to 12.88% (877 positives), precision from 0.340% to 0.377%, all-new AP from .207850 to .209360. The paired 95% percentile interval for the AP difference was [−.000006, +.000361] over 2,000 event resamples. This conditions on fitted ensembles and does not correct for repeated cohort reuse. Additional 2022 holdout unused.

Multiple bands were available for 14.48% of validation cells. With all three available, mean validation weights across seeds were approximately 36%, 33%, 31%. On additional 2023, cells with multiple available bands covered 204,031 of 2,997,507 eligible pixels and 436 of 877 positives. This is a spatial coverage count, not a causal attribution of discoveries.

## Training curves averaged across seeds

| Step | Train BCE | Validation BCE | Train far AP | Validation far AP |
|---|---:|---:|---:|---:|
| 170 | .23359 | .23922 | .04364 | .05745 |
| 340 | .15901 | .15690 | .05951 | .06882 |
| 510 | .14196 | .14102 | .06388 | .06208 |
| 680 | .13888 | .13791 | .06944 | .06749 |

Validation BCE continued to decrease and far AP largely recovered after the step 510 dip. No sustained loss divergence, though validation far AP finished slightly below step 340. Seed means differ from AP on averaged score maps.

Run python -m docs.wsts_v1_bands then python -m docs.wsts_v1_bands_coverage with existing caches and control checkpoints. [Training](../runs/wsts_v1_bands/training.json) · [Evaluation](../runs/wsts_v1_bands/evaluation.json) · [Coverage](../runs/wsts_v1_bands/coverage.json)
