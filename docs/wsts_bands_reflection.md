# Wind-corrected horizontal reflection on distance-band attention

Keep the unmodified band model as the reference. Retain reflection as a candidate for replication at a fixed alert budget. Its effect on ranking varies across cohorts.

## Matched design

Original 566 windows, seeds 42–44, 680 supervised steps each, cosine schedule, dropout 15%. Train-only horizontal reflection probability 25%. Flip all dates, input grids and labels together and invert column wind. The three runs matched V1 reflection counts exactly (1,336, 1,323 and 1,384 of 5,440 draws each). The existing validation rule selected 680/510/510. Recomputed the three cached control predictions and verified their AP values. No new holdout was used.

## Pooled AP-new beyond five pixels from current fire with no detection at that pixel in the preceding four days

| Cohort | V1 | V1 flip | Bands | Bands flip | Change vs bands | Top 1% hits, bands → flip |
|---|---:|---:|---:|---:|---:|---:|
| Validation 2018 | .069227 | .078628 | .071421 | .067235 | −5.86% | 311 → 299 |
| Additional 2023 | .002592 | .002787 | .002774 | .002755 | −0.66% | 113 → 144 |
| Original 2023 | .018368 | .015915 | .022265 | .018194 | −18.28% | 286 → 272 |
| 2022 | .004430 | .004526 | .003918 | .004996 | +27.51% | 129 → 142 |
| 2016 | .018240 | .018992 | .018481 | .019160 | +3.67% | 1035 → 969 |

On the additional 191 windows the paired event bootstrap 95% interval for AP change vs bands was [−.000315, +.000463] over 2,000 draws. The diagnostic does not adjust for repeated cohort reuse or model training uncertainty. At 29,975 alerts, precision increased from 0.377% to 0.480% and recall from 12.88% to 16.42% of 877 positives. The simple distance rule reached 174 hits and .002956 AP here. All-new AP increased from .209360 to .210205.

## Overfitting

From 510 to 680 the mean training far AP rose from .06801 to .06891 and validation declined from .06321 to .05875. Mean validation weighted BCE improved slightly from .13885 to .13820. Late divergence is a warning for the rare subset. The selected checkpoint ensemble AP above is computed after averaging score maps, separately from these per-step seed means.

Run python -m docs.wsts_bands_reflection with the original V1, reflection and band caches. [Training](../runs/wsts_bands_reflection/training.json) · [Evaluation](../runs/wsts_bands_reflection/evaluation.json)
