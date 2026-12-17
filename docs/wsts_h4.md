# H4 adaptive graph residual gate

Keep the fixed-band baseline. H4 improved AP slightly across the three event folds, primarily on fold 3. It failed to increase hits beyond 15 pixels on additional 2023 and lost pooled distant hits. Neither validation nor 2016 AP improved in either seed group.

## Method

[ResidualGate](../src/models/residual_gate.py) scales each aggregate graph message by twice the sigmoid of a linear function of its 16 destination features. All 17 coefficients start at zero, giving unit gain. The constant control learns only the bias. Both start from the same frozen graph, including fixed BatchNorm buffers verified in all 18 selected checkpoints. Each gets up to 168 extra AdamW updates, scaled to the remaining windows on folds. Select the highest 2018 validation AP within 5% of the best weighted BCE. No tuning on external cohorts. The unadapted model has no extra steps.

## Event folds

Each of 95 events (566 windows) scored once with the same seed 48 backbones. Unit gain reproduced cached scores exactly. The fixed half and zero rows change only inference. They do not represent independently trained networks.

| Gain | Fold 1 | Fold 2 | Fold 3 | Mean AP | Pooled AP | Top 1% hits | Hits beyond 15 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | .033582 | .093665 | .014902 | .047383 | .032599 | 3466 | 177 |
| Adaptive | .033585 | .093667 | .015075 | .047442 | .032844 | 3463 | 170 |
| Learned constant | .033589 | .093621 | .014900 | .047370 | .032599 | 3465 | 177 |
| Half | .033581 | .093676 | .015024 | .047427 | .032910 | 3468 | 171 |
| Zero | .033560 | .093680 | .015205 | .047481 | .033226 | 3472 | 166 |

Excluding the largest positive event, base and H4 AP were .025997 and .026194. Pooled AP beyond 15 decreased from .003486 to .003474. Alerts there decreased from 9549 to 9339 of 87117. Zero gain gave the highest pooled AP but the fewest distant hits. Do not remove the graph based on this diagnostic.

## AP-new on eligible pixels beyond five pixels with no detection there on the previous four days

Each cell shows seeds 42–44 / 45–47. These are reused development cohorts.

| Cohort | Base | Adaptive | Learned constant |
|---|---:|---:|---:|
| Validation | .071421 / .067578 | .071356 / .067485 | .071366 / .067640 |
| Additional 2023 | .002774 / .002593 | .002814 / .002606 | .002777 / .002595 |
| Original 2023 | .022265 / .017977 | .022789 / .018091 | .022288 / .017982 |
| 2022 | .003918 / .003944 | .003910 / .003951 | .003917 / .003944 |
| 2016 | .018481 / .017960 | .018402 / .017897 | .018478 / .017959 |

On additional 2023 (191 windows), 29,975 alerts found 113 to 116 and 124 to 125 positives. Beyond 15 pixels the hits stayed at 4 and 5 of 389. Paired 2,000 event bootstrap 95% intervals for H4 minus base AP were [-.00000660, .00006653] and [.00000548, .00002105]. Median adaptive gains by seed were 1.030, 1.018, 1.029, .909, 1.017, 1.093. Mean within-window spatial standard deviations ranged from .009 to .075. The gate varied by location but most gains stayed near one.

## Overfitting checks

Three of six adaptive fits flagged at the final interval. Seeds 42 and 45 had training BCE fall while validation BCE rose by .000007 and .000035, respectively. Both stopped at step 126. Seed 47 lost .000010 validation AP while train AP rose. Selected steps were 126, 168, 168, 126, 42, 126. One adaptive fold flagged. Three of six constant fits also flagged. Evidence of sustained overfitting is weak. Pooled terminal H4 AP was .032842 versus selected .032844. Lack of consistent distant gains drives the decision.

Run python -m docs.wsts_h4 followed by python -m docs.wsts_h4_eval using the saved fold and seed backbones. [Training](../runs/wsts_h4/training.json), [fold results](../runs/wsts_h4/cv.json), [first triple](../runs/wsts_h4/evaluation_0.json), [replication](../runs/wsts_h4/evaluation_1.json).
