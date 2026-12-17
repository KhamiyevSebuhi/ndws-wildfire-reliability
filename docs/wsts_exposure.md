# Matched exposure for the WSTS fixed-band graph

Keep the 566-window reference. More events improved 2018 validation and mean held-event AP. Gains did not transfer consistently across years.

## Protocol

Primary AP-new covers pixels more than five pixels from current detections with no detection there in the preceding four days. Nested training pools contain 95, 113 and 132 events from 2019 and 2021. Batch 8 and 680, 804 and 960 updates give about 9.6 draws per window at the cap. Larger pools use more compute. All use cosine scheduling, 15% bottleneck dropout and no augmentation. Reuse the 566 and 798 controls. Average scores over seeds 42–44. Select by 2018 validation AP within 5% of minimum validation BCE. The 668 selections were 603, 804 and 804 updates. Both controls selected the cap for every seed.

| Cohort | 566 | 668 | 798 | 668 terminal diagnostic |
|---|---:|---:|---:|---:|
| Validation 2018 | .071421 | .076574 | .079085 | .074788 |
| Additional 2023 | .002774 | .002946 | .002935 | .003067 |
| Original 2023 | .022265 | .016809 | .014804 | .017502 |
| 2022 | .003918 | .004259 | .004028 | .004604 |
| 2016 | .018481 | .019389 | .017346 | .019469 |

In the 191 additional 2023 windows, 29,975 alerts (top 1%) found 113, 127 and 138 of 877 positives respectively, leaving 29,862, 29,848 and 29,837 false positives. Only 4, 5 and 9 of 389 positives beyond 15 pixels were found. Paired event bootstrap 95% intervals from 2,000 draws for the AP difference include zero for 668 minus 566 [-.000168, .000498] and 668 minus 798 [-.000464, .000376]. These are reused cohorts. Avoid selecting the terminal checkpoint on these outcomes.

## Common held events

Seed 48 only. Hold out the same events from the original 95 across all pools, keeping extra events in training. Scale each budget to its remaining windows. Reuse verified 566 out-of-fold predictions. Selection still uses 2018.

| AP-new | 566 | 668 | 798 |
|---|---:|---:|---:|
| Fold 0 | .033582 | .031711 | .040642 |
| Fold 1 | .093665 | .098112 | .090218 |
| Fold 2 | .014902 | .016472 | .020421 |
| Equal fold mean | .047383 | .048765 | .050427 |
| Pooled | .032599 | .045718 | .042718 |

Pooling ranks scores across different fitted models and changes the winner. Each expanded pool beats the reference on two folds.

## Overfitting

One seed per pool gained train AP while losing validation AP at the final check. Including falling train BCE with rising validation BCE flags 1/3, 2/3 and 3/3 seeds. This sensitive check cannot establish persistent overfitting. Earlier selection for seed 42 at 668 helped validation but reduced AP on all four external cohorts relative to the terminal ensemble. Neither expansion qualifies for promotion.

## Reproduction

With the existing WSTS data, fixed-band controls, expansion manifests and hybrid out-of-fold cache, run in order from the repository root.

    python -m docs.wsts_exposure
    python -m docs.wsts_exposure_eval

Local outputs include [training curves](../runs/wsts_exposure/training.json), [cohort metrics](../runs/wsts_exposure/evaluation.json) and [event folds](../runs/wsts_exposure/folds.json).
