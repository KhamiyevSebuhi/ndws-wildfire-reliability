# H5 late weight averaging

Keep the archived fixed-band model. H5 lost AP within all three event folds versus the selected checkpoint from the same run. Increased distant hits after pooling folds did not replicate on additional 2023.

## Protocol

[Training](wsts_h5.py) uses the original fixed bands, 15% bottleneck dropout, weighted BCE, cosine schedule, seeds 42–47, 566 windows from 95 events, 680 updates. The 3 event folds use seed 48 and 448, 468 and 444 updates. Allow all four checks to complete. Use the original 2018 validation AP selection within 5% of minimum validation BCE. Compute an online uniform mean of parameters after every update in the final quarter (511–680 for full runs). Reset BatchNorm running statistics and refresh them with training inputs only, dropout off, weighting by batch size. Apply the same refresh to a selected checkpoint as a separate control. The test is a fixed late average, not full SWAD.

Only four snapshots existed per prior run. Rerunning with the same seeds did not give bitwise-identical selected weights in any run. The cause was not isolated. Treat the selected checkpoint from each new trajectory as the matched comparison. Archived AP was rechecked on each development cohort. All cohorts have previously been examined.

## AP-new beyond five pixels with no detection at that location during the preceding four days

Cells give three-map means evaluated for seeds 42–44 / 45–47.

| Cohort | Archived | Matched selected | Selected + BN | H5 + BN | Terminal |
|---|---:|---:|---:|---:|---:|
| 2023_remaining | 0.002774 / 0.002593 | 0.002434 / 0.002358 | 0.002204 / 0.002400 | 0.002437 / 0.002376 | 0.002533 / 0.002358 |
| validation | 0.071421 / 0.067578 | 0.074900 / 0.060720 | 0.076794 / 0.059952 | 0.073118 / 0.059966 | 0.074023 / 0.060720 |
| 2023_original | 0.022265 / 0.017977 | 0.019126 / 0.019255 | 0.019214 / 0.019034 | 0.018727 / 0.018452 | 0.019054 / 0.019255 |
| 2022 | 0.003918 / 0.003944 | 0.004100 / 0.003766 | 0.004177 / 0.003724 | 0.004122 / 0.003715 | 0.004147 / 0.003766 |
| 2016 | 0.018481 / 0.017960 | 0.018263 / 0.017344 | 0.018376 / 0.016909 | 0.018741 / 0.016708 | 0.018692 / 0.017344 |

Additional 2023 had 191 windows and 29,975 alerts. H5 and matched selection found the same number beyond 15 pixels in both groups (2 and 6 of 389). Paired 95% event bootstrap intervals for H5 minus matched AP, 2,000 resamples per triple, were [-0.0002347, 0.0004164] and [-2.57e-05, 7.21e-05].

## Event folds

| Method | Fold 1 | Fold 2 | Fold 3 | Mean | Pooled | Hits beyond 15 | Alerts beyond 15 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Archive | .033582 | .093665 | .014902 | .047383 | .032599 | 177 | 9549 |
| Selected | .036260 | .094874 | .011979 | .047704 | .029819 | 196 | 11876 |
| Selected + BN | .036614 | .089510 | .011984 | .046036 | .030282 | 244 | 11462 |
| H5 + BN | .032506 | .091467 | .011842 | .045272 | .030568 | 259 | 10971 |
| Terminal | .031498 | .094874 | .011882 | .046085 | .031446 | 227 | 10826 |

Pooling compares scores across separately fitted models. Its direction can differ from every within-fold change. Dropping the largest positive event gave .023254 selected, .025503 selected + BN, .024527 H5. Much of the distant gain also appears with BN refresh alone.

## Overfitting

Four of the six training trajectories triggered the late divergence screen. Train AP rose while validation AP fell for 43, 44, 45. Seed 47 had rising validation BCE despite falling train BCE. Two event folds flagged. These warnings refer to underlying runs. H5 is a final estimate without its own trajectory.

Across six individual seeds, selected train / validation AP averaged .068949 / .064257, compared with .069488 / .063357 after H5. Validation BCE rose from .140539 to .141797. H5 raised validation AP for 3 of 6 seeds. There is no consistent reduction in overfitting.

Run python -m docs.wsts_h5 then python -m docs.wsts_h5_eval with the original data and checkpoints. [Training](../runs/wsts_h5/training.json), [folds](../runs/wsts_h5/cv.json), [first group](../runs/wsts_h5/evaluation_0.json), [replication](../runs/wsts_h5/evaluation_1.json).
