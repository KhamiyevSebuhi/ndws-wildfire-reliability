# H11 Ranking loss weight

Primary AP-new covers valid pixels more than five pixels from the current detections with no detection there during the previous four days. All cohorts have been used in development. Archive is the retained fixed-band model. Standard is the matched H5 unaveraged rerun with zero ranking weight.

Weighted BCE with positive weight 20 on all valid pixels plus the indicated coefficient times mean softplus of negative minus positive logits in the primary mask. Use at most 128 positives and 4096 negatives per batch with the same sampling seeds. No pairs means BCE alone. Preserve 566 windows from 95 events, 680 updates, batch 8, dropout 0.15 and cosine decay. The 0.25 arm reuses the nine H10 hybrid checkpoints. Re-evaluation checks their AP and hits against both saved selection rules. The three other coefficients have nine new fits each.

Primary selection maximizes 2018 validation AP within 5% of minimum validation weighted BCE. A sensitivity analysis selects by validation AP alone. A and B average predictions within seeds 42-44 and 45-47 separately. Group means below average the two resulting metrics. Held event folds train separately with seed 48 and proportional budgets.

## Additional 191 windows in 2023, 877 positives

| Metric | archive | standard | 0.05 | 0.10 | 0.25 | 0.50 |
|---|---|---|---|---|---|---|
| ap | 0.0026834 | 0.0023960 | 0.0030604 | 0.0027242 | 0.0033219 | 0.0032108 |
| hits | 118.5 | 108.0 | 111.0 | 117.5 | 145.0 | 143.5 |
| false_alarms | 29856.5 | 29867.0 | 29864.0 | 29857.5 | 29830.0 | 29831.5 |
| far_alerts | 2671.5 | 2544.5 | 1724.0 | 1274.5 | 1079.5 | 982.5 |
| far_hits | 4.5 | 4.0 | 5.0 | 3.5 | 11.0 | 8.5 |
| fixed_far_hits | 4.5 | 4.5 | 8.0 | 6.0 | 19.0 | 20.0 |

Use 29,975 alerts across the primary region. Far hits are beyond 15 pixels within that budget. Fixed far hits instead use the archive distant alert count for each group separately.

## AP by cohort with primary selection

| Cohort | Group | archive | standard | 0.05 | 0.10 | 0.25 | 0.50 |
|---|---|---|---|---|---|---|---|
| 2023_remaining | A | 0.0027736 | 0.0024338 | 0.0030138 | 0.0026573 | 0.0032306 | 0.0034670 |
| 2023_remaining | B | 0.0025932 | 0.0023582 | 0.0031069 | 0.0027910 | 0.0034131 | 0.0029546 |
| 2023_original | A | 0.0222648 | 0.0191264 | 0.0207529 | 0.0188732 | 0.0259448 | 0.0243439 |
| 2023_original | B | 0.0179772 | 0.0192555 | 0.0250681 | 0.0240970 | 0.0259478 | 0.0178343 |
| 2022 | A | 0.0039183 | 0.0040997 | 0.0041744 | 0.0037348 | 0.0038937 | 0.0036112 |
| 2022 | B | 0.0039442 | 0.0037661 | 0.0039049 | 0.0039277 | 0.0039852 | 0.0034566 |
| 2016 | A | 0.0184809 | 0.0182632 | 0.0192862 | 0.0190611 | 0.0193417 | 0.0195482 |
| 2016 | B | 0.0179601 | 0.0173437 | 0.0190020 | 0.0185773 | 0.0184746 | 0.0173690 |
| validation | A | 0.0714207 | 0.0749000 | 0.0600442 | 0.0501995 | 0.0403995 | 0.0547121 |
| validation | B | 0.0675776 | 0.0607198 | 0.0581684 | 0.0472262 | 0.0475452 | 0.0449258 |

## AP by cohort with AP-only selection

| Cohort | Group | standard | 0.05 | 0.10 | 0.25 | 0.50 |
|---|---|---|---|---|---|---|
| 2023_remaining | A | 0.0021725 | 0.0023925 | 0.0025320 | 0.0027294 | 0.0031478 |
| 2023_remaining | B | 0.0018013 | 0.0028558 | 0.0033312 | 0.0034163 | 0.0030981 |
| 2023_original | A | 0.0112218 | 0.0172585 | 0.0166703 | 0.0233431 | 0.0211159 |
| 2023_original | B | 0.0185375 | 0.0222107 | 0.0200008 | 0.0196341 | 0.0165401 |
| 2022 | A | 0.0032116 | 0.0041499 | 0.0039715 | 0.0034024 | 0.0032520 |
| 2022 | B | 0.0041885 | 0.0035950 | 0.0030211 | 0.0031451 | 0.0029584 |
| 2016 | A | 0.0158158 | 0.0190144 | 0.0190402 | 0.0181839 | 0.0181922 |
| 2016 | B | 0.0162825 | 0.0178298 | 0.0195952 | 0.0190315 | 0.0169581 |
| validation | A | 0.0997421 | 0.0649431 | 0.0520951 | 0.0498997 | 0.0560747 |
| validation | B | 0.0646475 | 0.0683893 | 0.0494319 | 0.0531130 | 0.0490365 |

## Additional 2023 paired AP differences, 95% intervals from 2000 event resamples

| Group | Control | 0.05 | 0.10 | 0.25 | 0.50 |
|---|---|---|---|---|---|
| A | archive | -0.0000633 to +0.0009003 | -0.0005933 to +0.0003980 | +0.0000961 to +0.0008289 | +0.0001020 to +0.0012208 |
| A | standard | +0.0000522 to +0.0016534 | -0.0002864 to +0.0010070 | +0.0002527 to +0.0014853 | +0.0003154 to +0.0017919 |
| A | 0.25 | -0.0004716 to +0.0003891 | -0.0010920 to -0.0001119 | - | -0.0001104 to +0.0005106 |
| B | archive | +0.0000443 to +0.0010320 | -0.0001661 to +0.0005459 | +0.0003321 to +0.0013183 | -0.0000609 to +0.0010112 |
| B | standard | +0.0002923 to +0.0013823 | +0.0000981 to +0.0008828 | +0.0005372 to +0.0015994 | +0.0001563 to +0.0013277 |
| B | 0.25 | -0.0005752 to -0.0000404 | -0.0010171 to -0.0002198 | - | -0.0009006 to +0.0001599 |

Intervals condition on the ensembles and are unadjusted for multiple comparisons.

## Held events

| Policy | Metric | archive | standard | 0.05 | 0.10 | 0.25 | 0.50 |
|---|---|---|---|---|---|---|---|
| pooled | ap | 0.032599 | 0.029819 | 0.040051 | 0.039588 | 0.043456 | 0.038130 |
| pooled | macro | 0.047383 | 0.047704 | 0.049159 | 0.048358 | 0.047896 | 0.044208 |
| pooled | hits | 3466 | 3492 | 3478 | 3694 | 3639 | 3468 |
| pooled | far_hits | 177 | 196 | 64 | 52 | 94 | 88 |
| pooled | far_alerts | 9549 | 11876 | 5637 | 3113 | 4165 | 4251 |
| pooled | far_ap | 0.003486 | 0.003361 | 0.004320 | 0.004983 | 0.005600 | 0.004508 |
| pooled | fixed_far_hits | 177 | 155 | 145 | 206 | 216 | 161 |
| ap_only | ap | - | 0.024018 | 0.030281 | 0.048332 | 0.040565 | 0.028490 |
| ap_only | macro | - | 0.044503 | 0.040819 | 0.053876 | 0.042727 | 0.043506 |
| ap_only | hits | - | 3391 | 3257 | 3745 | 3343 | 3152 |
| ap_only | far_hits | - | 97 | 26 | 109 | 49 | 23 |
| ap_only | far_alerts | - | 9884 | 3725 | 5195 | 2133 | 2216 |
| ap_only | far_ap | - | 0.001476 | 0.001835 | 0.004933 | 0.004403 | 0.002551 |

Macro weights each fold equally. Pooled AP ranks predictions across folds and can depend on score offsets.

## Individual mean AP and late divergence

| Arm | AP flags (seeds) | Any flag /6 | Folds /3 | Selected train | Selected val | Last train | Last val |
|---|---|---|---|---|---|---|---|
| standard | 43, 44, 45 | 4 | 2 | 0.068949 | 0.064257 | 0.069823 | 0.063847 |
| 0.05 | 42, 43, 44, 45, 46 | 5 | 2 | 0.064189 | 0.059073 | 0.068315 | 0.056132 |
| 0.10 | 43, 44, 45, 46, 47 | 5 | 1 | 0.063275 | 0.049438 | 0.066840 | 0.047135 |
| 0.25 | 46 | 2 | 3 | 0.064653 | 0.045034 | 0.064957 | 0.044064 |
| 0.50 | 45, 46 | 2 | 1 | 0.058696 | 0.054023 | 0.060201 | 0.052443 |

AP flags identify rising training AP with falling validation AP in the last interval. Any flag includes falling training BCE and rising validation BCE. Four checks provide limited resolution. Validation was used to choose checkpoints.

Run python -m docs.wsts_h11, python -m docs.wsts_h11_eval and python -m docs.wsts_h11_report with existing controls. [Training curves](../runs/wsts_h11/training.json) and [scores](../runs/wsts_h11/results/).

## Decision

Keep the archive as the reference. Carry 0.25 into the next comparison. With primary selection it won on mean additional 2023 AP and hits, original 2023 AP and pooled held-event AP. Its additional 2023 gains over archive had positive paired intervals in both groups, but its differences from 0.50 included zero in both. Reusing the H10 arm is a consistency check, not independent replication.

The choice is sensitive to the cohort and selection procedure. Weight 0.05 won on equal-fold AP. Weight 0.10 won on equal-fold AP under AP-only selection. All four coefficients lost on 2018 validation. Weight 0.25 triggered warnings in all three fold runs and two of six full seeds. Weight 0.50 flagged fewer folds but lost on 2022 in both groups. No coefficient has established independent superiority.

For 0.25, global-budget hits beyond 15 pixels declined from 177 to 94 on held events. Holding distant alerts at 9,549 instead raised hits to 216. Test distance-aware ranking next with both budgets reported separately.
