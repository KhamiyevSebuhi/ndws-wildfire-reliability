# H12 Distance-aware ranking

Primary AP-new includes valid new pixels over five pixels from current fire with no detection on the same pixel in the preceding four days. Archive is the retained reference. Standard uses H5 unaveraged BCE reruns. Hybrid replays H10 at weight 0.25. Distance uses the same fixed-band network and weighted BCE over all valid pixels, with 0.25 times the average pairwise ranking loss within populated distance bands (5,15] and (15,infinity). There are no cross-band comparisons. Split the sample caps of 128 positives and 4096 negatives equally across bands containing both classes. Use the full caps for one active band and BCE alone if neither is active.

Use 566 windows, 95 events, batch 8, 680 updates, dropout 0.15 and cosine decay. Select highest clean 2018 validation AP within 5% of minimum validation BCE. Check sensitivity to selecting on validation AP alone. A and B ensemble seeds 42-44 and 45-47 separately. Held events use three seed-48 fits with proportional budgets. These cohorts have been used for development.

## Additional 2023, means across groups

| Metric | archive | standard | hybrid | distance |
|---|---|---|---|---|
| ap | 0.0026834 | 0.0023960 | 0.0033219 | 0.0044435 |
| hits | 118.5 | 108.0 | 145.0 | 236.5 |
| false_alarms | 29856.5 | 29867.0 | 29830.0 | 29738.5 |
| far_alerts | 2671.5 | 2544.5 | 1079.5 | 3118.0 |
| far_hits | 4.5 | 4.0 | 11.0 | 47.5 |
| fixed_far_hits | 4.5 | 4.5 | 19.0 | 43.0 |
| far_ap | 0.0008940 | 0.0007513 | 0.0027940 | 0.0050048 |

## Held events, pooled AP and equal-fold macro AP

| Metric | archive | standard | hybrid | distance |
|---|---|---|---|---|
| macro | 0.0473828 | 0.0477045 | 0.0478958 | 0.0411635 |
| ap | 0.0325994 | 0.0298193 | 0.0434556 | 0.0355008 |
| hits | 3466.0 | 3492.0 | 3639.0 | 3429.0 |
| false_alarms | 83651.0 | 83625.0 | 83478.0 | 83688.0 |
| far_alerts | 9549.0 | 11876.0 | 4165.0 | 12952.0 |
| far_hits | 177.0 | 196.0 | 94.0 | 237.0 |
| fixed_far_hits | 177.0 | 155.0 | 216.0 | 225.0 |
| far_ap | 0.0034858 | 0.0033608 | 0.0056000 | 0.0052474 |

Additional 2023 includes 191 windows with 877 positives and 29,975 alerts. Far refers to over 15 pixels. Far hits use the overall top 1% budget. Fixed far hits hold distant alert count equal to archive within each group. Far AP ranks only distant pixels.

## AP by cohort with primary selection

| Cohort | Group | archive | standard | hybrid | distance |
|---|---|---|---|---|---|
| 2023_remaining | A | 0.0027736 | 0.0024338 | 0.0032306 | 0.0040717 |
| 2023_remaining | B | 0.0025932 | 0.0023582 | 0.0034131 | 0.0048153 |
| 2023_original | A | 0.0222648 | 0.0191264 | 0.0259448 | 0.0260005 |
| 2023_original | B | 0.0179772 | 0.0192555 | 0.0259478 | 0.0259103 |
| 2022 | A | 0.0039183 | 0.0040997 | 0.0038937 | 0.0044524 |
| 2022 | B | 0.0039442 | 0.0037661 | 0.0039852 | 0.0038315 |
| 2016 | A | 0.0184809 | 0.0182632 | 0.0193417 | 0.0184379 |
| 2016 | B | 0.0179601 | 0.0173437 | 0.0184746 | 0.0168993 |
| validation | A | 0.0714207 | 0.0749000 | 0.0403995 | 0.0555758 |
| validation | B | 0.0675776 | 0.0607198 | 0.0475452 | 0.0564206 |

## AP by cohort with AP-only selection

| Cohort | Group | standard | hybrid | distance |
|---|---|---|---|---|
| 2023_remaining | A | 0.0021725 | 0.0027294 | 0.0032968 |
| 2023_remaining | B | 0.0018013 | 0.0034163 | 0.0041386 |
| 2023_original | A | 0.0112218 | 0.0233431 | 0.0204677 |
| 2023_original | B | 0.0185375 | 0.0196341 | 0.0221685 |
| 2022 | A | 0.0032116 | 0.0034024 | 0.0039960 |
| 2022 | B | 0.0041885 | 0.0031451 | 0.0036287 |
| 2016 | A | 0.0158158 | 0.0181839 | 0.0175814 |
| 2016 | B | 0.0162825 | 0.0190315 | 0.0173010 |
| validation | A | 0.0997421 | 0.0498997 | 0.0604405 |
| validation | B | 0.0646475 | 0.0531130 | 0.0564075 |

## Additional 2023 paired AP differences, distance minus control, 95% intervals from 2000 event resamples

| Group | archive | standard | hybrid |
|---|---|---|---|
| A | +0.0003050 to +0.0022245 | +0.0005953 to +0.0027328 | -0.0000679 to +0.0016451 |
| B | +0.0006166 to +0.0041627 | +0.0008400 to +0.0044615 | +0.0000466 to +0.0030645 |

## Individual mean AP and late divergence

| Arm | AP flags (seeds) | Any /6 | AP folds /3 | Any folds /3 | Selected train | Selected val | Last train | Last val |
|---|---|---|---|---|---|---|---|---|
| standard | 43, 44, 45 | 4 | 2 | 2 | 0.068949 | 0.064257 | 0.069823 | 0.063847 |
| hybrid | 46 | 2 | 2 | 3 | 0.064653 | 0.045034 | 0.064957 | 0.044064 |
| distance | 42, 43, 45, 46, 47 | 5 | 1 | 1 | 0.059000 | 0.052295 | 0.063443 | 0.048381 |

AP flags indicate training AP rose while validation AP fell in the final interval. Any flag also includes falling training BCE with rising validation BCE. Four checks give limited resolution. Validation is used for selection.

## Active ranking bands over six full fits

| both | near | far | neither |
|---|---|---|---|
| 2857 | 1059 | 82 | 82 |

Run python -m docs.wsts_h12, python -m docs.wsts_h12_eval and python -m docs.wsts_h12_report with the saved controls. [Curves](../runs/wsts_h12/training.json) and [scores](../runs/wsts_h12/results/).

## Decision

Keep the archive and hybrid controls. Distance ranking is promising for distant detections. On additional 2023, mean AP rose 65.6% versus archive and 33.8% versus hybrid. Both event bootstrap intervals against archive exclude zero. Against hybrid the first interval contains zero. These estimates are conditional on reused events and ensembles.

Under the global budget, held-event distant hits rose from 94 hybrid to 237 distance while total hits fell from 3,639 to 3,429. At equal distant budget, the gain shrank to 216 versus 225. Equal-fold AP fell and both 2016 groups trailed archive. Five seeds showed late AP divergence. Keep validation-selected checkpoints. Test regularization on H12 before promotion and retain H13 block masking and H14 BlurPool.
