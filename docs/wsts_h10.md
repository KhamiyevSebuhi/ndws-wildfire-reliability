# H10 Ranking objectives

Primary AP-new covers valid pixels beyond five pixels from current fire with no detection there during the previous four days. The archived fixed-band model is the retained reference. Standard is the matching unaveraged H5 rerun. Use the same 566 windows, 95 events, batch size 8, dropout 0.15, cosine schedule and 680 updates. Three held event folds use seed 48 with proportional budgets. A and B average scores within seeds 42-44 and 45-47 separately. These cohorts have been used for model development.

## Losses

Each ranking term compares positives and negatives across an entire batch within the primary mask. Sample up to 128 positives and 4096 negatives uniformly without replacement using a separate RNG. This changes the supervised pixel subset for pure ranking, so comparisons include the effect of focusing on distant pixels.

* Pair minimizes mean softplus of negative minus positive logits.
* Hybrid adds 0.25 times pair loss to the original weighted BCE over all valid pixels with positive weight 20.
* Smooth AP minimizes negative log mean soft precision at positive thresholds. Approximate ranks by sigmoid differences at temperature 0.5, count the query itself once and correct the negative count for relative sampling rates. This is a minibatch surrogate. The actual metric uses all eligible pixels and exact tied ranks.

A batch missing either class contributes zero ranking gradient. Hybrid retains BCE. All optimizer steps and schedules are preserved. Rank objectives are invariant to constant logit shifts and do not calibrate probabilities.

## Selection

The primary policy maximizes clean 2018 validation AP within 5% of minimum weighted validation BCE. As a sensitivity check, reselect by validation AP alone for all reruns. Archive remains fixed. Each comparison uses the same ensemble members. No external cohort sets checkpoint choice.

## Additional 2023 means over two groups, 191 windows and 877 positives

| Metric | archive | standard | pair | hybrid | smooth_ap |
|---|---|---|---|---|---|
| ap | 0.0026834 | 0.0023960 | 0.0037400 | 0.0033219 | 0.0033834 |
| hits | 118.5 | 108.0 | 166.0 | 145.0 | 160.0 |
| far_hits | 4.5 | 4.0 | 19.5 | 11.0 | 19.5 |
| false_alarms | 29856.5 | 29867.0 | 29809.0 | 29830.0 | 29815.0 |

Far hits beyond 15 pixels share the global top 1% budget of 29,975 alerts.

## AP by cohort with pooled selection

| Cohort | Group | archive | standard | pair | hybrid | smooth_ap |
|---|---|---|---|---|---|---|
| 2023_remaining | A | 0.0027736 | 0.0024338 | 0.0027426 | 0.0032306 | 0.0024554 |
| 2023_remaining | B | 0.0025932 | 0.0023582 | 0.0047374 | 0.0034131 | 0.0043113 |
| 2023_original | A | 0.0222648 | 0.0191264 | 0.0112515 | 0.0259448 | 0.0097684 |
| 2023_original | B | 0.0179772 | 0.0192555 | 0.0128724 | 0.0259478 | 0.0131016 |
| 2022 | A | 0.0039183 | 0.0040997 | 0.0028057 | 0.0038937 | 0.0032127 |
| 2022 | B | 0.0039442 | 0.0037661 | 0.0029236 | 0.0039852 | 0.0035940 |
| 2016 | A | 0.0184809 | 0.0182632 | 0.0152871 | 0.0193417 | 0.0162427 |
| 2016 | B | 0.0179601 | 0.0173437 | 0.0166142 | 0.0184746 | 0.0159516 |
| validation | A | 0.0714207 | 0.0749000 | 0.0319370 | 0.0403995 | 0.0467064 |
| validation | B | 0.0675776 | 0.0607198 | 0.0610678 | 0.0475452 | 0.0559960 |

## AP by cohort with ap_only selection

| Cohort | Group | standard | pair | hybrid | smooth_ap |
|---|---|---|---|---|---|
| 2023_remaining | A | 0.0021725 | 0.0031345 | 0.0027294 | 0.0036135 |
| 2023_remaining | B | 0.0018013 | 0.0045389 | 0.0034163 | 0.0041234 |
| 2023_original | A | 0.0112218 | 0.0213494 | 0.0233431 | 0.0123553 |
| 2023_original | B | 0.0185375 | 0.0133571 | 0.0196341 | 0.0173789 |
| 2022 | A | 0.0032116 | 0.0027625 | 0.0034024 | 0.0036237 |
| 2022 | B | 0.0041885 | 0.0029958 | 0.0031451 | 0.0030218 |
| 2016 | A | 0.0158158 | 0.0183532 | 0.0181839 | 0.0162522 |
| 2016 | B | 0.0162825 | 0.0167835 | 0.0190315 | 0.0160524 |
| validation | A | 0.0997421 | 0.0393745 | 0.0498997 | 0.0559241 |
| validation | B | 0.0646475 | 0.0647306 | 0.0531130 | 0.0618016 |

## Additional 2023 paired AP differences with primary selection, 95% intervals from 2000 event draws

| Group | Control | pair | hybrid | smooth_ap |
|---|---|---|---|---|
| A | archive | -0.0006076 to +0.0005925 | +0.0000961 to +0.0008289 | -0.0009006 to +0.0003046 |
| A | standard | -0.0002850 to +0.0010531 | +0.0002527 to +0.0014853 | -0.0005171 to +0.0007488 |
| B | archive | +0.0009266 to +0.0050425 | +0.0003321 to +0.0013183 | +0.0006465 to +0.0030307 |
| B | standard | +0.0011035 to +0.0053260 | +0.0005372 to +0.0015994 | +0.0008192 to +0.0033370 |

## Held events

| Policy | Metric | archive | standard | pair | hybrid | smooth_ap |
|---|---|---|---|---|---|---|
| pooled | ap | 0.032599 | 0.029819 | 0.018131 | 0.043456 | 0.030179 |
| pooled | macro | 0.047383 | 0.047704 | 0.021839 | 0.047896 | 0.032385 |
| pooled | hits | 3466 | 3492 | 2294 | 3639 | 3054 |
| pooled | far_hits | 177 | 196 | 63 | 94 | 14 |
| ap_only | ap | - | 0.024018 | 0.048546 | 0.040565 | 0.031635 |
| ap_only | macro | - | 0.044503 | 0.056031 | 0.042727 | 0.033503 |
| ap_only | hits | - | 3391 | 3619 | 3343 | 3122 |
| ap_only | far_hits | - | 97 | 127 | 49 | 15 |

Macro weights the folds equally. Pooled AP ranks scores from separately trained models together and is sensitive to score offsets.

## Individual mean AP and late divergence

| Arm | AP flags (seeds) | Any flag /6 | Folds /3 | Selected train | Selected val | Last train | Last val | Empty /4080 |
|---|---|---|---|---|---|---|---|---|
| standard | 43, 44, 45 | 4 | 2 | 0.068949 | 0.064257 | 0.069823 | 0.063847 | - |
| pair | 45 | 1 | 2 | 0.049518 | 0.050663 | 0.052944 | 0.045800 | 82 |
| hybrid | 46 | 2 | 3 | 0.064653 | 0.045034 | 0.064957 | 0.044064 | 82 |
| smooth_ap | 46 | 2 | 1 | 0.043622 | 0.040809 | 0.046476 | 0.044248 | 82 |

AP flags identify rising training AP with falling validation AP in the last interval. Any flag includes falling training BCE and rising validation BCE. BCE divergence alone is harder to interpret for pure ranking. Four checks provide limited resolution and validation is used for selection.

Run python -m docs.wsts_h10, python -m docs.wsts_h10_eval and python -m docs.wsts_h10_report with existing controls. [Training curves](../runs/wsts_h10/training.json) and [scores](../runs/wsts_h10/results/).

## Decision

Keep archive as the reference and advance hybrid to independent validation. On the additional 191 windows it improved mean AP by 23.8% relative to archive. Both groups show positive event bootstrap intervals. These intervals are conditional on previously examined data and fixed ensembles. Hybrid also won in both groups on original 2023 and 2016, split 2022 and lost on 2018 validation. Pair and Smooth AP results depended strongly on the seed group and selection rule. The highest additional 2023 mean alone is insufficient grounds to switch.

Hybrid flagged two of six seeds and all three held-fold fits. Two folds showed AP divergence and one flagged on BCE only. Its validation AP is substantially below training AP. The held-fold equal-weight gain over archive was only 0.000513. Do not infer that overfitting is resolved.

## Alert allocation diagnostic

Hybrid made 4,165 alerts beyond 15 pixels versus 9,549 archive under the same global budget, with 94 versus 177 hits. Ranking within that region improved from AP 0.003486 to 0.005600. Fixing the distant budget at 9,549 yielded 177 archive, 155 standard, 70 pair, 216 hybrid and 67 Smooth AP hits. This post-hoc diagnostic changes the alert allocation. It does not replace the global comparison. Reproduce with python -m docs.wsts_h10_far. Next evaluate a prespecified distant quota on separate events.
