# H7 Missing observation training

Primary AP-new uses valid new pixels beyond five pixels from current detections with no detection at that pixel in the preceding four days. All comparisons use the original scoring region, labels and crop. Results use previously examined development cohorts.

Train the fixed-band model on 566 windows from 95 events for 680 updates with batches of eight, dropout 0.15 and the same cosine schedule. Select by clean 2018 validation AP within 5% of minimum weighted BCE. Archive is the retained baseline. Standard uses H5 unaveraged reruns. Each alternative attempts masking on 25% of training draws. Random removes each current detection with probability 0.25. Block hides a 32 by 32 area around a random detection, adjusted at the crop edge. Temporal clears one of four historical days. Recompute current proximity and clear hidden detection times. Missing observations have no separate indicator.

Each stress condition attempts masking on every window using identical draws across models. Severity differs. In the first additional 2023 block draw 101 of 191 windows lose all current detections. These simulations do not establish performance under real clouds. The primary cohort has 877 positive pixels. Average metrics over two three-seed ensembles and three mask draws per stress condition, one clean evaluation per ensemble. Hits use 29,975 alerts. Distant hits beyond 15 pixels share that budget.

## Additional 2023 ap

| Input | archive | standard | random | block | temporal |
|---|---|---|---|---|---|
| clean | 0.002683 | 0.002396 | 0.002471 | 0.003447 | 0.002323 |
| random | 0.003166 | 0.002785 | 0.002692 | 0.004156 | 0.002558 |
| block | 0.002719 | 0.002392 | 0.002352 | 0.003623 | 0.002130 |
| temporal | 0.002271 | 0.002121 | 0.002184 | 0.003054 | 0.002100 |

## Additional 2023 hits

| Input | archive | standard | random | block | temporal |
|---|---|---|---|---|---|
| clean | 118.5 | 108.0 | 102.0 | 155.0 | 112.0 |
| random | 155.8 | 158.5 | 128.5 | 209.2 | 131.7 |
| block | 170.3 | 162.2 | 152.2 | 218.8 | 146.2 |
| temporal | 103.2 | 93.2 | 97.3 | 145.2 | 103.5 |

## Additional 2023 far_hits

| Input | archive | standard | random | block | temporal |
|---|---|---|---|---|---|
| clean | 4.5 | 4.0 | 1.5 | 35.0 | 4.0 |
| random | 18.2 | 19.2 | 9.0 | 60.7 | 11.2 |
| block | 20.8 | 22.5 | 14.0 | 64.8 | 15.7 |
| temporal | 0.3 | 0.5 | 0.0 | 24.2 | 0.2 |

## Additional 2023 far_alerts

| Input | archive | standard | random | block | temporal |
|---|---|---|---|---|---|
| clean | 2671.5 | 2544.5 | 2643.5 | 3098.5 | 2397.0 |
| random | 4038.5 | 2721.0 | 2634.2 | 4118.8 | 4059.3 |
| block | 4328.5 | 3216.8 | 2591.5 | 3475.5 | 4790.0 |
| temporal | 2210.3 | 2159.8 | 2230.5 | 2186.2 | 2062.7 |

## Transfer AP by seed group A (42-44) and B (45-47)

| Cohort | Input | archive | standard | random | block | temporal |
|---|---|---|---|---|---|---|
| 2023_remaining A | clean | 0.002774 | 0.002434 | 0.002512 | 0.003486 | 0.002483 |
| 2023_remaining A | random | 0.003319 | 0.002725 | 0.002755 | 0.004144 | 0.002673 |
| 2023_remaining A | block | 0.002806 | 0.002382 | 0.002372 | 0.003495 | 0.002190 |
| 2023_remaining A | temporal | 0.002328 | 0.002165 | 0.002240 | 0.003176 | 0.002285 |
| 2023_remaining B | clean | 0.002593 | 0.002358 | 0.002429 | 0.003407 | 0.002164 |
| 2023_remaining B | random | 0.003013 | 0.002844 | 0.002630 | 0.004168 | 0.002443 |
| 2023_remaining B | block | 0.002631 | 0.002402 | 0.002331 | 0.003751 | 0.002071 |
| 2023_remaining B | temporal | 0.002215 | 0.002078 | 0.002129 | 0.002932 | 0.001916 |
| validation A | clean | 0.071421 | 0.074900 | 0.054890 | 0.052487 | 0.051767 |
| validation A | random | 0.054985 | 0.059847 | 0.045368 | 0.044289 | 0.038994 |
| validation A | block | 0.022735 | 0.024750 | 0.016371 | 0.011659 | 0.012117 |
| validation A | temporal | 0.069782 | 0.073636 | 0.053116 | 0.051139 | 0.050435 |
| validation B | clean | 0.067578 | 0.060720 | 0.062900 | 0.058713 | 0.060172 |
| validation B | random | 0.053809 | 0.053308 | 0.057877 | 0.052529 | 0.051665 |
| validation B | block | 0.017760 | 0.014143 | 0.013592 | 0.009735 | 0.012879 |
| validation B | temporal | 0.066569 | 0.059744 | 0.062354 | 0.057726 | 0.059413 |
| 2023_original A | clean | 0.022265 | 0.019126 | 0.019825 | 0.018347 | 0.020479 |
| 2023_original A | random | 0.029922 | 0.024831 | 0.026157 | 0.022397 | 0.028016 |
| 2023_original A | block | 0.002884 | 0.003530 | 0.003383 | 0.003622 | 0.003860 |
| 2023_original A | temporal | 0.019348 | 0.016915 | 0.017454 | 0.015270 | 0.017278 |
| 2023_original B | clean | 0.017977 | 0.019255 | 0.019223 | 0.014566 | 0.017986 |
| 2023_original B | random | 0.023863 | 0.023506 | 0.022698 | 0.015051 | 0.022133 |
| 2023_original B | block | 0.003144 | 0.002977 | 0.003427 | 0.002831 | 0.003182 |
| 2023_original B | temporal | 0.015862 | 0.016772 | 0.017151 | 0.012840 | 0.015675 |
| 2022 A | clean | 0.003918 | 0.004100 | 0.004389 | 0.004150 | 0.004430 |
| 2022 A | random | 0.004118 | 0.004019 | 0.004155 | 0.003796 | 0.004037 |
| 2022 A | block | 0.001224 | 0.001287 | 0.001118 | 0.001204 | 0.001632 |
| 2022 A | temporal | 0.003805 | 0.003998 | 0.004278 | 0.004081 | 0.004317 |
| 2022 B | clean | 0.003944 | 0.003766 | 0.004260 | 0.004662 | 0.003905 |
| 2022 B | random | 0.004055 | 0.003469 | 0.004081 | 0.004243 | 0.003750 |
| 2022 B | block | 0.001353 | 0.001068 | 0.001862 | 0.001337 | 0.001648 |
| 2022 B | temporal | 0.003831 | 0.003675 | 0.004183 | 0.004585 | 0.003828 |
| 2016 A | clean | 0.018481 | 0.018263 | 0.020526 | 0.018750 | 0.019824 |
| 2016 A | random | 0.015915 | 0.015438 | 0.019033 | 0.016156 | 0.017494 |
| 2016 A | block | 0.007221 | 0.006871 | 0.007756 | 0.008293 | 0.007623 |
| 2016 A | temporal | 0.018452 | 0.018261 | 0.020581 | 0.018943 | 0.020031 |
| 2016 B | clean | 0.017960 | 0.017344 | 0.017622 | 0.016257 | 0.018716 |
| 2016 B | random | 0.015673 | 0.014252 | 0.015875 | 0.014135 | 0.016520 |
| 2016 B | block | 0.007622 | 0.006853 | 0.007895 | 0.007630 | 0.008038 |
| 2016 B | temporal | 0.018013 | 0.017301 | 0.017529 | 0.016351 | 0.018719 |

## Event folds with seed 48

| Input | AP aggregation | archive | standard | random | block | temporal |
|---|---|---|---|---|---|---|
| clean | pooled | 0.032599 | 0.029819 | 0.030872 | 0.032737 | 0.027943 |
| clean | mean | 0.047383 | 0.047704 | 0.043341 | 0.040327 | 0.042542 |
| clean | drop | 0.025997 | 0.023254 | 0.025088 | 0.026194 | 0.021091 |
| random | pooled | 0.027572 | 0.024142 | 0.027388 | 0.024302 | 0.026097 |
| random | mean | 0.042427 | 0.041565 | 0.042235 | 0.028563 | 0.039710 |
| random | drop | 0.021237 | 0.018405 | 0.021499 | 0.019790 | 0.017926 |
| block | pooled | 0.014963 | 0.014013 | 0.015066 | 0.016105 | 0.013715 |
| block | mean | 0.017876 | 0.018336 | 0.017896 | 0.017538 | 0.017093 |
| block | drop | 0.014842 | 0.013758 | 0.015348 | 0.016008 | 0.013479 |
| temporal | pooled | 0.028647 | 0.026839 | 0.027666 | 0.029263 | 0.025348 |
| temporal | mean | 0.039922 | 0.042130 | 0.038731 | 0.037134 | 0.039509 |
| temporal | drop | 0.023173 | 0.021303 | 0.022838 | 0.023782 | 0.019407 |

Mean weights the three held folds equally. Drop excludes the event with most positives from pooled predictions.

## Additional 2023 paired AP differences against archive, 95% event bootstrap intervals, first draw only (2000 resamples)

| Group | Input | random | block | temporal |
|---|---|---|---|---|
| A | clean | -0.000680 to +0.000367 | -0.000394 to +0.002562 | -0.000684 to +0.000207 |
| A | random | -0.001252 to -0.000114 | -0.000693 to +0.003817 | -0.001177 to -0.000073 |
| A | block | -0.001195 to +0.000569 | -0.001122 to +0.004149 | -0.001344 to -0.000116 |
| A | temporal | -0.000338 to +0.000556 | -0.000186 to +0.003071 | -0.000344 to +0.000467 |
| B | clean | -0.000567 to +0.000302 | -0.000253 to +0.002909 | -0.000744 to -0.000151 |
| B | random | -0.001176 to +0.000253 | -0.000418 to +0.004415 | -0.001038 to -0.000231 |
| B | block | -0.000850 to +0.000179 | -0.000531 to +0.005621 | -0.001159 to -0.000315 |
| B | temporal | -0.000504 to +0.000178 | -0.000393 to +0.002730 | -0.000678 to -0.000164 |

## Mean individual AP and late divergence

| Training | Flagged seeds | Flagged folds | Selected train | Selected val | Final train | Final val |
|---|---|---|---|---|---|---|
| standard | 43, 44, 45, 47 | 2 | 0.068949 | 0.064257 | 0.069823 | 0.063847 |
| random | 44, 47 | 2 | 0.064777 | 0.057837 | 0.067017 | 0.056967 |
| block | 45, 46, 47 | 3 | 0.061681 | 0.054541 | 0.062044 | 0.051810 |
| temporal | 43, 44, 46, 47 | 1 | 0.066999 | 0.052903 | 0.069663 | 0.051002 |

A warning means train AP improved while validation AP fell or train BCE improved while validation BCE worsened over the final interval. Four checkpoints give limited resolution. Selection uses validation, so selected validation AP can be optimistic.

Reproduce with saved controls and data by running python -m docs.wsts_h7, python -m docs.wsts_h7_eval and python -m docs.wsts_h7_repeat in order. [Training curves](../runs/wsts_h7/training.json) and [evaluations](../runs/wsts_h7/results/).

## Decision

Keep the archive. Block training improved all four additional 2023 conditions in both seed groups on average across masks. Clean AP rose about 28.5% relative, but both clean paired intervals cross zero. The same two groups lost on original 2023 and gained on 2022. In clean event folds, pooled AP barely rose, equal-fold AP fell and hits beyond 15 fell from 177 to 46 under the overall top 1% budget. Changes in alert allocation complicate distant hit comparisons. Random and temporal training did not beat the archive on their corresponding additional 2023 stress conditions.

Block training flagged seeds 45 through 47 and all three event folds. Mean individual validation AP fell from 0.054541 at selection to 0.051810 at the last checkpoint as training AP increased. Keep validation selection. Treat the block gain as cohort-dependent until tested on independent events.
