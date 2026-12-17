# Shared repeat loss on seeds 45–47

See the [original experiment](wsts_mtl_repeat.md). Only Shared was refit. All six training seeds use 566 windows, 680 updates, auxiliary BCE weight 0.05 and the same 2018 selection rule. Archived and H14.1 controls are matched by seed. Their group B scores were checked against cached predictions.

AP-new uses distance >5 from current detections and no detection at the same pixel in the prior four days. Far AP applies the stricter >15 condition. A and B average sigmoid scores before computing AP. The two-group mean averages the two AP values. It is not a single six-model forecast. Years were previously examined, so these results assess training randomness on known events.

## 2020

| Run | Far base | Far H14.1 | Far Shared | AP base | AP H14.1 | AP Shared |
|---|---|---|---|---|---|---|
| Seed 45 | 0.0043664 | 0.0027686 | 0.0036459 | 0.0275129 | 0.0301717 | 0.0307787 |
| Seed 46 | 0.0039241 | 0.0035164 | 0.0026289 | 0.0293788 | 0.0291104 | 0.0290894 |
| Seed 47 | 0.0027988 | 0.0030928 | 0.0048161 | 0.0269644 | 0.0312219 | 0.0322927 |
| A 42–44 | 0.0031237 | 0.0036111 | 0.0050505 | 0.0306620 | 0.0312464 | 0.0331274 |
| B 45–47 | 0.0040284 | 0.0033736 | 0.0040801 | 0.0291625 | 0.0316067 | 0.0324117 |
| Mean A,B | 0.0035761 | 0.0034923 | 0.0045653 | 0.0299122 | 0.0314266 | 0.0327696 |

Hits within the global 1% budget and with matched distant alert counts. The latter uses the archive's >15 count within each group.

| Group | Model | Hits | Far hits | Far alerts | Matched far hits |
|---|---|---|---|---|---|
| A | archive | 4475 | 31 | 8376 | 31 |
| A | 14.1 | 4666 | 3 | 3056 | 17 |
| A | shared | 4642 | 8 | 3209 | 42 |
| B | archive | 4296 | 10 | 7347 | 10 |
| B | 14.1 | 4717 | 2 | 2759 | 10 |
| B | shared | 4716 | 8 | 2332 | 25 |

Group B paired 95% percentile intervals from 2,000 resamples of whole events. Differences are Shared minus control. Conditional on these fitted models, unadjusted for multiple comparisons.

| Contrast | Delta | Lower | Upper | Valid draws |
|---|---|---|---|---|
| far_ap_vs_archive | +0.0000517 | -0.0010730 | +0.0008097 | 2000 |
| far_ap_vs_14.1 | +0.0007065 | -0.0001307 | +0.0015398 | 2000 |
| ap_vs_archive | +0.0032492 | +0.0000464 | +0.0070234 | 2000 |
| ap_vs_14.1 | +0.0008050 | -0.0017434 | +0.0029781 | 2000 |

## 2023_remaining

| Run | Far base | Far H14.1 | Far Shared | AP base | AP H14.1 | AP Shared |
|---|---|---|---|---|---|---|
| Seed 45 | 0.0006770 | 0.0017795 | 0.0023642 | 0.0028828 | 0.0031950 | 0.0029751 |
| Seed 46 | 0.0005960 | 0.0022604 | 0.0033267 | 0.0022399 | 0.0028878 | 0.0034647 |
| Seed 47 | 0.0006752 | 0.0043657 | 0.0057418 | 0.0021922 | 0.0030940 | 0.0034144 |
| A 42–44 | 0.0010648 | 0.0032752 | 0.0039918 | 0.0027736 | 0.0034225 | 0.0034593 |
| B 45–47 | 0.0007232 | 0.0025456 | 0.0039229 | 0.0025932 | 0.0032126 | 0.0034755 |
| Mean A,B | 0.0008940 | 0.0029104 | 0.0039573 | 0.0026834 | 0.0033176 | 0.0034674 |

Hits within the global 1% budget and with matched distant alert counts. The latter uses the archive's >15 count within each group.

| Group | Model | Hits | Far hits | Far alerts | Matched far hits |
|---|---|---|---|---|---|
| A | archive | 113 | 4 | 2633 | 4 |
| A | 14.1 | 135 | 7 | 1088 | 19 |
| A | shared | 145 | 13 | 1349 | 25 |
| B | archive | 124 | 5 | 2710 | 5 |
| B | 14.1 | 133 | 11 | 853 | 21 |
| B | shared | 150 | 15 | 1200 | 33 |

Group B paired 95% percentile intervals from 2,000 resamples of whole events. Differences are Shared minus control. Conditional on these fitted models, unadjusted for multiple comparisons.

| Contrast | Delta | Lower | Upper | Valid draws |
|---|---|---|---|---|
| far_ap_vs_archive | +0.0031997 | +0.0003402 | +0.0100890 | 2000 |
| far_ap_vs_14.1 | +0.0013774 | +0.0000209 | +0.0058548 | 2000 |
| ap_vs_archive | +0.0008823 | +0.0002487 | +0.0016513 | 2000 |
| ap_vs_14.1 | +0.0002629 | -0.0001050 | +0.0007507 | 2000 |

## Overfitting screen

Changes from step 510 to 680. Flag when training AP rises while validation AP falls, or training BCE falls while validation BCE rises. Both losses are the main weighted BCE. Four checkpoints give a limited screen. A decline in both APs is also worth checking.

| Seed | Model | Selected | Train ΔAP | Val ΔAP | Train ΔBCE | Val ΔBCE | Flag |
|---|---|---|---|---|---|---|---|
| seed_45 | archive | 680 | +0.004830 | -0.007831 | -0.007949 | -0.007746 | True |
| seed_45 | 14.1 | 680 | +0.005014 | +0.001706 | -0.005632 | -0.004046 | False |
| seed_45 | shared | 510 | +0.004828 | -0.002790 | -0.006946 | -0.006979 | True |
| seed_46 | archive | 680 | +0.011443 | +0.007327 | -0.003800 | -0.001721 | False |
| seed_46 | 14.1 | 680 | +0.004787 | -0.003194 | -0.006499 | -0.008024 | True |
| seed_46 | shared | 680 | +0.012846 | -0.001556 | -0.015725 | -0.012354 | True |
| seed_47 | archive | 680 | +0.002227 | +0.007245 | -0.001818 | +0.000542 | True |
| seed_47 | 14.1 | 510 | +0.001508 | -0.005337 | +0.000278 | +0.002978 | True |
| seed_47 | shared | 510 | +0.000997 | -0.000981 | +0.000189 | +0.003146 | True |

## Reproduction

Use the saved reference checkpoints, WSTS caches and CUDA.

~~~text
python -m docs.wsts_shared_repeat
python -m docs.wsts_shared_eval
python -m docs.wsts_shared_report
~~~
