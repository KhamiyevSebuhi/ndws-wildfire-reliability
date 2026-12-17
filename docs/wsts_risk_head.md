# H1. Window-level risk correction

Retain the original model. A window-level classifier improved validation AP but the selected correction reduced distant AP on every evaluation cohort.

The frozen five-day U-Net was trained on 566 windows across 95 events. Per seed, concatenate spatial mean and maximum of the bottleneck and fit a single logistic unit to the presence of at least one primary positive in a training window. The simple alternative uses current active count, four daily count differences and two mean wind components. Standardize on training only. Fit mean binary cross entropy plus 0.005 times squared coefficient norm by L-BFGS, excluding the intercept. No additional backbone updates. No base prediction scores are used as classifier inputs.

Multiply eligible pixel scores by the predicted presence probability raised to a power. Leave other scores untouched. Choose one exponent per method by mean 2018 pooled primary AP across seeds 42, 43 and 44 from {0, 0.25, 0.5, 1, 2}. Both selected 2, the strongest tested correction. A window with probability 0.5 retains only a quarter of its original scores. Predictions within a window retain their ranking.

| Cohort | Base AP-new, distant without prior detection | Simple | Risk |
|---|---:|---:|---:|
| 2018 selection | .049349 | .077503 | .071362 |
| 2016 | .014655 | .011920 | .012317 |
| 2022 | .003158 | .003847 | .003065 |
| Original 2023 | .010346 | .003214 | .004767 |
| Additional 2023 | .002369 | .001503 | .001559 |

On the 191 additional windows the risk classifier's presence AP is 0.4522 against prevalence 0.3141. Its correction raises all-new AP from 0.178581 to 0.181904 but reduces primary recall at the top 1% from 13.15% to 9.88%. The paired primary AP difference is -0.000811 with a percentile interval of [-0.001376, -0.000200] from 2,000 resamples of 37 events. The same resample is used across methods and seeds. This describes sampling uncertainty conditional on these fitted models and repeatedly inspected events.

The presence signal alone does not measure expected pixel count. Do not stack H2 on the selected H1 gate. A future count-only experiment should compare normalized location scores weighted by predicted expected count against raw U-Net and unit mass, with event-grouped development folds.

Run python -m docs.wsts_risk_head followed by python -m docs.wsts_risk_bootstrap with the original caches, CUDA and checkpoints. [Detailed scores](../runs/wsts_risk_head/summary.json)
