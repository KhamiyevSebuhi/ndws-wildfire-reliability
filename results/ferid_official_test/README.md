# Official NDWS test results for the four-model ensemble and its comparison models

The validation-selected `trio_A1` ensemble reached **0.38207 overall AP**, **0.29375 new-fire AP** and **36.25% recall** at a pooled 1% alert budget. These results cover 1,689 official test tiles. The [paper's calibration study](../reliability/) uses validation tiles.

## Evaluation order and limitations

The team evaluated the ensemble first. After seeing that result, the team authorized a supplementary evaluation of the 16 previously frozen individual checkpoints on the same test tiles. This was a second use of the split. The earlier team benchmarks also used these tiles. The supplementary comparisons are descriptive and should not guide further model or threshold selection.

All 16 checkpoints exactly reproduced their archived FP32 validation maps. The arithmetic mean of the four members' FP32 sigmoid probabilities reproduced the original ensemble test map pixel for pixel. Both evaluations used sequential batches of 32 at native 64 x 64 resolution with training statistics, inference mode and no mixed precision.

## Six paired U-Net runs

T0 used NDWS alone. T2 used expanded FireComp pretraining followed by NDWS fine-tuning. Both used terminal states after 6,552 updates per seed. Values below average the six seed-level metrics. Differences use unrounded pairs.

| Metric | T0 | T2 | T2 minus T0 | Pairs with an increase |
|---|---:|---:|---:|---:|
| Overall AP | 0.364708 | 0.369824 | +0.005116 | 5/6 |
| New-fire AP | 0.273383 | 0.280675 | +0.007293 | 5/6 |
| Recall at 1% | 0.351037 | 0.356872 | +0.005834 | 6/6 |
| Raw Brier | 0.011808 | 0.011945 | +0.000137 | 3/6 |

Both AP measures fell for seed 202. Mean raw Brier worsened slightly. Sample SD measures variation across seeds on shared scenes. It does not estimate uncertainty across incidents.

## How to read the files

- [Summary](summary.csv) lists all 17 predictors. [Detailed metrics](metrics.csv) gives four populations per predictor, with confusion counts at raw 0.5 and at each model's frozen validation cutoff.
- [Paired seeds](paired_seeds.csv) and [transfer summaries](transfer.csv) use T2 minus T0. Lower Brier and ECE are better. Recall is a fraction.
- [Model identities](models.json) records checkpoint hashes, endpoints, ensemble member order and the [validation parameters](../reliability/fp32.csv). The ensemble uses equal weights. The source revision identifies the model implementation.

Overall metrics pool 6,727,699 observed targets including 84,331 positives. New-fire requires a raw prior of zero, leaving 6,589,342 targets and 60,758 positives. Distant new-fire requires finite Euclidean distance greater than five pixels to visible fire. The outer group excludes the central 32 x 32 square.

AP uses distinct raw score levels with ties grouped. Overall recall at 1% allocates 67,276 alerts, sharing boundary ties uniformly. The blank subgroup budget fields are intentional. This budget differs from the fractional allowance in the validation study.

The screened threshold maximized overall F1 on 789 screened validation tiles and stayed fixed across subgroups. Calibration uses the same validation fits, applying sigmoid to the slope times the logit of the probability clipped to [0.000001, 0.999999], plus the intercept inside the sigmoid. ECE uses 15 equal-width bins. No parameters were fitted on test.
