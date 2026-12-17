# WSTS multi-task learning for repeat detections

[Results by seed, fold and distance](wsts_mtl_tables.md)

## What changes

The archive is the earlier BandGraph reference. H14.1 is the direct parent for both new arms. Comparing them against H14.1 isolates the change in supervision. The archive also differs in pooling and objective.

- H14.1 trains the original weighted BCE and 0.25 pairwise ranking loss.
- Shared adds 0.05 times the mean unweighted BCE for tomorrow's detection at today's active pixels to the same output.
- Dual adds the same term on a separate 1×1 convolution initialized from the main output, sharing the entire encoder and decoder. Only the main score is used to predict new detections. The auxiliary head can be discarded for deployment.

The raw event grid provides tomorrow's labels at active locations. Training includes 53,330 repeat detections among 107,868 active pixel-days. The [training code](wsts_mtl_repeat.py) checks dates, crop alignment, input mask, ignored positions and all original target values outside today's fire. The additional label is never a feature. The [gradient check](wsts_mtl_checks.py) verifies identical initial main predictions and gradients when the extra loss is off. With only auxiliary BCE, gradients reach the shared encoder and the auxiliary head, leaving the main head untouched.

## Comparison

Main AP-new includes pixels more than five crop pixels from today's active fire with no detection at that coordinate during the prior four days. The >15 metric narrows that same mask. This is a detection target. Absence of detection cannot establish absence of fire.

Three disjoint event folds over 95 training events use seed 48, holding out whole events. Report both the equal-weight mean and pooled out-of-fold scores. The pooled statistic also depends on comparability of scores across folds. Full training uses 566 windows, seeds 42–44, batch 8, dropout 0.15, cosine scheduling and 680 updates. Only group A of the prior experiments is compared. Use archived 2018 checkpoint selection for every matched fit. At four evenly spaced checks, select highest validation AP within 5% of minimum validation BCE, preferring an earlier tie. Train and validation BCE are the original weighted main task loss, excluding auxiliary and ranking terms.

For previously examined 2023 and 2020 events, average three sigmoid maps before scoring. The [evaluation](wsts_mtl_eval.py) checks label and distance identity and verifies both control predictions against frozen caches. Hits use the top 1% across the primary mask. Matched >15 hits re-rank only distant pixels at the archive's distant alert count. Repeat AP uses the current active mask only and cannot be compared directly to AP-new.

Intervals use 2,000 whole-event paired bootstrap resamples and refer to pooled AP differences only. They condition on the fitted models and do not quantify seed or model-selection uncertainty. All cohorts have already been examined. Four recorded checkpoints permit a late divergence screen only. A warning indicates improving training AP with worsening validation AP or decreasing training BCE with increasing validation BCE over the last interval.

## Reproduction

Run with CUDA and the existing WSTS event, checkpoint and prediction caches from the repository root.

~~~text
python -m docs.wsts_mtl_checks
python -m docs.wsts_mtl_repeat
python -m docs.wsts_mtl_eval
python -m docs.wsts_mtl_tables
~~~

[Event folds](../runs/wsts_mtl_repeat/cv.json) · [Additional 2023](../runs/wsts_mtl_repeat/2023_remaining.json) · [2020](../runs/wsts_mtl_repeat/2020.json)

## Decision

Keep the archive as reference and H14.1 as the direct control. Shared is the only candidate worth replication. It trails H14.1 in every held event fold, yet leads on both year ensembles. On 2020, it wins on all three seeds and gains 0.001881 pooled AP (paired interval +0.000016 to +0.004154). The 2023 gain of 0.000037 has an interval spanning zero. At equal distant alert counts, shared finds 42 versus 17 for H14.1 on 2020 and 25 versus 19 on additional 2023. At the global 1% budget it drops from 4,666 to 4,642 total hits on 2020. This is insufficient for replacement.

Shared triggered late AP divergence on seeds 42 and 43, both selected at 510 before the deterioration. Dual had zero full-run warnings but one fold warning and lower primary AP than H14.1 in both year ensembles. H14.1 itself had one full warning and three fold warnings. Both APs fell in the last interval of dual seed 42, illustrating why zero flags cannot establish robustness. If pursued, replicate shared with unchanged settings on seeds 45–47 and require a new event cohort before promotion.
