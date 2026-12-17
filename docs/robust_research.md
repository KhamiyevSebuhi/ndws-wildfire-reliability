# Robust wildfire forecasting review

## Decision

Keep the 566-window fixed-band graph. The clearest new lead is a missing source type. The CNN sees the previous four daily masks while the graph can only send messages from patches active today. An old cluster with no active patch today cannot originate its own graph message. Check historical sources on event folds before investing in a larger network.

This is a development audit. No new neural weights were fitted. The 191 windows have been used repeatedly. They do not establish generalization. Scores are pixel ranking scores for next-day satellite detections. Missing detections, new ignitions and physical spread are not separable from these labels alone. See [observation evidence](robust_fire_review.md), [cross-domain sources](robust_transfer_review.md) and [overfitting evidence](robust_evaluation_review.md).

## What earlier experiments establish

- [NDWS](experiment_results.md) uses different inputs, targets and eligibility. The demo AP-new .274858 cannot be compared directly with distant WSTS AP. Architecture changes on [decoder](decoder_attention_experiments.md), [pooling](pooling_experiments.md) and [factor attention](ndws_factor_attention.md) remain separate.
- [Graph history](wsts_experiment_ledger.md) includes temporal links, recurrent and motion variants, source routing, distance, wind, timing, vegetation and terrain. [Temporal links](wsts_band_trials.md) trace active patches backwards. Our proposed alternative can start at a patch silent today. [Earlier distance inputs](wsts_history_proximity.py) are a required control.
- [Reflection](wsts_graph_replication.md), [more events](wsts_exposure.md), [regularization](wsts_band_regularization.md), [SSL](wsts_ssl_replicate.md) and [count loss](wsts_band_count_light.md) show why a win on one year, seed triple or cutoff is insufficient. [Hybrid](wsts_hybrid.md) and [exterior](wsts_exterior.md) results discourage tuning another universal proximity weight.

## Five reproducible checks

Use the original primary mask throughout. It excludes locations within five pixels of current detections and locations active at the same pixel in the previous four days. Columns are pooled average precision. Fixed bands here use seeds 42–44. Compare the same eligible locations even when ranking by a different distance.

| Group | Bands | Today nearest | Past four nearest | Five days nearest | Five days density | Within 5 of past / all positives beyond 15 today |
|---|---:|---:|---:|---:|---:|---:|
| 2018 validation | .071421 | .007115 | .001573 | .003522 | .007877 | 10/417 |
| Additional 2023 | .002774 | .002956 | .014989 | .015326 | .003782 | 216/389 |
| Original 2023 | .022265 | .003410 | .005927 | .006495 | .003420 | 116/452 |
| 2022 | .003918 | .001696 | .001501 | .002049 | .001902 | 42/688 |
| 2016 | .018481 | .011363 | .006552 | .007771 | .009761 | 757/5572 |

1. [History](wsts_robust_history.py). Additional 2023 top 29,975 alerts captured 430/877 for the five-day union and 113/877 for Bands. Of 389 positives beyond 15, these captured 187 and 4. Only 17,005/2,710,933 distant candidates had a past detection within five pixels. Conditioning the target on five-day distance would redefine the task. Keep this subset diagnostic only.
2. [Event deletion](wsts_robust_sensitivity.py). Three events contribute 175 of the 216 nearby-history positives. Omitting all three leaves 536 primary positives. Union AP .008152 still exceeds .002488 and .002356 for the two seed triples. This is a post-hoc stress check. On every other cohort the union loses.
3. [Seismicity-inspired density](wsts_robust_density.py). Sum the kernel in the [transfer review](robust_transfer_review.md) over sources, halving their weight each day. This fixed control omits fitted ETAS parameters. Adding history to density improved AP only on additional 2023, from .001629 to .003782. It found 35 positives beyond 15 there. Hold off on a universal decay model.
4. [Frozen graph](wsts_robust_probe.py). Masking the longest patch band before attention renormalization reduced additional 2023 AP from .002774 to .002611 and .002593 to .002561. Disabling the graph residual altogether gave .002589 and .002549. On 2016 removing long messages raised AP for both triples, from .018481 to .018611 and .017960 to .018212. A patch centroid distance is distinct from pixel eligibility. This intervention measures reliance after fitting. It does not compare separately trained architectures.
5. [Alert allocation](wsts_robust_allocation.py). Retain the actual number of distant alerts but split them proportionally to eligible pixel counts across events using largest remainders. Hits changed from 4 to 5 and 5 to 7 for Bands, 12 to 16 and 5 to 6 for SSL. With a separate larger 27,109-alert budget exclusively beyond 15, pooled Bands hit 79 and 52 vs 60 and 44 after allocation. Event quotas alone are unreliable and require knowing event sizes. They are an offline diagnostic.

## Ordered experiments

1. **Historical source control.** Check alignment and day spacing. On held-out training events compare the existing graph with a zero-initialized one-coefficient output residual for distance to previous detections inactive today. Evaluate the unchanged graph, current-only and five-day rules, and a spatially displaced history control. Freeze the backbone in this first check. Preserve 128-square masks, split by incident and inspect related neighboring IDs. Include events without positives.
2. **Historical graph residual.** If the channel shows transferable information, use the last active day at each past location, excluding current active pixels. Group by 8×8 patch and retrieve at most four stale sources per destination. Share the existing message MLP. Provide a separate age decay and zero-initialized bounded gain multiplied by a fixed absence-of-nearby-current-source mask. Do not use today's wind as past wind. Compare with an equal-capacity current-only branch and a shuffled age control. Freeze the backbone first. This adapts the event memory idea from [Rossi et al.](https://arxiv.org/abs/2006.10637) without persistent state between fires. Reject if a simple distance residual matches it.
3. **Regularization trials separately.** Test a late weight average with training-only BatchNorm recalculation, then event-balanced sampling as described in the evaluation review. Keep the same validation selection rule, compute and seed pairs. Do not stack changes before each passes independently.
4. **Check spatial sensitivity.** Shift the crop origin one pixel on a shared interior with unchanged observation support and aligned labels. Compare prediction overlap before changing pooling. If unstable, test antialiasing only in the encoder following [Zhang 2019](https://proceedings.mlr.press/v97/zhang19a). Graph assignment also changes at patch boundaries. For localized near misses consider a small shared refinement head inspired by [PointRend](https://openaccess.thecvf.com/content_CVPR_2020/papers/Kirillov_PointRend_Image_Segmentation_As_Rendering_CVPR_2020_paper.pdf). Neither paper validates a wildfire gain.
5. **Data before scaling.** Verify coverage flags from original products, simulate known gaps only on inputs and report clean versus degraded scores. Explore [AFSeq preprint](https://arxiv.org/abs/2610.38086) only after verifying availability, licensing, resolution, label timing and overlap of event footprints. Keep independent domains for external testing.

## Promotion criteria proposed before new fits

Use the 95 training events in blocked folds. Keep 2018 for the same checkpoint rule and do any added tuning inside training folds. Inspect pooled AP and equal-fold mean. Require improvement in both, at least two of three fold wins and no reversal on removing the largest contributing event. Repeat matched seeds 42–44 then 45–47. Log AP, BCE, terminal and selected checkpoint, subgroup AP, global and conditional top 1% counts, false alerts and between-event variation. Compare the two history strata separately. Flag increasing train AP with falling validation AP, and decreasing train BCE with increasing validation BCE. Persistent divergence after one prespecified regularization attempt disqualifies a variant. Use event bootstrap intervals and inspect drops by year. Do not tune on the reused 2023 split. Require a locked untouched time or geography before claiming robustness.

Run python -m docs.wsts_robust_ followed by each suffix without a space (history, sensitivity, density, probe, allocation). These require local WSTS caches and previous checkpoints. JSON outputs under runs/wsts_band_ssl_budget are history_probe.json, sensitivity.json, density_probe.json, probe.json and replication/allocation.json respectively.
