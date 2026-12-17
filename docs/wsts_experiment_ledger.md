# WSTS experiment ledger

## Preserve for replication

| Candidate | Evidence | Next controlled comparison |
|---|---|---|
| [V1](wsts_v1_replication.md) and [six-seed average](wsts_v1_ensemble.md) | Detection hour and four gated sources have matched replication. Six passes give a separate compute budget. | Keep both checkpoint sets. Match seeds 45–47 for any promising challenger before comparing six-pass averages. |
| [Distance-band attention](wsts_v1_bands.md) | Improved four of five rows versus regularized V1, but 2022 fell 11.56%. | Use as parent for [four isolated changes](wsts_band_trials.md). Replicate across events and seeds before adoption. |
| [Training expansion](wsts_v1_expansion.md) | 798 windows gained 23.28% on additional 2023 and lost on three other external cohorts. 668 won validation. | Recheck both nested sizes with matched event splits. Separate event mix from number of passes. |
| [Horizontal reflection](wsts_v1_augmentation.md) | Validation +13.58%, additional 2023 +7.52%, original 2023 −13.36%. | Preserve wind sign correction and shared temporal transform. Test one change at a time on grouped folds. |
| [Masked-day pretraining](wsts_v1_ssl.md) | Additional 2023 +7.59%, mixed elsewhere. Equal-update early checkpoint failed to transfer. | Lower priority. Match total compute and schedules before combining with more training events. |
| [Count supervision](wsts_v1_count_pairs.md) | Count MAE improved on every cohort. Both additional 2023 AP estimates fell. | Keep for area estimation only. Preserve [window risk](wsts_risk_head.md) and [count redistribution](wsts_count_head.md) negative results. |
| [Distance and crop context](wsts_new_evidence.md) | Simple crop distance AP .002956 and full-grid distance .003355 on additional 2023. [Changing the input alone](wsts_full_distance.md) did not transfer. | Report distance alongside learned models. Audit off-crop positives separately with a fixed evaluation mask. |

## Decision rules

Primary AP ranks eligible pixels over five pixels from current fire without a detection at that pixel on the previous four days. Report top 1% hits, all-new AP, paired event uncertainty and training curves. Preserve the [regularization protocol](wsts_v1_regularization.md). Overlapping windows stay in the same event split. Never present a previously inspected cohort as a fresh test. Additional 2022 was used in historical V1 replication and is excluded from the current four trials.

Keep [discrete routing](wsts_v1_discrete.md), the earlier [soft mixture](wsts_v1_ensemble.md), [motion](wsts_fire_motion.md) and [ConvGRU](wsts_convgru.md) results for comparison before repeating similar work. Do not combine changes based only on their best individual year. See the [original research queue](wsts_next_research.md).

## Combined trials

[Distance-band graph with 798 windows](wsts_bands_798.md) gained 1.61% over Bands 566 on additional 2023 but lost on four other rows. It was 11.80% below V1 798 on additional 2023. Next isolate horizontal reflection on Bands 566 with wind correction, then replicate promising candidates across seeds.

[Band attention with wind-corrected reflection](wsts_bands_reflection.md) changed additional 2023 AP by −0.66% while raising top 1% hits from 113 to 144. Keep unmodified bands as reference. Next check seeds 45–47 against matched V1 and bands before pooling six seeds. Preserve the 798-window 960-step exposure comparison, expanded masked-day pretraining, distance hybrid and event-grouped validation for later experiments.

## Replication decision

[Seeds 45–47 and stopping replay](wsts_graph_replication.md) completed. Fixed bands without reflection, with the original BCE guardrail, remain the graph reference. Do not promote horizontal reflection or first-decline AP stopping. The earlier top 1% gain shrank from 31 to 3 extra detections on the new seeds. Keep next in queue the 798-window 960-step comparison with the same overfitting checks, expanded SSL, distance hybrid and event-grouped validation.

## Longer training

[798 windows and 960 steps](wsts_798_duration.md) completed. Bands with 25% dropout gained 13.07% over the selected 798-window bands control on additional 2023 and caught 153 of 877 positives at the top 1%. Two seed warnings remain. Do not promote. Replicate with seeds 45–47 and event-grouped validation. Keep expanded SSL and the distance hybrid in the queue.

## 798-window regularization decision

[Six seeds and event folds](wsts_band_regularization.md) completed. Neither 30% dropout nor .01 decay is adopted. Keep the fixed-band 566-window reference. Next isolate expanded masked-day pretraining, then the distance hybrid. Use event-grouped checks for any candidate before promotion.

## Expanded SSL and difficult events

[Expanded SSL and fold diagnostics](wsts_ssl_expanded.md) completed. Extra pretraining increased 798-window V1 AP by 0.52% on additional 2023 but caught 132 instead of 143 at the top 1%. Keep the fixed-band reference. Fold 3 missed 1,269 of 1,275 positives beyond 15 pixels. Within-window percentiles did not improve AP. Next isolate the distance hybrid, tracking (5,15] and >15 separately.

## Current queue after three distance fusion trials

[Weighted fusion, learned fusion and two distance experts](wsts_hybrid.md) completed. Keep fixed bands and retain V1 as a control. All three nonzero proximity corrections hurt AP beyond 15 pixels in both seed groups on additional 2023. No hybrid promoted.

1. Preserve the difficult-event investigation. Check 5–15-only correction with unchanged distant scores, reporting both global and distance-specific ranking and alert allocation.
2. Revisit the earlier [off-crop source audit](wsts_new_evidence.md) using fixed masks and the current graph. Keep the [negative input-only result](wsts_full_distance.md) as a control.
3. Compare the 668- and 798-window event mixes on matched folds and exposure. The [960-step study](wsts_798_duration.md) only extended the 798-window pool.
4. Preserve [expanded pretraining](wsts_ssl_expanded.md) as a lower-priority equal-total-compute comparison. Keep count supervision separate for area estimation.

Historical completed checks include seeds 45–47, event folds, dropout, weight decay, masked-day pretraining, horizontal reflection and graph variants. Reuse their controls and maintain the primary far AP definition. Reserve genuinely unused events for confirmation.

## Exterior graph and local correction decision

[Exterior nodes, edge dropout and 5–15 correction](wsts_exterior.md) completed. Keep fixed bands. Only 10 of 877 primary positives in additional 2023 fall within five pixels of an exterior detection. Next compare 668 and 798 windows with matched draws per window and event folds. Preserve equal-total-compute SSL, area-count diagnostics and separate >15 hit monitoring. Keep prior negative controls.

## Matched exposure decision

[566, 668 and 798 windows](wsts_exposure.md) completed. Retain the 566-window fixed-band graph. Next compare 340 masked-day steps plus 680 supervised against 1020 supervised steps. Track GPU time separately because equal update counts may differ in cost. Preserve area-count supervision as a separate experiment and monitor difficult events and >15 pixel hits throughout.

## Equal update SSL decision

[Fixed-band SSL and direct training](wsts_band_ssl_budget.md) completed. Keep 566/680. Preserve SSL as a top-1% distant-hit diagnostic only. Next evaluate auxiliary area count separately on fixed bands, keeping primary AP-new and overfitting checks. Track >15 hits and difficult events.

## Count supervision decision

[Light count trial](wsts_band_count_light.md) completed. Keep base for ranking and .01 only for count diagnostics. Drop .001. Preserve the SSL >15-pixel top 1% follow-up with matched seeds, event-level checks and primary far AP-new.

## Masked-day replication

[Seeds 45–47](wsts_ssl_replicate.md) complete. Additional 2023 hits beyond 15 tied 5 to 5, with lower SSL alert allocation there. No consistent distant hit increase. Keep the baseline and defer blending. Separate distance-specific ranking from global budget allocation in any follow-up.

## Robustness review

[Five diagnostics and decision rules](robust_research.md) completed. Keep fixed bands. Next check historical-only sources on grouped training folds before learning a separate age-gated message. Preserve late weight averaging, event sampling and spatial sensitivity checks as isolated experiments.

## H1 decision

[Historical residual](wsts_h1_history.md) rejected. One of three fold wins, lower pooled AP. The exploratory intercept variant improved additional 2023 but lost every event fold. Retain fixed bands. Preserve H2 as a controlled dormant-source comparison, H3–H10 in the research queue.

## H2 decision

[Historical graph](wsts_h2.md) completed. Keep fixed bands. The current-only branch scored higher on pooled AP and both additional 2023 triples. Preserve H3 as a separate age-decay experiment against H2 and the current control, with shuffled ages. Keep H4 through H10 in the queue.

## H3 decision

[Age-aware gated fusion](wsts_h3.md) completed. H3 and shuffled dates gave the same pooled top 1% hits, no reproducible AP advantage over H2. Keep the base. Next H4 tests adaptive scaling of the original current graph against constant scaling. Preserve H5–H10.

## H4 decision

[Adaptive graph residual gate](wsts_h4.md) completed. Keep fixed bands. Small pooled AP gains did not transfer consistently or increase distant hits. Next H5 compares late weight averaging on the original backbone with training-only BatchNorm refresh. Preserve H6–H10.

## H5 decision

[Late weight averaging](wsts_h5.md) completed. Keep the archived reference. H5 lost every within-fold comparison to matched selection. Preserve training-only BatchNorm refresh as a separate diagnostic. Next H6 compares event-balanced sampling with paired reruns. Preserve H7–H10.

## H6 decision

[Event and 50/50 hybrid sampling](wsts_h6.md) completed. Keep standard sampling. Higher validation AP and fewer seed warnings did not transfer reliably. Preserve H7 missing-observation stress tests, H8 spatial shift, H9 refinement and H10 ranking loss.

## H7 decision

[Missing observation training](wsts_h7.md) completed. Keep the archive. Block masking improved additional 2023 in both seed groups but lost on original 2023 and equal-fold AP. Keep the stress suite for H8 spatial shift and BlurPool. Preserve H9 PointRend and H10 ranking loss.

## H8 decision

[Spatial shift and BlurPool](wsts_h8.md) completed. Retain archive. BlurPool improved score stability, but additional 2023 AP stayed below archive on both clean and shifted pixels in both groups. Keep H9 PointRend and H10 ranking loss in order.

## H9 decision

[Sparse point refinement](wsts_h9.md) completed. Retain archive. The residual reduced AP in both seed groups and all three event folds versus disabling it. No reduction in late warning counts. Next H10 ranking loss on the unchanged baseline.

## H10 decision

[Ranking losses](wsts_h10.md) completed. Keep archive as reference. Hybrid is the leading candidate for independent validation. Paired additional 2023 gains replicated, but 2018 validation weakened and all three fold runs flagged. Under a global alert budget distant hits fell, while at equal distant budget hybrid gained. Validate alert allocation separately before promotion.

## H11 decision

[Ranking weight sweep](wsts_h11.md) completed. Keep 0.25 as a candidate. It leads pooled event AP and mean additional 2023 AP but flags every event fold. Keep archive as reference. Next H12 distance-aware ranking, then H13 block masking and H14 BlurPool.

## H12 decision

[Distance-aware ranking](wsts_h12.md) improved additional 2023 AP and distant hit counts but lost equal-fold AP and flagged five seeds. Keep reference models and test regularization before promotion. Preserve H13 block masking and H14 BlurPool.

## H12.1 through H12.4 decision

[Four sequential trials](wsts_h12_sweep.md) completed. H12 led additional 2023 AP and distant hits. H12.2 led pooled event AP, H12.3 led equal-fold AP. No replacement yet. Preserve H13 block masking and H14 BlurPool.

## H13 decision

[Block masking for three ranking models](wsts_h13.md) completed. H13.3 leads additional 2023 AP and held-event distant hits. H13.2 reduced late warnings most. No consistent overall improvement across events. Keep controls for H14 BlurPool.

## H14 decision

[Four BlurPool comparisons](wsts_h14.md) completed. H14.1 led held-event AP and H14.4 flagged least, but H13.3 retained higher additional 2023 AP and more distant hits. No clear paired BlurPool gain on the 191 windows. Keep reference models for independent evaluation.

## Independent 2020 evaluation

[106 previously unused events](wsts_independent_2020.md) yielded 105 usable events and 626 windows. H14.1 achieved .031427 versus .029912 archive. All paired AP intervals include zero. H14.1 lost distant hits. Reserve different events for any future confirmation. These 106 are now used.

## Ensemble replay

[Four development-selected ensembles](wsts_ensemble_dev.md) evaluated on the already examined 2020 event cohort. E4 led ensembles, H14.1 led primary AP overall. All four weight choices changed when excluding 2018. Preserve the archive and use new events for future confirmation.
