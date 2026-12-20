# Phase 7 • Next-day wildfire segmentation

**NO VERIFIED IMPROVEMENT**

[Complete run table](../../results/phase7_feature_ablation/all_runs.csv) · [All summaries](../../results/phase7_feature_ablation/all_summaries.csv) · [Verification receipt](../../results/phase7_feature_ablation/verification_receipt.json) · [Figures](../../report/figures/phase7_feature_ablation/)

December 16, 2026 • Local university research • Training and validation only

## Decision

Keep the existing Standard U-Net reference. The strongest registered finalist mean, AP 0.31202 under exact-pair sensitivity, falls slightly below the historical reference of 0.31232. That is a descriptive comparison across recipes. The controlled advantages over the corresponding U-Net were 0.00802 under P1 and 0.00646 under P2. Both change sign by seed and fall short of 0.02. None of the new three-seed conditions reaches 0.34 AP, 0.29 new-fire AP or 34% recall. Recommend team review of duplicate exposure and checkpoint stability. Do not nominate a replacement model for the sealed evaluation.

### Validation results

All rows use seeds 42, 43 and 44. AP includes sample SD. Recall uses one percent of eligible pixels. F1 uses 0.5. Historical H rows use AP-selected checkpoints and Phase 6C timings. Other rows use preregistered terminal checkpoints, fixed BCE3 and new timings. GPU columns give median B1 forward milliseconds and peak allocated B32 MiB. Architecture timing uses a representative seed-42 checkpoint across protocols. Latency differences between sessions cannot identify architecture effects.

|Model and protocol|Seeds|Mean AP ± SD|New-fire AP|F1|Recall at 1%|Parameters|GPU ms|MiB|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|H Standard U-Net|3|.31232 ± .00263|.26285|.17129|29.09%|7,765,633|4.11|187.7|
|H ResNet18 scratch|3|.29821 ± .00542|.25008|.17084|28.54%|12,505,249|5.48|112.6|
|H ResNet18 ImageNet full|3|.28844 ± .00357|.24408|.14387|28.27%|12,505,249|5.55|112.6|
|H ResNet18 ImageNet frozen|3|.28695 ± .00529|.24054|.14497|28.14%|12,505,249|5.50|112.6|
|H SegFormer ImageNet|3|.26283 ± .00663|.22235|.07394|26.12%|3,728,513|11.65|103.3|
|H SegFormer scratch|3|.24078 ± .01758|.19357|.03450|24.66%|3,728,513|11.63|103.3|
|P1 U-Net|3|.28833 ± .03172|.23738|.34205|27.91%|7,765,633|4.86|188.5|
|P1 projection|3|.29634 ± .01083|.24294|.33885|28.20%|7,765,657|5.08|181.6|
|P1 direct features, ablation|3|.30665 ± .00823|.25799|.34691|28.75%|7,766,209|4.97|189.0|
|P2 U-Net|3|.30556 ± .01480|.25809|.34980|28.51%|7,765,633|4.86|188.5|
|P2 projection|3|.31202 ± .00271|.26418|.35429|29.21%|7,765,657|5.08|181.6|
|P2 direct features, follow-up|3|.29911 ± .01174|.25121|.35103|28.09%|7,766,209|4.97|189.0|
|P1 cosine U-Net, follow-up|3|.30223 ± .00397|.25241|.34943|28.97%|7,765,633|4.86|188.5|
|P1 cosine projection, follow-up|3|.30609 ± .00272|.25677|.35319|29.07%|7,765,657|5.08|181.6|

The same-validation historical three-model ensemble reached .32384 AP and .27482 new AP from restored FP32 probabilities. No new mean surpassed it. Persistence scored .05974 AP and .21746 F1. Neighborhood logistic regression has archived .10333 AP and .04025 F1 at 0.5. Senan's reported .2755 new AP uses a different spread objective, distance input and precision policy. No controlled superiority claim applies to these comparisons.

![Paired differences](../../report/figures/phase7_feature_ablation/paired.png)

## What the previous campaign established

The project correctly used raw previous-zero eligibility for new-fire analysis, masked unknown outcomes, pooled average precision, strict checkpoint selection, explicit frozen BatchNorm semantics and precision-aware validation exports. It retained enough provenance to verify all 25 runs. The 25 best checkpoints restored to FP32 scores consistent with recorded metrics, and every converted FP16 score matched. The original handoff precision loses up to .00238 AP, material for small comparisons. Missing within-training duplicate counts, a one-epoch permutation shift between neighboring seeds, geographic uncertainty and optimization-dependent score scale complicate interpretation.

Five fresh seed-42 controls used historical settings. Remaining twenty are artifact-reproduced and deferred for fresh training. In the table, Δ compares a fresh AP-selected model with the same historical seed. Different stopping points are part of the historical policy.

|Model|Completed epochs|Best epoch|Fresh AP|Δ AP|
|---|---:|---:|---:|---:|
|U-Net|19|13|.31220|−.00238|
|ResNet scratch|15|9|.29697|+.00463|
|ResNet full|14|8|.29362|+.00597|
|SegFormer scratch|15|9|.19984|−.02070|
|SegFormer ImageNet|30|5|.25741|−.01198|

The largest discrepancy is scratch SegFormer. Its fresh early stop came six epochs after epoch nine and it issued zero alerts at 0.5. The historical model kept improving through epoch 29. Identical settings and seeds did not guarantee identical optimization. CUDA kernels were not forced deterministic. The available evidence does not isolate kernel variation from implementation revision or host state. Pretraining directions persisted on these fresh runs. See reproduction_report.md for precision, controls and rejected learning-rate interventions.

## Why U-Net remained competitive

The strongest clue was the historical small-tile AP gap of .09007 versus ResNet scratch, compared with only .01306 on larger tiles. Four pre-pooling skip paths in a symmetric architecture offer short local routes, while ResNet starts at half resolution and interpolates its final logits. Only the first U-Net skip operates on the full grid. Its center logit's 90% gradient-mass radius in the smoke probe was 4.24 pixels versus 18.60 for ResNet, 8.06 after reducing stride and 10.20 after removing the pool. This two-example probe follows one smoke-test optimization step on real fit inputs. It is a local sensitivity observation, not a trained effective receptive-field estimate.

On the terrain-grouped development split, removing the pool gained .00455 over ResNet, but reducing stem stride lost .00343. Neither reached U-Net (.38654). The results support testing spatial detail and contradict a simple monotonic resolution account. Decoder topology, normalization, training duration, representation and optimization remain entangled. The historical ResNet near-tie or slight advantage at far spread also argues against a single mechanism.

### Literature and design

The [30-paper matrix](literature_evidence_matrix.csv) and [review](literature_review.md) distinguish external evidence from design hypotheses. Huot et al. anchor the task. U-Net, ResNet, HRNet, FPN and DeepLab motivate local skips and the two sampling controls. SegFormer, MobileViT and UNetFormer motivate a local versus 64-token mixer comparison. Focal loss, AdamW, SGDR and focal calibration studies motivate recipe controls. Available observations do not support numerical wind transport or additional temporal inputs. Nested skip networks, full HRNet, large transformer encoders and extra loss families were deferred to limit search. Sentinel transfer remains excluded because release provenance cannot resolve spatiotemporal exposure or modality mismatch.

Nine internal pilot configurations used 12,203 fit tiles and 1,236 development tiles. Whole equal elevation grids stayed together. This prevents exact-pair overlap and does not prove geographic separation. Development includes only nine empty tiles, so its absolute AP is poorly comparable to other splits. The screening comparison was fixed at 1,905 updates. A separate 1,540-row assessment favored projection by .00246 AP (.35761 versus .35515) and .00084 new AP. No changes to ranking were made from this assessment.

The pointwise projection of two pooled fire maps scored .39012 AP on development. Persistence routing plus environmental modulation scored .38608, and combining it with the maps scored .38655. Eight-square attention scored .38200 versus .38822 for the local mixer. Thus attention lost .00622 despite nearly matched parameters. Neither the routing intervention nor its combination established an additional gain. Senan's prior density, distance, fusion and multiscale work informs these comparisons. No architectural novelty claim is warranted.

## Paired effects and duplication

Each confirmatory comparison used 6,552 updates, 209,664 presentations and all available indices. The same order was verified within model pairs. P2 adds 196 batches after fourteen complete permutations. The primary comparison fixes preprocessing. Native refits and follow-ups stay separate.

|AP difference|Seed 42|Seed 43|Seed 44|Mean|
|---|---:|---:|---:|---:|
|Projection minus U-Net, P1|+.00004|+.03386|−.00984|+.00802|
|Projection minus U-Net, P2|+.02442|−.01007|+.00503|+.00646|
|Projection minus direct, P1|−.00612|−.01190|−.01290|−.01030|
|Projection minus U-Net, P1 cosine|+.00362|+.00755|+.00039|+.00386|

**H1.** Excess copies contributed 11.15% of training positives on 2.83% of rows. This establishes disproportionate exposure. On a common full-training pass at the seed-42 terminal P1 checkpoints, those rows represented 10.14% of the absolute positive logit gradients for U-Net and 10.40% for projection, versus 8.49% and 8.54% of total BCE3 loss. The largest repeated group by positive loss started at row 1051 for both. The diagnostic sums unnormalized absolute derivatives with respect to logits at frozen weights. It does not identify cumulative parameter influence. See gradient_mass.csv.

**H2 and H3.** P2 minus P1 AP averaged +.01724 for U-Net and +.01568 for the projection. Their interaction was −.00155. For U-Net two seeds declined and one rose by .06862. All three projection seeds increased, but native normalization at seed 42 changed the projection by −.02454 and the control by +.00956. A distinct schedule of sample reuse and a small seed sample preclude identifying a general causal effect. P3 was deliberately omitted. Weighted loss and deletion can yield different batch statistics and optimizer moments.

**H4 and H5.** Endpoint scores favor the projection on average in both distributions. Only two of three AP differences are positive in each. P1 seed 43 had a control collapse without an increase in training loss. The projection's mean new AP gain was .00556 in P1 and .00610 in P2. Mean recall gains were .29 and .70 percentage points. P1 new AP decreased on two seeds. The nominal paired tile bootstrap 95% intervals for mean F1 difference were [−.00635, .00002] and [.00157, .00752]. These condition on trained seeds and ignore cross-tile dependence. They cannot support AP significance. Comparing best validation AP instead of endpoints changes the P2 direction (.31809 projection versus .32301 U-Net). This explicitly secondary result illustrates sensitivity to checkpoint selection.

**H6.** An additional same-feature direct concatenation control beat the projection on all P1 seeds, including new AP. It exceeded plain U-Net by .01832 AP and .02062 new AP on average. The largest effect comes from seed 43. This identifies direct neighborhood input as a useful replication question. It does not show that the projection creates the benefit. The control was added after internal selection. An exploratory extension repeated direct on P2 after seeing P1 outcomes. Its mean AP fell .00645 below U-Net and .01291 below projection. Against projection it lost on all P2 seeds. The reversal weakens a general feature claim. The separate cosine follow-up reduced baseline AP SD from .03172 to .00397. Its all-positive AP differences remain small, and its validation advantage was explored after seeing instability. Neither extension replaces the primary comparison.

**H7.** Exact input matches across splits were absent. Equal terrain covers 540 validation rows, but matching sparse masks do not establish chronology. On P2 the projection trailed on shared terrain (.3032 versus .3087), small tiles (.3745 versus .3815) and far spread (.1906 versus .1924), while leading on other terrain (.3158 versus .3073), larger tiles (.3190 versus .3115) and near spread (.3696 versus .3621). Incident independence and temporal leakage are both unproven. Detailed results include connected components, front, wind, vegetation and missingness in validation_strata.csv. The failure figure selects the maximum missed and false alert counts for a fixed seed for illustration only.

## Cost and reproducibility

On the RTX 5060 Laptop, B32 throughput was 5,593 tiles/s for U-Net, 5,429 for projection and 5,504 for direct input. CPU B8 throughput was 89.5, 86.7 and 86.3 tiles/s. The projection's GPU B1 latency rose about 4.4% and B32 allocated memory fell about 6.9 MiB. Small allocator differences are not evidence of a durable efficiency gain. The same-feature control was faster and ranked better in P1. At training B32 the seed-42 projection peaked at 3,708 MiB including cached tensors versus 3,702 MiB for U-Net. Throughput was 1,220 versus 1,264 tiles/s. The comparison uses resident eager forwards and the Phase 6C FP32 policy. No speed claim for BF16. Repeated B1 CUDA logits matched exactly. Maximum observed CPU versus GPU absolute logit error was .00905 across ten synthetic B1 checks.

Execution comprised 25 historical artifact replays plus 44 fresh trainings. These include five historical controls, nine screens, four internal recipe comparisons, twelve primary runs, two native-statistics checks, three direct ablations, six exploratory schedule checks and three additional exploratory P2 direct-input runs. All 71 selected tests passed. Training telemetry totals 8,638.56 s (2.40 of 12 hours), including 2,666.22 s for historical training and 5,972.34 s for Astra blocks. This counts validation inside blocks but excludes process startup, data staging, final scoring, separate inference, diagnostics and tests. The 44 new best and last checkpoint pairs were restored. The 481 protected file hashes matched again. No tests on the official split. See [reproduction commands](reproduction_commands.md), [preregistration](preregistration.md), [statistical assumptions](statistical_analysis.md), [limitations](limitations.md) and [results](../../results/phase7_feature_ablation/). Checkpoints, histories and prediction arrays remain in runs/phase7_feature_ablation. The final verification receipt records the preservation status. No upload, team calibration change or remote write occurred.

## Next scientific decision

Prioritize recovering date and incident identifiers, validating the sampling mechanism with dataset maintainers and assessing checkpoint stability on independently grouped data with additional seeds. Predefine the checkpoint estimand before any more architecture search. Keep the official split sealed and leave the frozen calibration process with Yaqub. The current findings support a methodological contribution and a negative architecture result.

**NO VERIFIED IMPROVEMENT**
