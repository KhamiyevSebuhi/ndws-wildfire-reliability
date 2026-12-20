# Phase 9 • Does supplemental mask training improve NDWS predictions?

**PROMISING BUT INCONCLUSIVE.** Keep the team's frozen evaluation unchanged. The requested SegFormer run lowered selected AP. For U-Net, pretraining followed by NDWS fine-tuning improved overall and new-fire AP on all six matched seeds. Only the first three met the registered magnitude criterion. A shorter NDWS-only control narrowed the gain. This is a recipe observation on reused validation, with no demonstrated advantage over the historical selected Standard U-Net.

[Recovery](recovery.md) · [Phase 8 report](../phase8_multistream/final_research_report.md) · [package](package_audit.md) · [data audit](mixed_integrity.md) · [registered design](preregistration.md) · [secondary design](secondary_registration.md) · [reproduction](reproduction_commands.md) · [figures](../../report/figures/phase9_firecomp)

## Requested comparison first

The untouched Ferid launcher used the existing A1 YAML with only the two paths changed. Seed 42, pinned ImageNet MiT-B0 with 12-channel projection, native 64-square inputs, unweighted masked gamma-two focal loss, AdamW .001, decay .0001, FP32, no AMP, batch 32, no workers, no early stopping or schedule. All 30 validation looks were available in both arms. The first maximum AP selected the checkpoint. The mixed run used 449,081 NDWS and 225,799 FireComp presentations after batch truncation. The 1,877-tile validation was identical. Raw previous zero defines a new-fire candidate. Invalid next-day targets never count.

| Arm | Updates | Selected epoch | Overall AP | New AP | F1 at .5 | Global recall at 1% |
|---|---:|---:|---:|---:|---:|---:|
| Original A1 | 14,040 | 9 | .269386 | .231932 | .07756 | 26.81% |
| Mixed A1 | 21,090 | 3 | .261697 | .222666 | .01536 | 25.66% |

At .5, the original logged 4,297 TP, 3,911 FP and 98,297 FN. Precision .52351, recall .04188, IoU .04035 and 2.084 false alerts/tile. Mixed logged 798 TP, 517 FP and 101,796 FN. Precision .60684, recall .00778, IoU .00774 and .275 false alerts/tile. Precision increased while predicted positives dropped sharply. Previous-positive AP changed .40005 → .39715. Brier worsened .01550 → .01734. FP16 export AP was .269283 and .261545. The primary FP32 probabilities replayed and cast to the exact exports.

| Pooled alerts | Original precision / recall / F1 | Mixed precision / recall / F1 |
|---|---|---|
| 0.5% | .43138 / .15768 / .23094 | .40828 / .14924 / .21858 |
| 1% | .36675 / .26812 / .30977 | .35095 / .25656 / .29642 |
| 2% | .29505 / .43141 / .35043 | .28723 / .41997 / .34114 |

See [primary replay](../../results/phase9_firecomp/primary.csv) for independent new-candidate budgets, fixed-threshold counts and budget-specific false alerts per tile. Archived selected A1 seeds 42–44 averaged .26283 AP, .22235 new AP and 26.12% recall. The mixed arm is one seed.

## Equal updates and optimization

Equal epochs give 703 versus 468 updates each, or 50.21% more. The selected checkpoints correspond to 2,109 mixed versus 4,212 original updates. Training loss kept falling after validation AP peaked. No terminal result below was chosen by validation.

| Terminal comparison at seed 42 | Presentations | AP | New AP | Recall at 1% |
|---|---:|---:|---:|---:|
| NDWS 14,040 | 449280 | .22816 | .18075 | 25.52% |
| Mixed fork 14,040 | 449280 | .23396 | .18267 | 25.17% |
| NDWS extended 21,090 | 674880 | .21460 | .16594 | 24.67% |
| Mixed 21,090 | 674880 | .21550 | .16834 | 24.04% |

The non-invasive epoch 19 copy restored optimizer, network, RNG and exact epoch permutation. The fork stopped after another 683 updates. Advancing 20 more yielded .235701 AP against .235781 recorded. A separate uninterrupted reproduction of that epoch started from matching epoch-19 AP and order, yielded .234617 at step 14,040 and .236136 at epoch end. The two step-14,040 predictions differed by .00229 mean absolute probability (max .08349). Deterministic GPU algorithms were disabled in the original policy. The divergence is consistent with training variability, with no established unique cause. F2 is a resumed matched-budget estimate. It cannot reconstruct the exact missing step of the original run. Both estimates fall short of +.010. The NDWS extension retained original optimizer state and epoch seeds while caching normalized samples. There is no basis for attributing equal-epoch differences solely to FireComp.

## Pretraining and attribution

F3 uses 4,680 fire-only steps followed by the last 20 original epochs. All parameters and AdamW moments transfer. Environmental stem weights initially see zeros. During fine-tuning they receive measured inputs. No normalization refit or BN reset. The observed .00264 AP gain vs terminal F0 included two positive pairs and slightly lower mean recall. Original epoch sampling intentionally preserves the historical seed-plus-epoch overlap. New fire-only permutations use distinct seed tuples.

The scratch U-Net has 7,765,633 parameters, a binary previous channel, positive BCE multiplier 3 and 14 cosine blocks of 468 steps. Transfer replaces the first 2,184 updates with 69,888 supplemental presentations. Both arms use the identical final 139,776 NDWS presentations, weights at initialization, block schedule and optimizer policy. The Phase 7 sampler seeds by run and epoch. This comparison changes data exposure, with no architectural change.

| Fixed terminal model | Seeds | AP ± sample SD | New AP | F1 | Recall at 1% |
|---|---|---:|---:|---:|---:|
| A1 NDWS | 42–44 | .22227 ± .00536 | .17455 | .12944 | 24.55% |
| A1 transfer | 42–44 | .22490 ± .01060 | .17849 | .12702 | 24.44% |
| U-Net NDWS | 42–44 | .29660 ± .00284 | .24648 | .34655 | 28.53% |
| U-Net transfer | 42–44 | .30764 ± .00523 | .25855 | .34618 | 28.79% |
| U-Net NDWS | 101,202,303 | .30071 ± .00539 | .25063 | .34468 | 28.71% |
| U-Net transfer | 101,202,303 | .30388 ± .00458 | .25587 | .34827 | 28.78% |
| Neutral NDWS prefix | 42–44 | .29767 ± .00891 | .24868 | .34525 | 28.38% |
| Interleaved same batches | 42–44 | .28518 ± .00437 | .23213 | .32692 | 27.69% |
| Short NDWS suffix | 42–44 | .30378 ± .01364 | .25344 | .35007 | 28.35% |

Primary gains were .01104 AP, .01206 new AP and .257 percentage points recall. Additional seeds gained .00316 AP, .00524 new AP and .068 points recall. Only one extra seed improved recall. The six-pair descriptive AP gain is .00710. A post-hoc paired tile bootstrap with 2,000 draws (seed 812) holds ranking and 1% global alert allocation fixed. Conditional recall difference limits were [−.00310,.00800] and [−.00512,.00692]. Both include zero. Tile dependence and validation reuse remain. The intervals do not account for training-seed or selection uncertainty.

The primary transfer cohort beat a neutral NDWS prefix by .00998 AP, winning two pairs. It beat interleaving by .02246 on the identical source batches. Against scratch training on just the final 4,368 NDWS updates at corresponding rates, transfer gained .00386 on average but won only one pair. Reduced NDWS exposure and order remain credible explanations. No result satisfies all project aspirations. Further proportion sweeps, explicit availability features, distillation and separate fire branches were deferred because the matched signal weakened and further validation reuse would make interpretation harder.

[Every endpoint](../../results/phase9_firecomp/all_runs.csv) · [paired effects](../../results/phase9_firecomp/paired.csv) · [means](../../results/phase9_firecomp/multiseed_summary.csv) · [protocol criteria](../../results/phase9_firecomp/effects.csv) · [source diagnostics](source_domain_analysis.md) · [spatial reliability](spatial_failure_analysis.md).

## Ensembles, cost and recommendation

The archived trio averages FP32 probabilities of seed-42 historical focal U-Net, P2 density projection and P1 direct concatenation (Phase 7 terminal). It reproduced .329342 AP, .283692 new AP and 30.33% recall. Historical U-Net across seeds gives .323840. The historical seed 42 plus density pair gives .32513. Adding mixed A1 to the historical seed ensemble at equal family weights reduced AP to .31706. The two selected A1s alone average .27713, with correlation .91484 and 7,279 original-only versus 6,094 mixed-only positive hits at 1% using stable index ties. Three-seed U-Net transfer averaging reached .31775 vs .31368 for its control while recall fell 29.70% → 29.48%. All ensemble estimates are separate exploratory results.

On the RTX 5060 Laptop, median batch-one latency for original / mixed A1 was 11.80 / 11.82 ms GPU and 9.89 / 9.56 ms CPU. A1 has 3,728,513 weights and used 33.19 MiB GPU allocated in the inference benchmark. U-Net transfer took 4.20 / 15.00 ms GPU / CPU. Its three-member average took 12.42 ms GPU. The archived trio took 12.67 ms GPU, 45.31 ms CPU and 127.35 MiB allocated, with three forwards. Timings use resident models, warmup and synchronized CUDA events or wall timing. See [timing and storage](../../results/phase9_firecomp/efficiency.csv), [U-Net ensembles](../../results/phase9_firecomp/u_efficiency.csv) and [pair diagnostics](../../results/phase9_firecomp/complementarity.csv). Cached F3 and U-Net transfer seed 42 peaked at 4,849 and 4,978 MiB including staged data. Original A1 took 1,256.41 s and mixed launcher 1,440.70 s including setup. The unchanged launcher did not log training peak memory. The two-source smoke peak was 239 MiB. Continuation timings in the CSV are incremental.

No team evaluation changes recommended. Preserve the original workflow. If a separate future validation cohort becomes available, prioritize incident/time grouping, the same U-Net transfer and shorter controls, and outer-region alert allocation. Spatial recall regressed on outer new-fire pixels despite improved within-region AP. No official test, calibration fit or remote write occurred.

## Verification and accounting

The original, Phase 7 and Phase 8 inventories all reverified. The 91-test suite passed after adding the missing test package marker. The registry covers three archived A1 baselines and 27 new jobs, including continuations, plus a separate epoch replay logged in the ledger. All 34 reported FP32 endpoints were independently replayed. Checkpoint replay and new training reproducibility are different checks. Phase 7 used 8,638.56036 s, Phase 8 used 14,773.55397 s and Phase 9 used 7,440.43191 s. Total recorded 30,852.54624 s, with 12,347.45376 s nominally left and 12,227.45376 s after 120 s contingency. This is wall-time accounting for GPU training jobs, excluding standalone analysis, data staging and inference benchmarks.

[Ledger](../../results/phase9_firecomp/ledger.json) · [verification](../../results/phase9_firecomp/verification_receipt.json) · [registry and hashes](../../configs/phase9_firecomp/registry.json) · [contributions](contribution_record.md) · [teammate message](message_az.md). Private local handoff at handoff/phase9_sebuhi and handoff/ferid_segformer_firecomp_results.zip. No datasets or model states in the ZIP.
