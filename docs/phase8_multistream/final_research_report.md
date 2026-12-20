# Phase 8 • Task separation and environmental conditioning

**NO VERIFIED IMPROVEMENT.** Keep the historical Standard U-Net as reference. Across 51 training jobs, development gains reversed after full refitting. Reused validation supports exploratory comparisons only. The limiting problems were poor transfer of development choices, late ranking degradation despite falling training loss and missed new detections. Evidence cannot identify an irreducible ceiling.

## Reused validation

Means over separate models, each with seeds 42, 43 and 44. Recall uses a 1% global budget. GPU columns give median milliseconds and peak allocated MiB at batch one for the same architecture, using P1 timings for P2 and long control timings for the short control. See [full timings and training peaks](../../results/phase8_multistream/efficiency_summary.csv). Historical weights were selected on validation. All new results use fixed endpoints.

| Model | Protocol | Seeds | Mean AP | New AP | F1 at .5 | Recall | Parameters | GPU ms | Peak MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Historical U-Net | Original | 42–44 | .31232 | .26285 | .17129 | 29.09% | 7765633 | 4.57 | 50.84 |
| Short raw U-Net | P1 | 42–44 | .30400 | .25461 | .35449 | 29.08% | 7765633 | 4.68 | 50.84 |
| Selected U-Net | P1 | 42–44 | .28613 | .23574 | .33521 | 28.09% | 7765633 | 4.68 | 50.84 |
| EMS | P1 | 42–44 | .28391 | .23182 | .33376 | 28.29% | 7772637 | 6.24 | 51.84 |
| Mixer | P1 | 42–44 | .28667 | .23601 | .33261 | 28.06% | 7772781 | 6.32 | 52.03 |
| PE secondary | P1 | 42–44 | .28116 | .23381 | .33222 | 28.20% | 7945379 | 6.55 | 51.53 |
| Capacity secondary | P1 | 42–44 | .28320 | .23360 | .33269 | 28.05% | 7945657 | 5.04 | 51.53 |
| Binary secondary | P1 | 42–44 | .29059 | .23982 | .33584 | 28.47% | 7765633 | 4.96 | 50.84 |
| Selected U-Net | P2 | 42–44 | .29897 | .24987 | .34477 | 29.08% | 7765633 | 4.68 | 50.84 |
| EMS | P2 | 42–44 | .29197 | .24050 | .34127 | 28.52% | 7772637 | 6.24 | 51.84 |

## Findings

Long cosine BCE3 with refreshed EMA won development. The short raw control won all three full P1 pairs. The combined change cost .01787 AP. The experiment cannot isolate averaging from schedule length on P1. Higher threshold F1 than historical does not establish superior ranking.

EMS gained .01726 development AP. It lost .00222 on P1 and .00700 on P2. Its P2 new-fire loss .00937 exceeded .005 tolerance. Deduplication raised the same recipe's AP for both families, yet their relative ordering held. No feature was added. Binary encoding slightly improved mean AP but lost small-fire AP. Neither explicit routing nor environmental grouping earned a recommendation. No model reached .34 AP, .29 new AP or 34% recall. Individual runs and strata are in [refit_strata.csv](../../results/phase8_multistream/refit_strata.csv).

P2 EMS improved small-tile AP from .38782 to .39254 and persistence AP from .47397 to .47788 while near spread fell .36949 to .35695. On P1 the short control had .17993 far AP versus .15687 long, despite small-tile AP .36808 versus .38255. The selected P1 U-Net processes about 1,251 training tiles/s, EMS 1,047 and PE 888. None of these specialists improve the AP and latency trade-off over the short control. Seed averaging helps but the strongest new ensemble (.31672) falls short of the existing .32384. The archived heterogeneous trio reached .32934.

## Evidence and decision

[Optimization](optimization_study.md) · [ablations](ablation_analysis.md) · [uncertainty](statistical_analysis.md) · [ensembles](ensemble_analysis.md) · [limits](limitations.md) · [figures](../../report/figures/phase8_multistream) · [recovery](../phase9_firecomp/recovery.md) · [commands](reproduction_commands.md).

Phase 8 consumed 14,773.554 s (4.104 h). With Phase 7 the remaining pre-FireComp allowance was 19,787.886 s. All 59 endpoints restored with zero FP32 prediction error and 118 checkpoints were hashed. No test split or remote write. Future evidence should come from prospectively grouped incident/time data and a fixed shorter schedule. Avoid further tuning against this validation population.
