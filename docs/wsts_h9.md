# H9 Sparse point refinement

This single-pass PointRend-inspired head adds 1,633 parameters. At training and evaluation it takes the 5% of pixels per window nearest zero in weighted-logit space. The shared MLP consumes first encoder features, last decoder features and the original logit. A zero-initialized final layer adds a residual at these locations. Selection is a heuristic for uncertainty. This implementation does not perform iterative subdivision.

Use the same fixed-band backbone and 566 training windows from 95 events, batch 8, 680 updates, cosine decay and dropout 0.15. Select maximum 2018 validation AP within 5% of minimum weighted BCE. Archive is the retained model. Standard uses matched H5 unaveraged reruns. Disabled turns off point corrections on the selected H9 checkpoint with all other weights fixed. This isolates the inference change only.

AP-new covers valid new pixels beyond five pixels from today's fire with no detection there in the prior four days. A and B ensemble predictions for seeds 42-44 and 45-47 separately. All cohorts are reused development data.

## Additional 2023 means over A and B

| Metric | archive | standard | disabled | point |
|---|---|---|---|---|
| ap | 0.0026834 | 0.0023960 | 0.0026725 | 0.0019190 |
| hits | 118.5 | 108.0 | 109.0 | 98.5 |
| edge_hits | 115.5 | 106.0 | 105.5 | 97.5 |
| far_hits | 4.5 | 4.0 | 3.5 | 2.5 |
| false_alarms | 29856.5 | 29867.0 | 29866.0 | 29876.5 |

191 windows contain 877 positives including 805 boundary positives. Count hits within the same top 29,975 alerts. Far hits are beyond 15 pixels. A boundary positive lacks a fully positive 3 by 3 neighborhood on the target raster. Unknown neighbors and image borders can contribute to this proxy.

## AP by cohort

| Cohort | Group | archive | standard | disabled | point |
|---|---|---|---|---|---|
| 2023_remaining | A | 0.0027736 | 0.0024338 | 0.0026843 | 0.0019480 |
| 2023_remaining | B | 0.0025932 | 0.0023582 | 0.0026608 | 0.0018900 |
| 2023_original | A | 0.0222648 | 0.0191264 | 0.0186304 | 0.0176712 |
| 2023_original | B | 0.0179772 | 0.0192555 | 0.0159663 | 0.0143104 |
| 2022 | A | 0.0039183 | 0.0040997 | 0.0044402 | 0.0038529 |
| 2022 | B | 0.0039442 | 0.0037661 | 0.0038121 | 0.0033676 |
| 2016 | A | 0.0184809 | 0.0182632 | 0.0184870 | 0.0175222 |
| 2016 | B | 0.0179601 | 0.0173437 | 0.0177569 | 0.0164493 |
| validation | A | 0.0714207 | 0.0749000 | 0.0553758 | 0.0537307 |
| validation | B | 0.0675776 | 0.0607198 | 0.0696271 | 0.0715298 |

## Additional 2023 paired AP differences, point minus control, 95% intervals from 2000 event draws

| Group | archive | standard | disabled |
|---|---|---|---|
| A | -0.0013121 to -0.0002055 | -0.0008473 to +0.0003853 | -0.0012483 to -0.0002643 |
| B | -0.0012610 to -0.0003036 | -0.0008561 to -0.0001693 | -0.0014371 to -0.0002729 |

## Held events with seed 48

| Metric | archive | standard | disabled | point |
|---|---|---|---|---|
| ap | 0.032599 | 0.029819 | 0.031883 | 0.030846 |
| macro | 0.047383 | 0.047704 | 0.046659 | 0.045227 |
| hits | 3466 | 3492 | 3416 | 3283 |
| edge_hits | 1873 | 1863 | 1786 | 1754 |
| far_hits | 177 | 196 | 89 | 112 |
| false_alarms | 83651 | 83625 | 83701 | 83834 |

Macro weights three folds equally. AP pools predictions from all three.

## Individual mean AP and late divergence

| Arm | Seeds flagged | Folds flagged | Selected train | Selected val | Last train | Last val |
|---|---|---|---|---|---|---|
| standard | 43, 44, 45, 47 | 2 | 0.068949 | 0.064257 | 0.069823 | 0.063847 |
| point | 43, 44, 45, 47 | 2 | 0.065352 | 0.061444 | 0.068407 | 0.059292 |

Flag a rising training AP with falling validation AP or falling training BCE with rising validation BCE at the last interval. The four checks provide limited resolution. Validation is used for selection.

Reproduce with existing controls using python -m docs.wsts_h9, python -m docs.wsts_h9_eval and python -m docs.wsts_h9_report. See [curves](../runs/wsts_h9/training.json) and [scores](../runs/wsts_h9/results/).

## Decision

Retain archive. On additional 2023, AP fell 28.5% relative to archive. Both paired intervals against archive and against the disabled head fall below zero in both seed groups. Boundary hits fell and false alarms grew at fixed budget. Disabling the residual improved AP in every non-validation cohort in both groups. Late warning counts match standard. These findings apply to this single-pass design. Keep H10 on the original backbone.
