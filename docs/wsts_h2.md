# H2 historical fire graph

Keep the frozen fixed-band reference. A small AP gain over base did not beat the matched current-source control on pooled event folds or additional 2023. The intended distant retrieval benefit did not replicate.

## Design

[HistoricalGraph](../src/models/historical_graph.py) retains all current-source messages. The extra branch retrieves up to four nearest occupied 8×8 patches of past detections inactive today. Its control retrieves current patches instead. Both use the same frozen source and destination embeddings, edge MLP and projection as the base, with zero wind input to the extra edge network. No historical wind was inferred. The extra message is enabled when all four pixels around the destination patch center are beyond five pixels of current detections. This test is distinct from the pixel scoring mask. A zero-initialized 16-to-1 convolution followed by tanh scales the extra message. No age encoding yet.

Only 17 parameters learned. All 18 selected checkpoints retained identical pretrained tensors including BatchNorm statistics. Extra training used weighted BCE, AdamW, cosine scheduling, batch 8 and up to 168 steps, scaled by training windows in event folds. Four checks, patience two, select 2018 AP within 5% of minimum validation BCE. No dropout in the frozen backbone. H2 has extra training compared with the original reference. The current-only control matches the adaptation budget.

## AP-new beyond five pixels without detection there over the previous four days

Each development cell gives seeds 42–44 / 45–47. Reused cohorts limit generalization claims.

| Group | Base | H2 | Current-only extra branch |
|---|---:|---:|---:|
| 2018 validation | .071421 / .067578 | .071679 / .067719 | .071551 / .067675 |
| Additional 2023 | .002774 / .002593 | .002814 / .002607 | .002844 / .002626 |
| Original 2023 | .022265 / .017977 | .022499 / .017999 | .022248 / .017946 |
| 2022 | .003918 / .003944 | .003651 / .003928 | .003909 / .003948 |
| 2016 | .018481 / .017960 | .018499 / .017921 | .018155 / .017782 |

Additional 2023 has 191 windows. Of 29,975 global alerts, base to H2 hits changed 113 to 118 and 124 to 125. The control matched both H2 counts. Beyond 15 pixels hits remained 4 and 5 out of 389. Paired 2,000 event bootstrap 95% intervals for H2 minus base AP were [-.0000223, .0000943] and [.0000038, .0000254]. The second interval is positive but the current-source control scored higher. In 2016 hits beyond 15 fell from 20 to 13 in the first triple, staying at 15 in the second.

## Event folds

The same seed 48 backbones and held-out incidents as H1. Each of 95 events scored once across 566 windows. Both arms use only the backbone training events for gate fitting.

| AP-new | Base | H2 | Current control |
|---|---:|---:|---:|
| Fold 1 | .033582 | .033579 | .033601 |
| Fold 2 | .093665 | .093675 | .093660 |
| Fold 3 | .014902 | .015072 | .015192 |
| Mean | .047383 | .047442 | .047484 |
| Pooled | .032599 | .032791 | .033015 |
| Excluding largest positive event | .025997 | .026153 | .026328 |

Pooled top 1% hits rose from 3466 to 3472, with 177 to 176 beyond 15. Within-zone AP beyond 15 fell slightly on each fold individually despite a small pooled increase. The terminal H2 pooled AP was .032795.

## Overfitting

The final-interval screen flagged seed 42 only for H2 and seeds 42 and 45 for the control. H2 validation BCE rose from .132940 to .132941 as training BCE decreased. Seed 42 stopped at step 126, selecting 42. Selected H2 steps were 42, 84, 168, 42, 168, 168. One of three H2 fold fits also flagged a tiny BCE divergence. No strong sustained overfit signal from adapting the gate. This check cannot clear the pretrained model of overfitting. The larger concern is inconsistent transfer and lack of history-specific benefit.

Run python -m docs.wsts_h2 then python -m docs.wsts_h2_eval with the prior graph and fold checkpoints. [Training](../runs/wsts_h2/training.json), [folds](../runs/wsts_h2/cv.json), [first group](../runs/wsts_h2/evaluation_0.json), [replication](../runs/wsts_h2/evaluation_1.json).
