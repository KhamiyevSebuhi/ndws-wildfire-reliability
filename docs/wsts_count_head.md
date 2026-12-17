# H2. Predict count and distribute it over distant pixels

Keep the frozen five-day reference. AP improved on two of four development cohorts. Top 1% recall fell on all four.

Run python -m docs.wsts_count_head with CUDA, the original caches, checkpoints and window audit JSON. [Code](wsts_count_head.py) and [per-seed metrics](../runs/wsts_count_head/summary.json).

For each seed (42, 43, 44) fit a log-link Poisson regression on standardized spatial mean and maximum bottleneck features from the frozen U-Net. The target counts next-day detections more than five pixels from current fire without a detection at the same location in the four preceding days. Include zero-count windows. Fit on the same 566 windows from 95 events. Select L2 penalty by pooled out-of-fold mean Poisson deviance with five event-grouped folds. All seeds selected 100, the largest tested. Only the readout was cross-validated. The backbone had previously trained on all training events.

Divide each eligible score by the sum of eligible scores in its window. Unit uses this normalized map directly. H2 multiplies it by predicted count capped at eligible area. Other pixels retain baseline scores. These are ranking scores, not calibrated probabilities. No H1 gate or test-based tuning was used.

| Cohort | Base AP | Unit AP | H2 AP | H2 seeds beating base | Top 1% recall, base to H2 |
|---|---:|---:|---:|---:|---:|
| 2018 validation | .049349 | .009199 | .070654 | 2/3 | 34.01% to 34.81% |
| 2016 | .014655 | .014654 | .012337 | 0/3 | 7.60% to 5.99% |
| 2022 | .003158 | .002771 | .003440 | 3/3 | 12.19% to 12.04% |
| Original 2023 | .010346 | .007167 | .010948 | 2/3 | 23.80% to 22.31% |
| Additional 2023 | .002369 | .003394 | .002319 | 1/3 | 13.15% to 11.78% |

On the additional 191 windows H2 predicted 9.81 detections per window on average against 4.59 observed. In 2016 it predicted 21.99 against 63.57. Differences in average scale alone do not explain within-cohort AP since uniform scaling preserves rank. On the additional sample the paired 95% percentile interval for H2 minus baseline was [-0.000469, +0.000480] and against unit mass was [-0.002309, -0.000109]. Both used the same 2,000 event resamples across seeds with no undefined replicates. These cohorts have been examined repeatedly.
