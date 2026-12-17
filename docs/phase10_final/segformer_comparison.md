# Sebuhi’s expanded-data comparison

The supplied Ferid launcher ran unchanged. A1 starts from the cached ImageNet MiT-B0 with adapted 12-channel input and a fresh decoder. Initialization including decoder reproduced the original hashes. Only data and run paths changed. Seed 42, native 64 × 64 tiles, FP32, batch 32, zero loader workers, masked gamma-2 focal, shared AdamW learning rate .001 and decay .0001, no AMP, schedule or early stopping. The primary checkpoint maximizes validation AP across 30 epochs with the first maximum retained. Same 1,877 validation tiles in order. The ledger includes setup and monitoring for the expanded launcher.

|Training rows|Steps/epoch|Selected epoch (step)|AP|New AP|Recall at 1%|F1 at .5|Seconds|Tiles/s|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|14,979|468|9 (4,212)|.269386|.231932|26.81%|.07756|1,256.41|357.59|
|22,511|703|3 (2,109)|.261697|.222666|25.66%|.01536|1,440.70|468.44|
|32,952|1,029|10 (10,290)|.264662|.220623|26.27%|.09208|2,041.63|483.85|

Expansion versus original changed overall AP by −.004725 (−1.75%), new AP by −.011309 (−4.88%), recall by −.54 percentage points (−2.01%) and F1 by +.01452 (+18.72%). Versus the earlier mix the changes were +.002965 (+1.13%), −.002043 (−.92%), +.62 points (+2.40%) and +.07672 (+499.49%). The earlier near-zero F1 makes the relative increase especially misleading. The expanded model flags 10,635 pixels at .5 versus just 1,315 for the earlier mix. The higher F1 coexists with lower new-fire AP. FP16 export AP is .26454. Use FP32 as primary.

|Selected at .5|Precision|Recall|IoU|TP|FP|FN|False alerts/tile|
|---|---:|---:|---:|---:|---:|---:|---:|
|NDWS|.52351|.04188|.04035|4297|3911|98297|2.084|
|Earlier|.60684|.00778|.00774|798|517|101796|.275|
|Expanded|.49017|.05081|.04826|5213|5422|97381|2.889|

|Global budget|NDWS precision / recall / F1|Earlier|Expanded|
|---|---|---|---|
|0.5%|.43138 / .15768 / .23094|.40828 / .14924 / .21858|.41634 / .15218 / .22289|
|1%|.36675 / .26812 / .30977|.35095 / .25656 / .29642|.35936 / .26272 / .30353|
|2%|.29505 / .43141 / .35043|.28723 / .41997 / .34114|.28711 / .41980 / .34100|

[Full FP32 metrics](../../results/phase10_final/comparison.csv) include separate new-fire budgets and false alerts per tile. [Absolute and relative changes](../../results/phase10_final/relative_changes.csv) keep selected and final results separate. [Epoch history](../../results/phase10_final/history.csv) shows why the final checkpoint changes the interpretation.

![AP and fixed F1 by update](../../report/figures/phase10_final/convergence.png)

## Matched updates

Each entry below uses a single fixed endpoint. Values are AP / new AP / global recall at 1%. The original ends at 14,040, earlier mix at 21,090 and expanded mix at 30,870. No extra original or earlier run was made to reach 30,870.

|Updates|NDWS|Earlier mix|Expanded mix|
|---:|---|---|---|
|14,040|.22816 / .18075 / .25515|.23396 / .18267 / .25171¹|.23725 / .19445 / .24294¹|
|21,090|.21460 / .16594 / .24671¹|.21550 / .16834 / .24038|.23003 / .18040 / .24630¹|
|30,870|—|—|.23319 / .18370 / .25445|

¹ Separate continuations. We copied complete epoch 13 and 20 checkpoints without changing the launcher and restored weights, optimizer and RNG. We advanced by 663 and 510 batches respectively. We replayed these saved partial endpoints exactly. Continuing to the next epoch boundary differed from the launcher by −.000994 and −.001083 AP. The cause is unresolved. These are approximate controls for the unobserved trajectory. Earlier Phase 9 also showed imperfect continuation agreement. See [Phase 9 checks](../../results/phase9_firecomp/fork_check.json) and [expanded continuations](../../results/phase10_final/forks.csv). The first replay check required normalizing integer histogram keys through JSON serialization. The checkpoint tensors were unchanged.

At 14,040 updates expanded AP exceeds NDWS by .00910 but recall is lower by 1.22 points. At 21,090 expanded AP exceeds the earlier mix by .01453 and recall by .59 points. These single-seed contrasts compare source mixtures at the same update count. The 30-epoch runs instead present roughly the same NDWS count (449,280 / 449,081 / 449,048), adding 0 / 225,799 / 538,792 supplemental presentations. The expanded run drops 24 rows per shuffled epoch. All 17,973 supplemental rows appear 28–30 times. Additional updates, validation timing and source composition all matter.

Original A1 provenance records 238.57 MiB allocated GPU peak, 288 MiB reserved and 4,752.75 MiB host peak working set. The earlier launcher lacked comparable peak telemetry. [External samples](../../results/phase10_final/resource.csv) during the expanded run peaked at 433 MiB whole-device usage and 6.57 GiB maximum Python peak working set. Sampling approximately every 12 seconds can miss transients and includes other processes. Those measures cannot establish a change in model memory.
