# Ensemble value and inference cost

The frozen historical reference averages three Phase 4 focal U-Nets (42, 43, 44). The trio uses only historical seed 42, Phase 7 confirm_P2_density_bce3_constant_42 and ablate_P1_direct_bce3_constant_42. The Phase 7 members use terminal weights. T2 in a combination is seed 42. The three-seed T2 row uses 42–44. A1 denotes the 32,952-row seed-42 epoch-10 checkpoint. Every constituent has equal weight in FP32 probability space.

|Combination|AP|New AP|Recall 1%|F1 .5|GPU ms|CPU ms|M params|GPU MiB|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Historical three|.32384|.27482|29.82%|.16270|12.14|45.81|23.30|127.33|
|Historical trio|.32934|.28369|30.33%|.34234|12.49|46.92|23.30|127.35|
|T2 three|.32122|.27491|29.70%|.35707|12.28|45.95|23.30|127.33|
|Historical 42 + T2|.32455|.27845|29.62%|.33584|8.25|30.72|15.53|97.27|
|Density + T2|.32604|.28214|29.97%|.36415|8.33|32.85|15.53|97.10|
|Trio + T2|.33087|.28561|30.30%|.35037|16.67|61.91|31.06|156.51|
|Trio + A1|.33290|.28835|30.43%|.32325|24.81|57.40|27.03|141.60|

The A1 gate required correlation below .90 and at least 5,000 additional positive detections at 1%. Its correlation with the trio was .82870. The two shared 20,608 true detections, with 10,506 unique to the trio and 6,345 to A1. These sets use stable index order at tied scores. Averaging does not preserve the union of alerts. The resulting gain was .00356 AP, .00466 new AP and .10 percentage points of recall, with +12.32 ms GPU latency and lower F1. The diversity gate itself uses validation labels. All seven combinations are exploratory and no weights were fitted.

![Validation ranking and inference time](../../report/figures/phase10_final/ensemble_cost.png)

## Timing protocol

FP32 resident models, serial forwards including sigmoid and averaging, no loading or transfer. CUDA events after 20 warm-ups over 64 repetitions, CPU wall time over 15 after six warm-ups on four threads. Table shows batch-one medians and peak CUDA allocation, including resident tensors. Output checks against saved validation probabilities used 32 tiles. Maximum observed CPU versus GPU difference on the first tile was .000122 or less. No claim of bitwise equivalence across devices.

Standard U-Net was fastest on GPU among original FP32 batch-one forwards (4.11 ms). SegFormer scratch was fastest on CPU (13.50 ms) and tied pretrained SegFormer for smallest peak allocation (27.38 MiB). See the protected Phase 6C summary, filtering forward, batch one and FP32. The independent hybrid used 6.50 ms GPU and 26.78 ms CPU. In the current session earlier transfer U-Net used 4.12 ms GPU versus 4.13 for T2 and 4.18 for historical U-Net. These share the same architecture. Expanded A1 took 9.98 ms CPU and 11.88 ms GPU with 3,728,513 parameters and 33.19 MiB, the smallest allocation among current models. T2 has 7,765,633 parameters. Timing and allocator variability limit cross-session rankings. Cached training peaked around 3,680 MiB for T2 and 3,547 MiB for expanded A1 transfer, including training arrays. See [training instrumentation](segformer_comparison.md).

[Inference timings including larger batches](../../results/phase10_final/efficiency.csv) · [Members](../../results/phase10_final/ensemble_members.json) · [Correlations and detection overlap](../../results/phase10_final/complementarity.csv) · [Full scores](../../results/phase10_final/ensembles.csv) · [Earlier ensemble comparisons](../../results/phase10_final/ensemble_inventory.csv)
