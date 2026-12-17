# V1 ensemble and graph experiments

## Fixed six-member ensemble

For each pixel, average all six sigmoid scores with equal weight before ranking. This is a different operation from averaging the six individual AP values. Both models use seeds 42–47. [Evaluation](wsts_v1_ensemble.py) verified each individual AP against the [prior matched experiment](wsts_v1_replication.md) before aggregation. No weights or thresholds were selected on evaluation data.

Primary AP-new pools pixels more than five pixels from a current detection and without a detection at that pixel in the preceding four days. Each row is evaluated separately.

| Sample | Mean individual V1 AP | Base ensemble | V1 ensemble | V1 ensemble vs base ensemble | V1 ensemble vs individual mean |
|---|---:|---:|---:|---:|---:|
| 2018 validation | .057229 | .056923 | .071259 | +25.19% | +24.52% |
| 2016 | .017483 | .016772 | .019193 | +14.43% | +9.78% |
| Original 2022 | .004612 | .003525 | .004709 | +33.57% | +2.09% |
| Additional 2022 | .006004 | .005042 | .006689 | +32.66% | +11.41% |
| Original 2023 | .017499 | .011694 | .020262 | +73.27% | +15.79% |
| Additional 2023 | .002274 | .002413 | .002464 | +2.13% | +8.37% |

On the 88 additional 2022 windows, primary recall at a 1% alert budget rose from 11.02% to 12.00%, while all-new AP fell from .063430 to .055321. On the 191 additional 2023 windows, the same recall rose from 11.29% to 12.31% and all-new AP rose from .194311 to .214173. The nearest-fire rule still scored higher on the primary 2023 subset (.002956). Original 2022 and 2016 had small declines in top 1% recall despite higher AP.

With 2,000 paired event resamples, the 95% percentile intervals for ensemble AP difference were [−.000544, +.017526] on additional 2022 and [−.000423, +.000661] on additional 2023. Both span zero. The additional 2022 events had already been used in the single-model replication. This analysis is a follow-up, with no new independent test. The ensemble costs six forward passes per example.

Run python -m docs.wsts_v1_ensemble using the original CUDA environment and checkpoints. [Full ensemble results](../runs/wsts_v1_ensemble/summary.json)

## Three separate changes to V1

The comparison below uses individual AP averaged over seeds 42–44. Each model used 95 training events, 566 windows and 680 optimizer steps per seed. The additional 2022 sample was excluded. The variants were trained independently.

- Adaptive uses learned soft weights over sums from the closest 1, 2, 4 and 8 occupied patches at each bottleneck location.
- Multiscale takes ranks 1, 2, 4 and 8 by distance, capping the last at the number available. At most four sources are used. This changes ranks, without fixed physical radii.
- Count adds 0.01 times smooth L1 between log(1 + count) values in the primary region. Expected count sums sigmoid scores after subtracting log(20) from logits to account for positive weighting. This is a training surrogate, without a separate inference head.

| Sample | V1 | Adaptive | Multiscale | Count |
|---|---:|---:|---:|---:|
| 2018 validation | .064098 | .048426 | .057251 | .058674 |
| 2016 | .016376 | .015508 | .015851 | .015695 |
| Original 2022 | .005154 | .003921 | .003731 | .003738 |
| Original 2023 | .016296 | .017413 | .017297 | .015919 |
| Additional 2023 | .002258 | .001960 | .002235 | .002410 |

No variant consistently improved primary AP. Retain the original V1 architecture. Use the six-model ensemble for offline ranking where six inference passes are affordable. Check on unused events before drawing broader conclusions.

Run python -m docs.wsts_v1_ablation followed by python -m docs.wsts_v1_ablation_eval. [Implementation](../src/models/v1_ablation.py) · [Results](../runs/wsts_v1_ablation/summary.json)
