# Where does distant-fire ranking fail?

Keep the five-day U-Net as the control. First test a learned window-level risk correction. The same network can localize positives reasonably relative to distance inside a window while assigning incomparable scores across windows. The evidence below motivates this hypothesis without establishing a cause.

## Frozen-model experiment

Run `python -m docs.wsts_window_audit` from the repository root with the [benchmark](experiment_results.md) caches and weights. [Code](wsts_window_audit.py) · [Three individual seeds and counts](wsts_window_audit.json) · [Geometry and time audit](wsts_new_evidence.md).

The primary mask is unchanged. A valid pixel must be more than five pixels from today's observed fire and free of detected fire at that location on the preceding four days. We pool all eligible pixels across windows for AP-new, then average AP across seeds 42, 43 and 44. Candidate eligibility at inference uses input days only. Here the loader masks current fire in the target. Do not use future observation coverage to normalize scores in deployment.

For each window let S be the sum of the U-Net sigmoid scores on eligible pixels. Divide each score by sqrt(S) or S. Both transformations preserve the within-window order. They change the ranking between windows and do not yield calibrated probabilities.

| Sample | Positive windows | Distance | U-Net | Divide by sqrt(S) | Divide by S |
|---|---:|---:|---:|---:|---:|
| 2016 | 90/164 | .011363 | .014655 | .016962 | .014654 |
| 2022 | 31/84 | .001696 | .003158 | .003168 | .002771 |
| Original 2023 | 60/133 | .003410 | .010346 | .008697 | .007167 |
| Additional 2023 | 60/191 | .002956 | .002369 | .002917 | .003394 |

On the additional sample all three seeds improve with unit mass. The mean gain is 43.2% relative, just 0.001025 absolute. The original 2023 sample loses 30.7%. Never choose the exponent by test cohort.

| Sample | Mean within-positive-window AP, distance | Same, U-Net | Share of U-Net top 1% alerts in windows without target positives |
|---|---:|---:|---:|
| 2016 | .037749 | .060918 | 19.8% |
| 2022 | .016660 | .034112 | 30.0% |
| Original 2023 | .017832 | .049681 | 33.9% |
| Additional 2023 | .025125 | .040809 | 59.5% |

Within-window AP gives each positive window equal weight and omits empty windows. It cannot replace pooled AP. Top 1% uses floor division and arbitrary ties at the cutoff. In the additional sample 21 of 37 events contribute positives, with 397 of 877 in three events. Prevalence is 877/2,997,507 or 0.0293%. Only 380 positives lie at distances (5,10]. These are detections, and their connection to a specific fire front is unknown.

## Ordered experiments

1. **Separate window risk and location.** Start with a frozen encoder, pool bottleneck mean and max, and add one linear head for any primary positive (BCE). Add its log probability to the log pixel score with a validation-selected weight including zero. Compare against a logistic model using only today's active count, recent count changes and wind. All windows train the presence classifier. Check its AP against window prevalence. A constant scalar applied to every window cannot repair a ranking.
2. **Predict expected count and location separately.** If the first head helps, estimate positive count conditional on presence with a log link and zero-truncated count likelihood or a positive-window mean regression. Rank pixels by presence probability × conditional expected count × normalized spatial score. Ablate the count term. Unlike the [NDWS auxiliary count experiment](ndws_experiments.md), the predicted count directly adjusts ranking in the distant region. [EncNet](https://openaccess.thecvf.com/content_cvpr_2018/papers_backup/Zhang_Context_Encoding_for_CVPR_2018_paper.pdf) motivates presence supervision. [Spatial point processes for fixation prediction](https://arxiv.org/abs/1207.2370) motivate separating spatial density from intensity. This combination is a project hypothesis.
3. **Recover missing source context.** First compute full-raster distance, then change wind alignment separately. Compare on both frozen and strict masks per the [geometry audit](wsts_new_evidence.md). Next test observation hour only if encoding is verified. Compare with shuffled time. Keep the binary history.
4. **Represent evolution explicitly.** Encode each of five ordered binary fire maps with shared weights. Compare temporal mean, concatenation with 1×1 projection and ConvGRU at one bottleneck scale with similar parameter counts. Keep today's distance and wind separate. Reverse day order as a diagnostic. [ConvLSTM](https://arxiv.org/abs/1506.04214) and [NowcastNet](https://www.nature.com/articles/s41586-023-06184-4) model precipitation evolution. [AFSeq and UTAE-AR](https://arxiv.org/abs/2610.38086) report recurrent decoding for wildfire. Our one-step test is an adaptation. Audit event overlap before considering AFSeq pretraining.
5. **Sparse source-to-target graph.** Inspired by [GraphCast](https://arxiv.org/abs/2212.12794), pool active source patches and connect each coarse destination to up to four nearby sources. Use displacement, distance and wind projection as edge features in a single PyG MessagePassing layer with gated sum, no bipartite self-loops and a zero-initialized residual projection. Compare against one nearest source and a matched local convolution. Recompute edges per sample. This tests learned competition among sources beyond the [fixed wind channel](wsts_learning_curve.md). Only pursue after simpler controls.

## Selection protocol

Preserve the 95 training events, 566 windows and three paired seeds. For training from scratch match 680 updates. For frozen probes disclose separate fitting costs and use event-grouped out-of-fold scores if fitting a second stage on predictions. Tune on development data only. Never split overlapping days randomly. Compare with both distance and U-Net. Report pooled AP-new first, precision and recall at a 1% alert budget, and all-new AP as a guardrail. [WildfireSpreadBench](https://arxiv.org/abs/2609.22191) reports metric-dependent model rankings on a different target.

Resample whole events with replacement within cohort, reuse sampled IDs across variants and seeds, and recompute pooled AP differences for 2,000 replicates. Report percentile intervals and any undefined replicates. Do not treat seeds or pixels as independent events. Require a positive paired change across development cohorts before replacing the baseline and confirm on disjoint unused events. All four samples above have been inspected repeatedly.
