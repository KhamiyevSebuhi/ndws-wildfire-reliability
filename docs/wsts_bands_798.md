# Distance-band graph with 798 training windows

Keep the 566-window graph for the next isolated augmentation trial. The extra events did not reproduce the V1 gain in the graph. V1 with 798 windows remains a separate candidate for replication.

## Matched comparison

Reuse the original three controls. The new graph was fitted on the exact [expansion](wsts_v1_expansion.md) event IDs (132 usable training events, 798 windows). Seeds 42–44, batch 8, 680 supervised updates each, 15% dropout and cosine decay. No augmentation or pretraining. The [validation rule](wsts_v1_regularization.md) selected steps 510/510/680. The fixed budget gives about 6.82 draws per window instead of 9.61 on 566 windows. The study does not isolate event mix from exposure per window.

## Ensemble AP-new on pixels farther than five pixels and unseen there in the preceding four days

| Cohort | V1 566 | Bands 566 | V1 798 | Bands 798 | Distance | Bands 798 vs 566 |
|---|---:|---:|---:|---:|---:|---:|
| Validation 2018 | .069227 | .071421 | .072231 | .068868 | .007115 | −3.57% |
| Additional 2023 | .002592 | .002774 | .003195 | .002818 | .002956 | +1.61% |
| Original 2023 | .018368 | .022265 | .014917 | .014603 | .003410 | −34.41% |
| 2022 | .004430 | .003918 | .003237 | .003834 | .001696 | −2.16% |
| 2016 | .018240 | .018481 | .017788 | .017952 | .011363 | −2.86% |

For 191 additional 2023 windows, top 1% hits in table order were 102, 113, 143, 119 and 174 of 877 positives. Bands 798 precision was 0.397% and recall 13.57% with 29,975 alerts. All-new AP was .213109. The paired 95% event bootstrap interval for the change versus Bands 566 was [−.000232, +.000353] and versus V1 798 [−.000757, −.000124] across 2,000 draws with none undefined. Repeated development comparisons and seed uncertainty are outside these intervals.

## Overfitting

Seed mean weighted BCE fell from .15827 / .15696 at 340 (train / validation) to .14078 / .14138 at 680. Mean validation far AP rose from .06008 at 340 to .06619 at 510 then softened to .06530 at 680 while train AP rose from .05313 to .05409 over the final interval. No sustained divergence in BCE. Between-cohort transfer is still inconsistent.

Run python -m docs.wsts_bands_798 with the existing data and control checkpoints. [Training](../runs/wsts_bands_798/training.json) · [Evaluation](../runs/wsts_bands_798/evaluation.json)
