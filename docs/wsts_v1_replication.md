# V1 replication and disjoint 2022 sample

V1 combines current detection hour at the input and the four-source graph with independent sigmoid gates. Keep the baseline as a reference. V1 is the stronger candidate for the distant task on the new 2022 sample, with appreciable uncertainty across events.

## Paired seed replication

Each row averages pixel-level AP-new across seeds, with scores pooled across eligible pixels before computing AP for each seed. Eligible pixels are over five pixels from today's detected fire with no detection there on the preceding four days. The comparison uses matched initial seeds and training budgets of 680 updates on 566 windows from 95 events. No checkpoint or hyperparameter was selected on the new events.

| Cohort | Windows | Base 42–47 | V1 42–47 | Relative gain 42–47 | Gain 45–47 alone | V1 wins |
|---|---:|---:|---:|---:|---:|---:|
| 2018 validation | 65 | .049909 | .057229 | 14.67% | −0.22% | 4/6 |
| 2016 | 164 | .015456 | .017483 | 13.12% | 14.36% | 5/6 |
| Original 2022 | 84 | .003082 | .004612 | 49.65% | 35.38% | 6/6 |
| Original 2023 | 133 | .010435 | .017499 | 67.70% | 77.71% | 5/6 |
| Additional 2023 | 191 | .002261 | .002274 | 0.58% | 6.39% | 4/6 |
| New 2022 | 88 | .004411 | .006004 | 36.11% | 41.34% | 5/6 |

On the additional 2023 sample the six-seed difference is only +0.000013, with a paired 95% percentile interval of [−0.000309, +0.000620]. The distance rule still leads at .002956.

## New event check

The existing sampling rule (seed 2026) selected 24 of 79 eligible 2022 IDs after excluding all 24 previous 2022 IDs. Twenty produced usable windows. The 1,402,027 primary pixel observations include 1,125 positives. This is an event-ID holdout within a previously examined year. Spatial independence is unverified.

The distance rule scored .002851. V1 improved top 1% recall from 10.19% to 11.61% and precision from 0.818% to 0.932%. All-new AP fell from .059825 to .053518. The paired difference in primary AP was +.001593 with a 95% percentile interval [−.000336, +.015760] from 2,000 event resamples with shared draws across seeds. Three events accounted for 738 positives. Removing any single event retained a positive difference, ranging from +.000191 to +.002749. This does not imply a clear advantage across arbitrary combinations of events.

[Training](wsts_v1_replication.py) · [Holdout extraction](wsts_v1_holdout.py) · [Evaluation](wsts_v1_replication_eval.py) · [Development results](../runs/wsts_v1_replication/summary.json) · [New results and IDs](../runs/wsts_v1_replication/fresh.json) · [Event sensitivity](../runs/wsts_v1_replication/leave_one_out.json)

With the original caches and weights, run python -m docs.wsts_v1_replication, python -m docs.wsts_v1_holdout (requires rasterio and Zenodo access), python -m docs.wsts_v1_replication_eval, the same evaluation with --fresh, then python -m docs.wsts_v1_event_check.

## Exploratory variants on previously used samples

These comparisons use only seeds 42–44 for all three models. Concat adds a shared encoder for the five daily masks and concatenates its features in chronological order. Attention replaces the independent sigmoid gates with a softmax across available source patches. Neither variant was evaluated on the new 2022 IDs.

| Cohort | V1 | V1 + Concat | V1 with source attention |
|---|---:|---:|---:|
| 2018 validation | .064098 | .053188 | .047614 |
| 2016 | .016376 | .015291 | .015302 |
| Original 2022 | .005154 | .003652 | .003781 |
| Original 2023 | .016296 | .015210 | .015826 |
| Additional 2023 | .002258 | .002572 | .002583 |

Both variants improved only on the additional 2023 sample. Its 95% paired event intervals for AP change against V1 were [+0.000024, +0.000485] for Concat and [+0.000148, +0.000506] for attention. Neither exceeded the distance rule there. Retain V1 for further comparisons. Run python -m docs.wsts_v1_variants and python -m docs.wsts_v1_variants_eval. [Variant results](../runs/wsts_v1_variants/summary.json)
