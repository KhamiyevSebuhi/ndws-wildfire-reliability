# 798 windows with a 960-step budget

Retain the 566-window fixed-band reference. Replicate the longer band model with 25% dropout on seeds 45–47 before any promotion. It improved on the 798-window selected control in four of five rows, but lost in 2016. Against the 566-window band reference, original 2023 fell 30.08% and 2016 fell 6.54%.

## Training

Matched seeds 42–44 on the same 132 training events. Batch 8 gives 9.62 draws per window at 960 steps compared with 6.82 at 680 and 9.61 at 680 on 566 windows. The cosine schedule and four evaluation points stretch with the budget. All 12 fits reached and selected 960 using the existing 5% validation BCE guardrail. The 680 control uses selected checkpoints (V1 680/510/510 and bands 510/510/680). Terminal 680 is a separate check. No flips or pretraining.

A train AP increase with validation AP decline or train BCE decrease with validation BCE increase between the last two checks triggered a 25% dropout trial for the affected architecture. This sensitive screen is not a diagnosis.

## AP-new beyond five pixels without detection at that pixel during the preceding four days

| Cohort | V1 selected 680 | V1 960 | V1 960 25% | Bands selected 680 | Bands terminal 680 | Bands 960 | Bands 960 25% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation 2018 | .072231 | .070546 | .087260 | .068868 | .068146 | .079085 | .079395 |
| Additional 2023 | .003195 | .002877 | .003013 | .002818 | .002960 | .002935 | .003187 |
| Original 2023 | .014917 | .015571 | .013817 | .014603 | .014890 | .014804 | .015567 |
| 2022 | .003237 | .004102 | .003859 | .003834 | .004013 | .004028 | .004125 |
| 2016 | .017788 | .017013 | .018114 | .017952 | .017979 | .017346 | .017272 |

Unmarked dropout is 15%. V1 25% led validation, yet fell below its selected V1 control on both 2023 samples. The longer band model with 25% dropout is exploratory.

Across 191 additional 2023 windows, bands 960 with 25% gained 13.07% over selected 680, 7.64% over terminal 680 and 8.59% over bands 960 with 15%. Paired 95% AP difference intervals from 2,000 event resamples were [+.000030,+.000998], [−.000092,+.000799] and [+.000016,+.000680] respectively. All three seeds beat their selected bands 680 counterparts. These conditional intervals omit seed uncertainty and repeated development comparisons.

At the top 1% of 29,975 alerts, selected bands 680 caught 119 positives, terminal 680 caught 132, bands 960 caught 138 and bands 960 with 25% caught 153 of 877 (17.45% recall, 0.51% precision). Distance alone caught 174 despite lower AP (.002956).

## Late training diagnostics

| Model | Flagged seeds | Mean validation AP 720 → 960 | Mean validation BCE 720 → 960 |
|---|---|---|---|
| V1 15% | 42,44 | .06232 → .06869 | .13121 → .12753 |
| V1 25% | 42,43,44 | .08043 → .08630 | .13051 → .12844 |
| Bands 15% | 42,43,44 | .07824 → .07920 | .12981 → .12709 |
| Bands 25% | 42,44 | .06912 → .07655 | .12850 → .12695 |

For bands 25%, seed 42 validation AP dropped from .0798 to .0645 and seed 44 validation BCE rose from .12499 to .12695. Average trends improved, but additional dropout did not eliminate individual warnings. The additional 2022 sample was excluded.

Run python -m docs.wsts_798_duration then python -m docs.wsts_798_duration_eval with prior checkpoints. [Training](../runs/wsts_798_duration/training.json) · [Scores and intervals](../runs/wsts_798_duration/evaluation.json)
