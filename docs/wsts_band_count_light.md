# Weaker auxiliary count supervision

Keep the 566-window fixed-band reference for ranking. Keep the 0.01 trial only as a count diagnostic. Reducing the coefficient to 0.001 failed to preserve count accuracy and reduced AP on both 2023 cohorts relative to the reference.

Use seeds 42–44, 680 updates, 15% dropout and the original cosine schedule. Scale the [previous log-count penalty](wsts_v1_count_pairs.md) by 0.1. Both saved controls reproduced AP, top 1% hits and count MAE across five cohorts. Counts sum positive-weight-corrected sigmoid scores per seed before averaging. MAE measures pixels per window, not physical area. AP uses uncorrected ensemble scores on valid pixels beyond five pixels without detection there over the preceding four days.

| Cohort | Base AP | .01 AP | .001 AP | Base MAE | .01 MAE | .001 MAE |
|---|---:|---:|---:|---:|---:|---:|
| Validation 2018 | .071421 | .067366 | .066455 | 41.17 | 40.15 | 44.84 |
| Additional 2023 | .002774 | .002380 | .002572 | 34.14 | 32.57 | 36.12 |
| Original 2023 | .022265 | .019278 | .021699 | 37.09 | 35.15 | 39.99 |
| 2022 | .003918 | .004090 | .004402 | 35.95 | 33.27 | 37.75 |
| 2016 | .018481 | .018777 | .019549 | 66.24 | 64.70 | 67.19 |

Additional 2023 has 191 windows. At 29,975 alerts, base/.01/.001 found 113/106/95 of 877 positives, including 4/1/1 of 389 beyond 15 pixels. The paired event bootstrap 95% interval for .001 minus base AP is [-.000492, +.000104] with 2,000 draws. Repeated cohort use limits inference.

For .001, seed 42 selected 680, seeds 43 and 44 selected 510. Between 510 and 680 training AP rose while validation AP slipped from .06085 to .06049 and .05384 to .05246 respectively. Validation BCE improved for all three. This late divergence affected 2/3 seeds for both penalties and 1/3 for base. Earlier per-seed selection did not improve ensemble validation AP over terminal .067327 or additional 2023 AP over terminal .002627. Neither terminal result beat base.

Run python -m docs.wsts_band_count_light then python -m docs.wsts_band_count_light_eval with the existing paired controls and WSTS data. [Curves](../runs/wsts_band_count_light/training.json) and [metrics](../runs/wsts_band_count_light/evaluation.json).
