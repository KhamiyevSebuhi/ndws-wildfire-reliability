# H3. Full-event distance before cropping

Retain the baseline. For each input day we computed nearest-fire distance on the full available event raster before extracting the same 128 × 128 window. Only the reciprocal distance channel changed. Wind alignment stayed disabled. Both models used 95 training events, 566 windows, 680 updates per seed and seeds 42, 43 and 44. Checks confirmed identical evaluation windows, labels and other channels and reproduced benchmark AP.

Primary AP-new uses pixels farther than five pixels from a current detection within the crop and with no detection at that location on the previous four days. Strict AP also requires full-raster distance above five. Both models share each mask.

| Cohort | Base | H3 | Seeds improved | Strict base | Strict H3 |
|---|---:|---:|---:|---:|---:|
| 2018 validation | .049349 | .025304 | 0/3 | .049522 | .025383 |
| 2016 | .014655 | .015026 | 2/3 | .014586 | .014936 |
| 2022 | .003158 | .003261 | 2/3 | .003162 | .003238 |
| Original 2023 | .010346 | .010438 | 1/3 | .010412 | .010496 |
| Additional 2023 | .002369 | .001938 | 0/3 | .002309 | .001881 |

On 191 additional windows, 52 of 877 positives had a closer source and 10 crossed the distance cutoff. Excluding the newly near pixels did not reverse the loss. Top 1% recall fell from 13.15% to 12.47%. The paired 95% percentile interval for H3 minus base was [-0.000944, -0.000120] over 2,000 resamples of 37 events. This measures event sampling variability conditional on the fitted models in this repeatedly used cohort.

Run python -m docs.wsts_full_distance followed by python -m docs.wsts_full_distance_eval on CUDA with the original event caches and control checkpoints. [Training](wsts_full_distance.py) · [Evaluation](wsts_full_distance_eval.py) · [Per-seed results](../runs/wsts_full_distance/summary.json)
