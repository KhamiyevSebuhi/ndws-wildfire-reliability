# Expanded masked-day pretraining and difficult-event diagnostics

Keep the 566-window fixed-band reference. Do not adopt expanded SSL yet. At matched 798-window fine-tuning, the 191-window AP difference is small and the top 1% loses 11 hits.

## Matched comparisons

V1 seeds 42–44, 340 extra masked-yesterday updates on the 798 training windows, then 680 supervised steps on the first 566 or all 798. Same pretrained backbone per seed for both fine-tuning sets, reset output head, original dropout and cosine recipe, 2018 validation selection. No forecast labels enter pretraining. No event overlap with validation. The larger pretraining pool has fewer passes per window at this fixed budget. SSL costs 50% more updates than supervised training alone.

Pooled AP-new over valid pixels beyond five pixels from current detections and unseen there in the preceding four days. Columns give pretraining / fine-tuning windows.

| Cohort | 0/566 | 566/566 | 798/566 | 0/798 | 798/798 |
|---|---:|---:|---:|---:|---:|
| Validation 2018 | .069227 | .068262 | .079062 | .072231 | .086348 |
| Additional 2023 | .002592 | .002789 | .002670 | .003195 | .003212 |
| Original 2023 | .018368 | .018714 | .019715 | .014917 | .014747 |
| 2022 | .004430 | .004020 | .004664 | .003237 | .003640 |
| 2016 | .018240 | .018656 | .018873 | .017788 | .019219 |

On 191 additional windows the respective top 1% hits were 102, 125, 110, 143 and 132 of 877. The paired 95% event bootstrap interval (2,000 draws) for 798/798 minus 0/798 was [−.000289,+.000409]. For 798/566 minus 566/566 it was [−.000384,+.000112]. These development cohorts have been reused. Intervals condition on fitted models.

From 510 to 680 mean training far AP rose .06552 → .06791 while validation fell .07545 → .07200 for 798/566. All three selected step 510. For 798/798 mean training AP rose .05457 → .05546 and validation fell .07940 → .07698. Steps 510/680/510 were selected. Existing checkpoint selection avoided the last step where validation AP declined. This does not establish reliable transfer.

## Earlier 798-window band model, independent fold diagnostic

Recomputed the [regularization control](wsts_band_regularization.md) on each excluded event group. All three saved APs reproduced. Each fold uses a different fitted model. These are separate from SSL results.

| Fold | Positives / eligible | Pooled AP | Mean AP within positive windows | Hits beyond 15 px / positives there | Window percentile AP |
|---|---|---:|---:|---|---:|
| 1 | 4859 / 4226139 | .05756 | .08728 | 179 / 1583 | .01350 |
| 2 | 4204 / 4113683 | .06530 | .08961 | 79 / 1419 | .01632 |
| 3 | 3994 / 3979092 | .01049 | .10335 | 6 / 1275 | .00997 |

Top 1% uses one pooled alert budget per fold. Fold 3 spent 6,472 alerts beyond 15 pixels for six hits and caught 654 of 2,719 positives in (5,15]. In fold 3, 47.42% of alerts went to windows with no target positives, similar to fold 2 (49.02%). Dropping the largest event by positive count lowered fold 2 AP to .02482, whereas fold 3 remained low at .00905. Mean within-window AP omits negative windows and gives equal weight to each positive window. It cannot establish a calibration cause. Replacing scores with within-window percentile ranks reduced AP in all groups. Do not apply that correction. Next isolate a distance hybrid using validation-only choices and fixed event splits.

Run python -m docs.wsts_ssl_expanded then python -m docs.wsts_ssl_expanded_eval and python -m docs.wsts_fold_diagnostics with the existing checkpoints. [Training](../runs/wsts_ssl_expanded/training.json) · [Evaluation](../runs/wsts_ssl_expanded/evaluation.json) · [Diagnostics](../runs/wsts_band_regularization/fold_diagnostics.json)
