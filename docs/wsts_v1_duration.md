# V1 training duration and overfitting checks

## Protocol

Each seed from 42 to 47 starts one uninterrupted 2,040-step run of V1 (hour input and gated four-source graph). The optimizer is AdamW with learning rate 0.001, weight decay 0.0001 and batch size 8. No scheduler or augmentation changes were made. At every 340 updates, evaluation mode is used on all 566 training windows from 95 events and all 65 validation windows from 12 disjoint 2018 events. Loss is pixel-weighted BCE with positive weight 20. Primary AP-new pools pixels over five pixels from current active fire with no detection at the same location over the previous four days. Loss and all-new AP use the broader valid new-fire target.

Choose the highest 2018 ensemble primary AP among 680, 1,360 and 2,040 steps before scoring the other cohorts. The other checkpoints are diagnostics. Compare each duration to the 680-step weights from the same runs since the older run did not reproduce bit-for-bit. Preserve the previous model files. The additional 2022 cohort is reserved for the selected duration and matched 680-step reference. These cohorts have all been seen in earlier research.

## Follow-up plan

1. Compare a validation-selected duration under constant learning rate and a scheduler at the same budget. Check each seed for unstable late losses. Separate the impact of learning rate from that of extra training.
2. Expand training event diversity with a matched update budget, then vary the budget separately. Reserve disjoint events before any pretraining or transfer experiment.
3. Revisit [the graph and count experiments](wsts_v1_ensemble.md) one at a time under the retained training recipe. First allow discrete per-destination selection from 1, 2, 4 and 8 sources rather than a soft mixture. Next test physically spaced distance bands alongside the existing rank-based multiscale graph. Finally compare auxiliary count supervision with its zero-weight control. Keep a fixed baseline, matched seeds and the same primary mask.

Run python -m docs.wsts_v1_duration, python -m docs.wsts_v1_duration_plot and python -m docs.wsts_v1_duration_eval from the project root with the original CUDA environment and WSTS caches.

## Results

| Updates | Mean train BCE | Mean val BCE | Mean train far AP | Mean val far AP | Ensemble val far AP | Ensemble val all-new AP |
|---|---:|---:|---:|---:|---:|---:|
| 680 | .123933 | .124195 | .058337 | .047819 | .057389 | .184476 |
| 1,360 | .120429 | .121762 | .059959 | .059219 | .068048 | .197381 |
| 2,040 | .115552 | .124176 | .079324 | .062680 | .078403 | .204734 |

The validation rule selected 2,040. Five seeds improved validation far AP over 680. The paired validation AP difference had a 95% percentile interval of [−.004775, +.112162] over 2,000 resamples of the 12 events. The lowest average validation loss occurred at 1,360. After that point the loss gap widened and the far AP gap between mean individual training and validation scores grew from .000740 to .016644. Seed 43 was unstable at the final step, with both losses rising. These are warning signs for late overfitting. They do not isolate overfitting from sampling variability or changes in event characteristics.

| Evaluation sample | 680 | 1,360 | 2,040 | 2,040 vs 680 |
|---|---:|---:|---:|---:|
| 2016 | .019786 | .016888 | .017237 | −12.88% |
| Original 2022 | .004283 | .003754 | .003751 | −12.41% |
| Original 2023 | .020454 | .019027 | .025894 | +26.60% |
| Additional 2023 | .002707 | .001846 | .002141 | −20.91% |
| Additional 2022 | .008080 | — | .005087 | −37.04% |

Retain the existing 680-step reference. The validation-selected extension did not generalize consistently on the primary task. Broader all-new AP improved on four of five evaluation samples. The same seed labels produced a different 680-step validation ensemble AP (.057389 versus the previously saved .071259). The cause was not established. Comparisons here use the new matched runs throughout. The earlier checkpoints remain unchanged.

[Training curves](../runs/wsts_v1_duration/curves.png) · [All seeds](../runs/wsts_v1_duration/summary.json) · [Event resampling](../runs/wsts_v1_duration/validation_bootstrap.json) · [Evaluation metrics](../runs/wsts_v1_duration/duration_eval.json)
