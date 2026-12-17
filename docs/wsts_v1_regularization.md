# V1 regularization and checkpoint selection

Keep the previous V1 checkpoints. Cosine decay with 15% bottleneck dropout is a candidate for replication. A consistent reduction in overfitting has not been established.

## Validation-only selection

All runs used the same 95 training events (566 windows) and 12 disjoint 2018 validation events (65 windows), seeds 42–44, AdamW, weighted BCE and a 680-update cap. Every 170 steps we measured the full train and validation sets in evaluation mode. Stop after two consecutive checks without a new minimum validation BCE. Save the highest validation distant AP-new checkpoint within 5% of the lowest validation BCE in that run, preferring the earlier step on ties. The tolerance is an experimental setting. Each recipe averages three selected prediction maps and ranks eligible pixels by that mean. Select the recipe with highest validation ensemble distant AP-new before looking at other years.

| Schedule | Dropout | Weight decay | Selected steps | Train BCE | Validation BCE | Validation ensemble AP-new |
|---|---:|---:|---|---:|---:|---:|
| Constant .001 | 0 | .0001 | 680,680,680 | .12601 | .12442 | .056511 |
| Cosine .001 to .00001 | 0 | .0001 | 680,680,510 | .14073 | .13900 | .068328 |
| Cosine | .15 | .0001 | 680,510,510 | .14054 | .13989 | .069227 |
| Cosine | .15 | .01 | 510,510,680 | .14194 | .14060 | .066138 |

All 12 runs reached the cap. Five selected earlier weights. The selected recipe had similar training and validation loss but both exceeded the fixed control. A smaller difference alone cannot demonstrate better generalization. On the broader all-new AP target the selected recipe lost to the rerun control on both 2023 cohorts.

## Three-seed ensemble primary AP-new

The primary region is more than five pixels from current fire, with no detection at the same pixel over the previous four days. The earlier V1 control and fixed rerun differ despite matched seed labels. Comparisons use the same three seeds throughout. The additional 2022 cohort was excluded from recipe evaluation.

| Sample | Earlier V1 | Fixed rerun | Cosine | Selected dropout | Stronger decay | Dropout last step |
|---|---:|---:|---:|---:|---:|---:|
| 2016 | .017678 | .015812 | .018029 | .018240 | .019094 | .017728 |
| 2022 | .005758 | .003848 | .004070 | .004430 | .004417 | .004297 |
| Original 2023 | .016180 | .016867 | .016763 | .018368 | .018898 | .018143 |
| Additional 2023 | .002454 | .002298 | .002530 | .002592 | .002810 | .002646 |

On 191 additional 2023 windows the 95% paired interval for selected minus fixed was [−.000112, +.000825] from 2,000 event resamples. The selected recipe improved on the matched rerun in all four samples but lost to earlier V1 on 2022. Selecting earlier weights helped three samples compared to always taking the final dropout weights. The repeatedly examined validation set is small. Confirm candidate settings on event-grouped folds before replacing existing weights.

## Future experiments

Reuse fit with the same validation checks, per-seed loss curves and matched controls. It accepts a model factory, training-only augmentation and an auxiliary objective. Split by event before augmentation or pretraining. Keep original validation data untouched. Recheck the stopping interval and patience if the update budget changes. Compare with final weights and report validation loss and distant AP together. Reserve unused events for confirmation.

Run python -m docs.wsts_v1_regularization, python -m docs.wsts_v1_regularization_eval and python -m docs.wsts_v1_regularization_last using the existing CUDA environment, caches and checkpoints. [Training and selection](wsts_v1_regularization.py) · [Curves](../runs/wsts_v1_regularization/recipes.json) · [Evaluation](../runs/wsts_v1_regularization/evaluation.json) · [Last weights](../runs/wsts_v1_regularization/selected_last.json)
