# Regularization and event-grouped replication of the 798-window graph

Do not promote either change. Keep fixed bands on 566 windows as the project reference. The control in this comparison is the separate 798-window, 960-step model with 25% dropout and AdamW decay .0001. Increase dropout to 30% or increase decay to .01 independently. No flips or SSL. Reuse the original three control fits and run 15 more full fits. Keep the existing validation-only checkpoint rule.

## Far AP-new from six averaged score maps

Valid pixels more than five pixels from current fire with no detection there in the previous four days.

| Cohort | Control | 30% | Decay .01 |
|---|---:|---:|---:|
| Validation 2018 | .077104 | .081043 | .076617 |
| Additional 2023 | .003192 | .003167 | .003202 |
| Original 2023 | .017491 | .018250 | .020686 |
| 2022 | .003875 | .003761 | .003796 |
| 2016 | .018288 | .019102 | .019619 |

On the 191 additional windows the control, 30% and stronger decay caught 143, 137 and 141 of 877 positives in 29,975 alerts. All-new AP was .218827, .218357 and .217995. Paired 95% event-bootstrap AP differences vs control (2,000 draws) were [−.000266,+.000130] and [−.000210,+.000171]. The data have been repeatedly inspected. These intervals do not include training variability or multiple comparisons.

## Replication and late divergence

| Seeds | Control validation / additional 2023 | 30% | Decay .01 |
|---|---|---|---|
| 42–44 | .079395 / .003187 | .090121 / .003257 | .085899 / .003018 |
| 45–47 | .073021 / .003085 | .070136 / .002971 | .068261 / .003289 |

Between updates 720 and 960, flag improving train AP with falling validation AP or improving train BCE with increasing validation BCE. Control flagged 3/6 (two AP, one BCE), 30% flagged 2/6 (both BCE), stronger decay flagged 4/6 (two AP, two BCE). Mean validation BCE decreased for all settings. Flag counts alone do not establish overfitting. The new seeds removed both types of warning for 30%, but performance did not reliably improve.

## Grouped cross-validation

Select 30% using only original seed warnings then 2018 validation AP. Hold out 44 complete events per fold, balancing years. Refit both settings on the other 88 events with seed 48, scaling the budget to training window count. Selection still uses 2018 only. Each of the 798 windows is scored once by a model that excluded its event.

| Held windows | Budget | Control AP | 30% AP |
|---|---:|---:|---:|
| 275 | 628 | .057556 | .057191 |
| 266 | 640 | .065301 | .067317 |
| 257 | 652 | .010492 | .008535 |
| Equal fold mean | | .044449 | .044348 |
| Pooled predictions | | .031439 | .036696 |

Pooled AP compares scores from different fitted models across folds. Its gain was not consistent within folds. Both settings triggered late warnings on 2018 in all three fold fits. This one-seed diagnostic is not an independent final test. The historical extra 2022 cohort was excluded.

Run python -m docs.wsts_band_regularization then python -m docs.wsts_band_regularization_cv and python -m docs.wsts_band_regularization_eval in the existing CUDA environment. [Training](../runs/wsts_band_regularization/training.json) · [Event folds](../runs/wsts_band_regularization/folds.json) · [Evaluation](../runs/wsts_band_regularization/evaluation.json)
