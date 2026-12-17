# V1 masked-day pretraining

Keep the supervised reference. The observed benefit on the additional 2023 windows is uncertain and the validation selection favored the control.

## Matched supervised protocol

Both runs use the original 566 training windows (2019 and 2021), seeds 42–44, 680 supervised updates per seed and the existing dropout recipe. Control weights were reused. The new run first spent 340 extra AdamW steps reconstructing yesterday’s fire mask from today and three earlier days. Channel 5 was zeroed everywhere. No tomorrow labels were passed to reconstruction. Validation inputs were monitored without updates. The encoder, graph, decoder and normalization buffers transferred. The final convolution was initialized afresh with the same seed as the control. No new augmentations were applied.

Checkpoint selection maximized validation far AP among checkpoints within 5% of minimum validation weighted BCE. Control steps were 680/510/510 and pretrained steps 510/510/510. All reached 680. AP below ranks mean predictions across seeds on valid pixels more than five pixels from current fire and unseen at that location over the prior four days.

| Cohort | Control | Pretrained | Relative change |
|---|---:|---:|---:|
| 2018 validation | .069227 | .068262 | −1.39% |
| Additional 2023 | .002592 | .002789 | +7.59% |
| Original 2023 | .018368 | .018714 | +1.89% |
| 2022 | .004430 | .004020 | −9.26% |
| 2016 | .018240 | .018656 | +2.28% |

On the additional 191 windows, two of three individual seeds improved. Top 1% hits increased from 102 to 125 of 877, precision from 0.340% to 0.417%, recall from 11.63% to 14.25%. All-new AP changed from .207850 to .208023. The paired event bootstrap (2,000 draws) gave a 95% interval of [−.000205, +.000728] for the far AP difference. This interval conditions on fitted models and does not account for repeated experimentation. These are development cohorts. The additional 2022 holdout was left untouched.

## Overfitting

At selected checkpoints mean train and validation BCE were .14054 and .13989 for control, .13876 and .13885 with pretraining. Validation BCE continued to improve. Far AP showed a different pattern. These values average individual seed APs, unlike the ensemble table.

| Step | Control train / val far AP | SSL train / val far AP |
|---|---|---|
| 170 | .05043 / .05011 | .04969 / .06872 |
| 340 | .05922 / .06924 | .06092 / .08023 |
| 510 | .06798 / .06261 | .06709 / .06076 |
| 680 | .07112 / .06299 | .07080 / .05682 |

This divergence is consistent with late overfitting on the target subset or a mismatch between global BCE and far AP. The validation sample is small. It cannot establish the cause.

## Exploratory fixed-step comparison

Chosen after inspecting validation curves. Equal update counts do not guarantee equal runtime or equivalent learning-rate schedules. SSL at 340 supervised steps uses the midpoint of the original schedule.

| Cohort | Supervised 340 | Supervised 680 | SSL 340 + supervised 340 |
|---|---:|---:|---:|
| Validation | .082985 | .068445 | .093484 |
| Additional 2023 | .002725 | .002646 | .002574 |
| Original 2023 | .012456 | .018143 | .015827 |
| 2022 | .003395 | .004297 | .003350 |
| 2016 | .015525 | .017728 | .016508 |

Earlier stopping improved validation but lost to supervised 680 on all four external cohorts. Replicate with event-grouped validation before changing the selection rule.

Run python -m docs.wsts_v1_ssl then python -m docs.wsts_v1_ssl_check with existing caches and control checkpoints. [Curves](../runs/wsts_v1_ssl/training.json) · [Metrics](../runs/wsts_v1_ssl/evaluation.json) · [Fixed steps](../runs/wsts_v1_ssl/diagnostic/evaluation.json)
