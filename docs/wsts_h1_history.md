# H1 historical proximity residual

Keep the fixed-band model. No new backbone weights were trained. The historical signal depends heavily on the cohort. A single correction for every location failed the [robustness criteria](robust_research.md).

## Protocol

Take the union of detections from t−4 to t−1 and remove active locations at t. Use h = 1/(1 + distance to nearest remaining source), zero if empty. Keep the original eligible mask (>5 from today's fire and no prior detection at that pixel) and fixed global top 1% budget. Use the existing consecutive-day and grid checks. These do not verify georegistration independently.

H1 adds a coefficient times h to frozen logits. Start at zero, constrain to [−4,4] and minimize positive-weight-20 BCE on eligible training pixels. For the spatial control shift historical locations horizontally by 32 pixels with alternating signs and no wrap. Some sources leave the frame. Both controls reached −4 on every fold, indicating that the coefficient may also absorb a global score offset.

A post-hoc diagnostic fits a free intercept alongside the coefficient. Drop the constant when ranking, including before pooling across folds. This separates a global score change from the ranking effect. It is exploratory. Neither form uses external labels for fitting.

Use the existing seed 48 models trained on three event-disjoint folds of 566 windows from 95 events. The frozen graph and residual use the same training events in each fold. Each held event is excluded from both fits. Verify cached labels, IDs, distance maps, split lists and masks. Use 2018 for the existing backbone checkpoint selection. The additional development checks fit one correction per three-seed mean on all 566 training windows. Seed triples reuse incidents.

## Development AP-new

Each cell reports seeds 42–44 / 45–47. Baseline AP reproduced on every cohort.

| Group | Base | H1 | With intercept |
|---|---:|---:|---:|
| Validation | .071421 / .067578 | .075276 / .070712 | .050941 / .040225 |
| Additional 2023 | .002774 / .002593 | .000689 / .000653 | .006516 / .006246 |
| Original 2023 | .022265 / .017977 | .015260 / .011908 | .017805 / .015731 |
| 2022 | .003918 / .003944 | .003976 / .004000 | .003754 / .003799 |
| 2016 | .018481 / .017960 | .019022 / .018217 | .013793 / .013985 |

Full-training H1 slopes were both −4. With intercept they became +3.478 and +3.258. Among 29,975 alerts on additional 2023, hits for base, H1 and intercept were 113/53/286 on the first triple and 124/60/273 on the second. Beyond 15 pixels the same counts were 4/0/66 and 5/0/52. With intercept the distant alert counts increased from 2633 to 3107 and 2710 to 2910. Distant AP rose from .001065 to .008825 and .000723 to .007369. The earlier five-day rule still ranks better on this one sample. Its history includes sources still active today.

## Grouped evaluation

| Method | Fold 1 | Fold 2 | Fold 3 | Mean | Pooled | >15 AP pooled |
|---|---:|---:|---:|---:|---:|---:|
| base | 0.033582 | 0.093665 | 0.014902 | 0.047383 | 0.032599 | 0.003486 |
| history | 0.032086 | 0.102241 | 0.012885 | 0.049071 | 0.031172 | 0.003125 |
| shift | 0.027567 | 0.086546 | 0.015584 | 0.043232 | 0.029664 | 0.003586 |
| today | 0.011200 | 0.012485 | 0.009432 | 0.011039 | 0.011033 | 0.001480 |
| union | 0.005630 | 0.007295 | 0.005158 | 0.006028 | 0.005919 | 0.001296 |
| adjusted | 0.022426 | 0.038514 | 0.013069 | 0.024670 | 0.021963 | 0.002961 |
| adjusted_shift | 0.033340 | 0.074697 | 0.014060 | 0.040699 | 0.031215 | 0.003116 |

The higher H1 fold mean comes from a single win. Dropping the largest positive event (2021_fire_25294735) gives .025997 base, .024170 H1 and .018392 with intercept. H1 distant hits increased from 177 to 252 but distant alerts rose from 9,549 to 13,112. Shifted history reached 255 hits. The positive adjusted slope lost all three folds.

Training and held-event weighted BCE improved in every fold for both corrections, while pooled AP fell. This points to disagreement between the objective and ranking and unstable transfer across incidents. There is no new neural training curve from which to infer epoch overfitting. Selection on the repeatedly inspected additional 2023 group would overstate performance. Defer unrestricted historical fusion. For H2, first isolate dormant source messages, compare a matched current-only control, and monitor cases lacking any nearby history. Reject the extra branch unless it improves grouped rankings reliably.

Run python -m docs.wsts_h1_history then python -m docs.wsts_h1_eval with the existing local checkpoints. [Grouped results](../runs/wsts_h1_history/cv_extended.json) and [paired development results](../runs/wsts_h1_history/evaluation.json).
