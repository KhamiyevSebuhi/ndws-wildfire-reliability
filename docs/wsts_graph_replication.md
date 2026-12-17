# Replication of graph training and AP-based stopping

Keep fixed distance bands without reflection and the existing weighted BCE guardrail as the working reference. Preserve V1 as a comparator. Do not adopt reflection or the first-decline stopping rule for primary AP. No checkpoint was deleted or promoted.

## Experiment

Nine new runs on 566 training windows with identical 680-step budgets. V1, fixed bands and bands with 25% wind-corrected horizontal reflection each used seeds 45–47. Original seeds 42–44 were evaluated again and their ensemble AP checked against the archived values. Six-seed metrics average six prediction maps before ranking. New seeds measure initialization sensitivity on the same data and do not provide an independent test of generalization.

Default selects maximum validation far AP within 5% of the minimum weighted validation BCE. For the alternative, replay the saved validation observations starting at 340. Restore the previous checkpoint on the first non-increase of far AP. Ignore subsequent observations. Full runs were needed for matched comparisons and no compute saving is claimed.

## Primary AP on new seeds 45–47

Pixels over five pixels from current detections with no detection at the same pixel in the prior four days. Each pair is default / first-decline.

| Cohort | V1 | Fixed bands | Reflected bands |
|---|---|---|---|
| Validation | .067369 / .068414 | .067578 / .069225 | .086972 / .087193 |
| Additional 2023 | .002461 / .002424 | .002593 / .002624 | .002485 / .002448 |
| Original 2023 | .017758 / .017777 | .017977 / .017160 | .016066 / .017268 |
| 2022 | .003786 / .003799 | .003944 / .003834 | .004078 / .003844 |
| 2016 | .017529 / .018080 | .017960 / .018335 | .017498 / .017399 |

## Six-seed AP

| Cohort | V1 | Fixed bands | Reflected bands |
|---|---|---|---|
| Validation | .069231 / .078860 | .069730 / .078309 | .077738 / .090787 |
| Additional 2023 | .002563 / .002605 | .002724 / .002723 | .002646 / .002782 |
| Original 2023 | .018516 / .015706 | .020509 / .017506 | .017542 / .017174 |
| 2022 | .004111 / .003786 | .003956 / .003794 | .004538 / .004204 |
| 2016 | .018124 / .017697 | .018457 / .018246 | .018511 / .017859 |

On 191 additional windows (877 positives), default bands vs reflected bands at the top 1% yielded 113 vs 144 hits on the original seeds, 124 vs 127 on the new seeds, and 115 vs 139 pooled across six seeds. Reflected bands with early stopping yielded 140 hits on six seeds. Its paired AP difference versus standard bands had a 95% event-bootstrap interval of [−.000231, +.000421] for six seeds and [−.000446, +.000115] for new seeds. These 2,000 paired resamples condition on fitted models and repeated development cohorts. The earlier distance rule reached 174 hits here.

## Overfitting assessment

Seed 45 fixed bands showed train AP increasing from .0592 to .0704 while validation AP fell from .0802 to .0656 between 340 and 680. On 46 and 47 validation improved through 680. On the three new seeds the default mean train / validation weighted BCE was .13928 / .13843. First-decline selected 340/680/680 and worsened that pair to .14593 / .14498. Mean individual selected validation AP increased from .06597 to .07084, but the original 2023 and 2022 ensemble AP declined. There is individual late-stage overfitting risk without a consistent generalization gain from this intervention. New-seed validation AP for reflected bands averaged .07765 at 510 and .07923 at 680, so the earlier decline did not replicate overall.

Run python -m docs.wsts_graph_replication and python -m docs.wsts_graph_replication_eval in the existing CUDA environment. [Checkpoint curves](../runs/wsts_graph_replication/plan.json) · [All metrics and intervals](../runs/wsts_graph_replication/evaluation.json)
