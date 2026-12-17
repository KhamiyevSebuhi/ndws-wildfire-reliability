# Four independent modifications to distance-band attention

Keep V1 and fixed bands. Learned boundaries won validation before external evaluation, but did not beat fixed bands on either 2023 sample. No new candidate consistently improved the primary endpoint. See the [experiment ledger](wsts_experiment_ledger.md).

## Protocol and mechanisms

95 training events, 566 windows, 680 supervised steps for each of seeds 42–44, 15% dropout and cosine learning rate. Same [selection rules](wsts_v1_regularization.md) and original checkpoints for both controls. The four variants all selected steps 680/510/680. No pretraining, augmentation or auxiliary count term. All cohorts have been used in development. Additional 2022 was excluded.

- Temporal traces the nearest previous active 8 × 8 patch centroid within 16 input pixels. It stops at missing links. Displacements, activity changes and validity modify source embeddings. These are approximate associations. Of 858 active validation patch observations, 515 had four links and 135 had none.
- Wind adds a positive learned coefficient times signed wind alignment to edge gate logits. The parent already includes alignment in the message network. Coefficients were .737, .691 and .709.
- Learned bands start at 5 and 15 pixels. Forward selection uses hard cutoffs, with surrogate gradients on selected edges. Final selected cutoffs were (4.34,15.73), (4.56,14.74), (4.97,15.37). Evaluation always retained the original >5 pixel mask.
- Dynamic ranks sources within each band by distance discounted for activity and one-day growth. This fixed rule changed source sets at 42.37% of validation destinations.

## Pooled AP-new over eligible pixels unseen during the preceding four days

| Cohort | V1 | Fixed bands | Temporal | Wind | Learned | Dynamic | Distance |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation 2018 | .069227 | .071421 | .061975 | .066369 | .077342 | .060803 | .007115 |
| Additional 2023 | .002592 | .002774 | .002365 | .002679 | .002562 | .002445 | .002956 |
| Original 2023 | .018368 | .022265 | .022437 | .018502 | .018502 | .019036 | .003410 |
| 2022 | .004430 | .003918 | .004028 | .004172 | .004320 | .004433 | .001696 |
| 2016 | .018240 | .018481 | .019391 | .019002 | .018583 | .017496 | .011363 |

The additional 191 windows had 877 positives and 29,975 alerts at the top 1%. Hits in the same column order were 102, 113, 86, 117, 112, 122 and 174. All-new AP for the six neural models was .20785, .20936, .20954, .21031, .20920 and .20946. Distance alone fares poorly on the other cohorts.

Paired 95% percentile intervals for AP changes versus fixed bands using 2,000 event resamples on additional 2023 were temporal [−.000840, −.000086], wind [−.000313, +.000151], learned [−.000598, +.000163], dynamic [−.000586, −.000060]. No undefined draws. These conditional intervals omit seed variation and multiple testing corrections.

## Overfitting

Mean individual seed AP from step 340 to 680, distinct from ensemble AP above.

| Variant | Train AP | Validation AP | Validation weighted BCE |
|---|---|---|---|
| Temporal | .06069 → .07107 | .07578 → .05576 | .15805 → .13764 |
| Wind | .06267 → .07336 | .06600 → .06019 | .15472 → .13760 |
| Learned | .05986 → .07191 | .07386 → .07000 | .15565 → .13808 |
| Dynamic | .05958 → .07077 | .06535 → .05967 | .15677 → .13779 |

The divergence is strongest for temporal links. Global BCE does not track the rare subset reliably. Recheck on event-grouped validation before changing checkpoint rules.

Run python -m docs.wsts_band_trials temporal wind learned dynamic then python -m docs.wsts_band_trials_audit and python -m docs.wsts_band_trials_eval with the existing caches. [Model code](../src/models/band_trials.py) · [Curves](../runs/wsts_band_trials/training.json) · [Evaluation](../runs/wsts_band_trials/evaluation.json)
