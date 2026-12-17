# H3 age-aware gated fusion

Keep the fixed-band baseline. Age added no repeatable benefit to [H2](wsts_h2.md). This conclusion applies to the frozen backbone and tested gate, not all temporal information.

## What changed

[AgeGraph](../src/models/age_graph.py) learns four global relative weights, one per last detection lag. Softmax times four starts at unit weight. Average the weights over historical pixels inactive today in each source patch, multiply the shared source message by that value, then use H2's destination gate. The same 17 gate parameters plus four age logits are trainable. The base sees its normal ordered history throughout. All 18 selected checkpoints retained identical frozen base tensors, including BatchNorm statistics.

The paired control assigns a reproducible nonidentity permutation of four days based on the historical union mask per window, before determining last detection. This preserves source locations. Some lags remain unchanged, including at repeated detections. The audit found 118,714/164,777 historical pixel occurrences changed age on training and 19,636/27,458 on additional 2023, across 491/508 and 155/159 nonempty windows. Only one permutation schedule was tested. An additional inference-only control applied that permutation to the real-age model without retraining.

Use the same supervised optimizer, schedule, training folds, 2018 selection rule and maximum 168 adaptation steps as H2. Each of two arms ran three disjoint event folds (seed 48) and six fits on 566 windows. Baseline and H2 scores were verified against saved results. No new incident holdout was opened.

## Primary AP-new

Eligible pixels are beyond five pixels from current detections with none at the target location in the prior four days. Development rows give seeds 42–44 / 45–47.

| Group | Base | H2 | H3 | Permuted |
|---|---:|---:|---:|---:|
| Validation | .071421 / .067578 | .071679 / .067719 | .071669 / .067714 | .071677 / .067717 |
| Additional 2023 | .00277356 / .00259322 | .00281400 / .00260733 | .00281468 / .00260698 | .00281442 / .00260726 |
| Original 2023 | .022265 / .017977 | .022498 / .017999 | .022496 / .017999 | .022498 / .017998 |
| 2022 | .003918 / .003944 | .003651 / .003928 | .003647 / .003927 | .003648 / .003928 |
| 2016 | .018481 / .017960 | .018499 / .017921 | .018494 / .017925 | .018500 / .017923 |
| Pooled held events | .03259945 | .03279145 | .03279726 | .03279531 |
| Equal fold mean | .04738278 | .04744214 | .04743967 | .04744143 |

H3 beat H2 and the shuffled control in only one fold each. Removing the largest positive event gave .026160 H3 versus .026153 H2 and .026158 permuted. Pooled top 1% hits were 3,472 for all three variants versus 3,466 for base. Beyond 15 pixels they hit 176 versus 177 for base.

On additional 2023 (191 windows), H2, H3 and permuted found 118 / 125 of 877 positives within 29,975 alerts versus base 113 / 124. All four found 4 / 5 of 389 beyond 15 pixels. Inference-only permutation gave .00281433 / .00260720 with identical hit counts. Paired 2,000 event bootstrap 95% intervals for H3 minus permuted in units of one millionth of AP were [-5.04, 1.31] and [-.94, .40]. H3 minus H2 also crossed zero in both groups. Relative to base only the second group excluded zero. These reused cohorts cannot establish prospective robustness.

## Overfitting

H3 selected steps 42, 84, 168, 42, 84, 126. Last-check train AP rose while validation AP fell by under .000004 for seeds 42 and 47. Validation BCE improved in both. One of three H3 folds flagged a similarly small AP change. Permuted flagged only seed 46 and no folds. No sustained divergence apparent. Terminal additional 2023 H3 AP was .00281057 / .00260721. Mean learned lag weights for days 1–4 were 1.0142, 1.0015, .9930, .9914 versus 1.0138, 1.0037, .9973, .9852 permuted. Limited effect size and a frozen backbone could hide useful temporal relationships.

## Reproduction

Run python -m docs.wsts_h3 then python -m docs.wsts_h3_eval and python -m docs.wsts_h3_audit using the existing graph and H2 caches. [Curves](../runs/wsts_h3/training.json), [folds](../runs/wsts_h3/cv.json), [first triple](../runs/wsts_h3/evaluation_0.json), [replication](../runs/wsts_h3/evaluation_1.json), [age audit](../runs/wsts_h3/permutation.json).
