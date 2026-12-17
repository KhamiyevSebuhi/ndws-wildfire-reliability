# Exterior fire nodes and local distance correction

Keep the original 566-window fixed-band model. Neither additional branch nor the independent score adjustment reliably improved distant ranking.

## Exterior source coverage

For each 8 × 8 graph destination, retrieve up to four nearest currently active pixels outside the 128 × 128 crop on the same event raster. A residual message uses source offset, distance, wind projection and validity, detection hour and proximity. No tomorrow observations enter the edges. The original ten channels and primary eligibility mask were checked against the original loader. Exterior detections occurred in 224 of 566 training windows.

| Cohort | Windows with exterior sources | Positives with closer exterior detection / eligible positives | Within 5 on full raster | Closer among >15 positives |
|---|---:|---:|---:|---:|
| Validation | 14/65 | 3/833 | 3 | 3/417 |
| Additional 2023 | 68/191 | 52/877 | 10 | 32/389 |
| Original 2023 | 74/133 | 192/1049 | 11 | 180/452 |
| 2022 | 33/84 | 89/919 | 6 | 89/688 |
| 2016 | 102/164 | 1152/10426 | 42 | 978/5572 |

Proximity cannot establish the origin of a new detection. The event raster itself is bounded.

## Far AP-new

Seeds 42–44, 680 updates each, standard V1 regularization and checkpoint selection. Two matched runs per seed. Edge dropout independently suppresses 50% of exterior messages during training only. Off disables all exterior messages at inference using the same trained weights. Predictions outside affected windows matched with and without exterior edges.

| Cohort | Bands | Exterior | Off | Exterior with dropout | Off after dropout |
|---|---:|---:|---:|---:|---:|
| Validation | .071421 | .053362 | .064925 | .079433 | .070309 |
| Additional 2023 | .002774 | .002960 | .002864 | .002597 | .002598 |
| Original 2023 | .022265 | .020314 | .018717 | .021662 | .018051 |
| 2022 | .003918 | .004283 | .004223 | .004622 | .004869 |
| 2016 | .018481 | .018907 | .019216 | .018314 | .018612 |

Additional 2023, 29,975 alerts. Bands, exterior and exterior with dropout caught 113, 109 and 107 positives, including 4, 4 and 6 beyond 15 pixels. Strict AP requiring full-grid distance above five was .002702, .002890 and .002527. For the plain exterior model the 2,000 paired event bootstrap 95% AP difference interval vs bands was [−.000089,+.000403], and vs off was [+.000035,+.000173]. These repeatedly inspected development cohorts do not establish a general gain.

From step 340 to 680 mean individual train AP rose .06320 → .07570 and validation AP fell .05892 → .04665. With edge dropout train AP rose .05192 → .07442 and validation AP fell .07789 → .06289. Validation BCE declined for both. The dropout model selected 510/510/680 and had individual validation APs .06648, .12339 and .04203. Late divergence and seed variability remain.

## Separate score-only experiment on unchanged fixed bands

Multiply scores only in (5,15] by (11/(1+d)) raised to alpha. Validation selected zero from 0, .05, .1, .25, .5, 1. Report .25 as a sensitivity check. It changed additional 2023 AP from .002774 to .002871 and .002593 to .002701 on seeds 42–44 and 45–47 respectively. Original 2023 and 2016 fell in both groups. AP above 15 stayed exactly fixed by construction. The global budget still displaced distant hits from 4 to 2 on original seeds and held at 5 on replication.

Run python -m docs.wsts_exterior, python -m docs.wsts_exterior_eval, python -m docs.wsts_exterior_dropout and python -m docs.wsts_near_only with the existing data and reference checkpoints. [Metrics](../runs/wsts_exterior/evaluation.json) · [Dropout](../runs/wsts_exterior/edge_dropout/evaluation.json) · [Local correction](../runs/wsts_hybrid/near_only.json)
