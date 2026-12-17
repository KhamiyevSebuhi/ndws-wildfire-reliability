# H8 Spatial shifts and BlurPool

Primary outcome is AP-new on valid pixels more than five pixels from current fire with no detection there on the preceding four days. The archived fixed-band graph is the retained baseline. Standard is the matched H5 unaveraged rerun. No new trainable parameters.

For shift training, translate all ten channels and the target together by one pixel in a uniformly chosen cardinal direction on half of draws in expectation. Fill exposed inputs with zero and exclude exposed targets from loss. BlurPool uses a dense 2 by 2 max followed by a reflected separable [1,2,1]/4 low-pass filter with stride two in each encoder stage. The graph still uses its original patch grid. Both combines the interventions with identical shifts to shift-only training.

Use 566 windows from 95 events, batch 8, 680 updates, dropout 0.15 and cosine decay. Select on clean 2018 validation AP within 5% of minimum validation weighted BCE. Event folds have proportional budgets and seed 48. A and B average predictions within seeds 42-44 and 45-47 separately. These cohorts have been used for development.

Full scores use all original eligible pixels. Clean and shifted share the same original mask excluding one pixel on each edge. Inverse-register predictions before scoring. Shifted averages four separate metrics without ensembling directions. Edge context can change. This tests whole-image translations, leaving relative channel alignment intact.

Additional 2023 has 191 windows. The common interior has 2901950 eligible pixels, 858 positives and 29019 alerts at 1%.

## Additional 2023 mean ap

| View | archive | standard | shift | blur | both |
|---|---|---|---|---|---|
| full | 0.0026834 | 0.0023960 | 0.0024789 | 0.0025484 | 0.0025344 |
| clean | 0.0026954 | 0.0024193 | 0.0025175 | 0.0025657 | 0.0025577 |
| shifted | 0.0026612 | 0.0024066 | 0.0025021 | 0.0025669 | 0.0025418 |
| up | 0.0026805 | 0.0024147 | 0.0025117 | 0.0025739 | 0.0025500 |
| down | 0.0026357 | 0.0024000 | 0.0024700 | 0.0025479 | 0.0025400 |
| left | 0.0026485 | 0.0023884 | 0.0024984 | 0.0025482 | 0.0025247 |
| right | 0.0026802 | 0.0024233 | 0.0025283 | 0.0025978 | 0.0025526 |

## Additional 2023 mean hits

| View | archive | standard | shift | blur | both |
|---|---|---|---|---|---|
| full | 118.50 | 108.00 | 103.00 | 119.00 | 121.50 |
| clean | 113.50 | 101.50 | 96.50 | 113.50 | 114.00 |
| shifted | 112.50 | 101.12 | 96.75 | 113.38 | 116.25 |

## Additional 2023 mean far_hits

| View | archive | standard | shift | blur | both |
|---|---|---|---|---|---|
| full | 4.50 | 4.00 | 5.00 | 5.50 | 6.50 |
| clean | 4.00 | 4.00 | 4.50 | 5.00 | 5.50 |
| shifted | 3.50 | 3.50 | 4.38 | 5.25 | 5.88 |

## Additional 2023 mean mae

| View | archive | standard | shift | blur | both |
|---|---|---|---|---|---|
| shifted | 0.0013177 | 0.0011002 | 0.0008979 | 0.0008051 | 0.0012705 |

Far hits beyond 15 pixels share the overall alert budget. MAE measures absolute score change from the registered clean prediction.

## AP by cohort

| Cohort | Group | Input | archive | standard | shift | blur | both |
|---|---|---|---|---|---|---|---|
| 2023_remaining | A | full | 0.002774 | 0.002434 | 0.002490 | 0.002610 | 0.002509 |
| 2023_remaining | A | clean | 0.002791 | 0.002481 | 0.002536 | 0.002628 | 0.002546 |
| 2023_remaining | A | shifted | 0.002753 | 0.002457 | 0.002520 | 0.002627 | 0.002528 |
| 2023_remaining | B | full | 0.002593 | 0.002358 | 0.002468 | 0.002487 | 0.002560 |
| 2023_remaining | B | clean | 0.002600 | 0.002358 | 0.002499 | 0.002503 | 0.002569 |
| 2023_remaining | B | shifted | 0.002569 | 0.002356 | 0.002484 | 0.002507 | 0.002555 |
| 2023_original | A | full | 0.022265 | 0.019126 | 0.021246 | 0.017988 | 0.021900 |
| 2023_original | A | clean | 0.023368 | 0.019998 | 0.022220 | 0.018794 | 0.022918 |
| 2023_original | A | shifted | 0.023685 | 0.020401 | 0.022528 | 0.018897 | 0.022779 |
| 2023_original | B | full | 0.017977 | 0.019255 | 0.020476 | 0.016748 | 0.020218 |
| 2023_original | B | clean | 0.018860 | 0.020196 | 0.021461 | 0.017517 | 0.021200 |
| 2023_original | B | shifted | 0.018897 | 0.020469 | 0.021365 | 0.017778 | 0.021285 |
| 2022 | A | full | 0.003918 | 0.004100 | 0.004274 | 0.004360 | 0.004816 |
| 2022 | A | clean | 0.003989 | 0.004177 | 0.004344 | 0.004420 | 0.004926 |
| 2022 | A | shifted | 0.004074 | 0.004284 | 0.004386 | 0.004416 | 0.004939 |
| 2022 | B | full | 0.003944 | 0.003766 | 0.003727 | 0.003990 | 0.003980 |
| 2022 | B | clean | 0.004011 | 0.003835 | 0.003777 | 0.004064 | 0.004082 |
| 2022 | B | shifted | 0.004040 | 0.003848 | 0.003840 | 0.004045 | 0.004069 |
| 2016 | A | full | 0.018481 | 0.018263 | 0.018601 | 0.018157 | 0.019485 |
| 2016 | A | clean | 0.018704 | 0.018496 | 0.018859 | 0.018363 | 0.019740 |
| 2016 | A | shifted | 0.018782 | 0.018526 | 0.018849 | 0.018351 | 0.019710 |
| 2016 | B | full | 0.017960 | 0.017344 | 0.018334 | 0.018147 | 0.017736 |
| 2016 | B | clean | 0.018158 | 0.017542 | 0.018591 | 0.018392 | 0.017939 |
| 2016 | B | shifted | 0.018226 | 0.017549 | 0.018562 | 0.018407 | 0.017954 |
| validation | A | full | 0.071421 | 0.074900 | 0.068646 | 0.067389 | 0.060798 |
| validation | A | clean | 0.072077 | 0.075652 | 0.069328 | 0.067841 | 0.061144 |
| validation | A | shifted | 0.071383 | 0.073965 | 0.069536 | 0.067900 | 0.060940 |
| validation | B | full | 0.067578 | 0.060720 | 0.050849 | 0.070285 | 0.054684 |
| validation | B | clean | 0.068218 | 0.061051 | 0.051179 | 0.070905 | 0.055022 |
| validation | B | shifted | 0.066050 | 0.059825 | 0.049637 | 0.070877 | 0.054900 |

## Event-held AP

| Aggregation | Input | archive | standard | shift | blur | both |
|---|---|---|---|---|---|---|
| ap | clean | 0.033022 | 0.030212 | 0.030218 | 0.033865 | 0.031406 |
| ap | shifted | 0.032592 | 0.029857 | 0.029887 | 0.033779 | 0.031294 |
| macro | clean | 0.047902 | 0.048197 | 0.039415 | 0.046473 | 0.046595 |
| macro | shifted | 0.046696 | 0.046996 | 0.038430 | 0.046376 | 0.046443 |

AP pools held predictions. Macro gives each fold equal weight.

## Paired AP differences versus archive, 95% intervals from 2000 event resamples

| Group | Input | shift | blur | both |
|---|---|---|---|---|
| A | clean | -0.000657 to +0.000073 | -0.000422 to +0.000077 | -0.000674 to +0.000240 |
| A | shifted | -0.000650 to +0.000123 | -0.000386 to +0.000114 | -0.000659 to +0.000263 |
| B | clean | -0.000486 to +0.000323 | -0.000417 to +0.000184 | -0.000294 to +0.000164 |
| B | shifted | -0.000457 to +0.000318 | -0.000391 to +0.000212 | -0.000278 to +0.000177 |

## Individual mean AP and late warnings

| Arm | Seeds flagged | Folds flagged | Selected train | Selected val | Last train | Last val |
|---|---|---|---|---|---|---|
| standard | 43, 44, 45, 47 | 2 | 0.068949 | 0.064257 | 0.069823 | 0.063847 |
| shift | 44, 45 | 3 | 0.067177 | 0.060693 | 0.068550 | 0.059940 |
| blur | 42, 44, 45, 47 | 2 | 0.068892 | 0.069314 | 0.069335 | 0.067768 |
| both | 43, 45, 46, 47 | 2 | 0.065181 | 0.058159 | 0.066922 | 0.057782 |

Flag when training AP rises while validation AP falls or training BCE falls while validation BCE rises between the final two checks. Four checks provide limited resolution. Validation is used for selection.

Run python -m docs.wsts_h8, python -m docs.wsts_h8_eval and python -m docs.wsts_h8_report with existing controls. See [training](../runs/wsts_h8/training.json) and [scores](../runs/wsts_h8/results/).

## Decision

Keep the archived model. BlurPool reduced average absolute score movement by 38.9% versus archive and improved pooled event-held AP, but equal-fold AP stayed lower. All three arms exceeded the matched rerun on mean additional 2023 AP and trailed the archive in both groups on clean and shifted interiors. All paired intervals versus archive included zero. The small hit gains at a fixed global alert count do not establish better ranking. Shift-only had fewer seed warnings but flagged every event fold. Keep validation selection. Revisit BlurPool if shift consistency becomes the primary objective.
