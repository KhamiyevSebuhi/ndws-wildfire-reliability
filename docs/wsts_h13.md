# H13 Block masking for ranking models

Archive is the original fixed-band reference. H13.1 adds block masking to the global 0.25 hybrid. H13.2 uses the H12 within-band 0.25 ranking loss. H13.3 uses H12.2 with weight decay 0.001. Every trial is trained independently using the same parent settings and matched masking draws.

Attempt H7 block deletion on 25% of training draws. Remove current detections in a 32 by 32 crop around a randomly selected source, clear their detection times and recompute proximity. No hidden geometry is passed into the network. Use clean inputs for loss eligibility and distance bands, leaving target values, weather, historical observations and crop fixed. Check batch counts against the corresponding parent and deletion counts against H7.

Use 566 windows across 95 events, batch 8, 680 updates and three proportional held-event folds at seed 48. Select maximum primary AP within 5% of minimum validation weighted BCE on clean 2018 data. Primary AP-new covers valid pixels beyond five pixels from current fire with no detection there in the preceding four days. Group A averages predictions for seeds 42-44 and B for 45-47. Report means across these two group metrics. The 191 additional 2023 windows have 877 eligible positives. Block evaluation attempts deletion on every window with the same draws for all models, three draws on additional 2023 and one elsewhere. This is a synthetic stress test on reused development cohorts.

## Additional 2023

| View | Metric | archive | hybrid | 13.1 | distance | 13.2 | 12.2 | 13.3 |
|---|---|---|---|---|---|---|---|---|
| clean | ap | 0.0026834 | 0.0033219 | 0.0037729 | 0.0044435 | 0.0046265 | 0.0041621 | 0.0051099 |
| clean | hits | 118.5 | 145.0 | 160.5 | 236.5 | 230.0 | 207.5 | 240.0 |
| clean | far_hits | 4.5 | 11.0 | 32.0 | 47.5 | 55.5 | 36.0 | 62.0 |
| clean | fixed_far_hits | 4.5 | 19.0 | 39.0 | 43.0 | 46.5 | 36.5 | 44.0 |
| clean | far_ap | 0.0008940 | 0.0027940 | 0.0054590 | 0.0050048 | 0.0057106 | 0.0043849 | 0.0069485 |
| block | ap | 0.0027188 | 0.0035572 | 0.0037438 | 0.0052684 | 0.0055642 | 0.0047196 | 0.0062358 |
| block | hits | 170.3 | 203.0 | 202.7 | 280.7 | 282.7 | 264.3 | 304.7 |
| block | far_hits | 20.8 | 30.5 | 57.0 | 82.7 | 89.8 | 70.0 | 104.3 |
| block | fixed_far_hits | 20.8 | 54.8 | 74.0 | 71.8 | 75.5 | 68.8 | 91.7 |
| block | far_ap | 0.0014697 | 0.0053474 | 0.0079259 | 0.0072014 | 0.0079145 | 0.0066851 | 0.0098517 |

## Held events

| View | Metric | archive | hybrid | 13.1 | distance | 13.2 | 12.2 | 13.3 |
|---|---|---|---|---|---|---|---|---|
| clean | ap | 0.0325994 | 0.0434556 | 0.0353302 | 0.0355008 | 0.0362086 | 0.0442178 | 0.0403841 |
| clean | macro | 0.0473828 | 0.0478958 | 0.0424067 | 0.0411635 | 0.0419553 | 0.0447823 | 0.0397628 |
| clean | hits | 3466.0 | 3639.0 | 3321.0 | 3429.0 | 3345.0 | 3509.0 | 3519.0 |
| clean | far_hits | 177.0 | 94.0 | 24.0 | 237.0 | 195.0 | 264.0 | 324.0 |
| clean | fixed_far_hits | 177.0 | 216.0 | 141.0 | 225.0 | 162.0 | 187.0 | 239.0 |
| clean | far_ap | 0.0034858 | 0.0056000 | 0.0038606 | 0.0052474 | 0.0037142 | 0.0053774 | 0.0051609 |
| block | ap | 0.0149633 | 0.0208418 | 0.0197052 | 0.0193051 | 0.0174593 | 0.0208300 | 0.0207369 |
| block | macro | 0.0178761 | 0.0218738 | 0.0210307 | 0.0203275 | 0.0182225 | 0.0215226 | 0.0206520 |
| block | hits | 2123.0 | 2337.0 | 2201.0 | 2302.0 | 2213.0 | 2317.0 | 2326.0 |
| block | far_hits | 235.0 | 188.0 | 112.0 | 320.0 | 262.0 | 300.0 | 384.0 |
| block | fixed_far_hits | 235.0 | 288.0 | 233.0 | 324.0 | 265.0 | 304.0 | 398.0 |
| block | far_ap | 0.0025084 | 0.0036255 | 0.0028333 | 0.0062297 | 0.0028909 | 0.0043894 | 0.0056849 |

The overall top 1% gives 29,975 alerts on additional 2023. Far hits beyond 15 pixels share this global budget. Fixed far hits instead match the archive distant count per group and draw. Macro weights each fold equally.

## Mean AP by cohort

| Cohort | View | archive | hybrid | 13.1 | distance | 13.2 | 12.2 | 13.3 |
|---|---|---|---|---|---|---|---|---|
| 2023_remaining | clean | 0.0026834 | 0.0033219 | 0.0037729 | 0.0044435 | 0.0046265 | 0.0041621 | 0.0051099 |
| 2023_remaining | block | 0.0027188 | 0.0035572 | 0.0037438 | 0.0052684 | 0.0055642 | 0.0047196 | 0.0062358 |
| 2023_original | clean | 0.0201210 | 0.0259463 | 0.0229193 | 0.0259554 | 0.0216687 | 0.0244761 | 0.0223176 |
| 2023_original | block | 0.0030142 | 0.0031520 | 0.0031853 | 0.0036167 | 0.0040666 | 0.0037114 | 0.0038174 |
| 2022 | clean | 0.0039313 | 0.0039394 | 0.0037565 | 0.0041420 | 0.0037526 | 0.0036601 | 0.0037730 |
| 2022 | block | 0.0012885 | 0.0016265 | 0.0016844 | 0.0017542 | 0.0015458 | 0.0015245 | 0.0013922 |
| 2016 | clean | 0.0182205 | 0.0189082 | 0.0188132 | 0.0176686 | 0.0160696 | 0.0169352 | 0.0169402 |
| 2016 | block | 0.0074216 | 0.0083306 | 0.0091215 | 0.0078652 | 0.0079069 | 0.0080233 | 0.0082744 |
| validation | clean | 0.0694992 | 0.0439723 | 0.0418112 | 0.0559982 | 0.0566773 | 0.0561063 | 0.0543797 |
| validation | block | 0.0202474 | 0.0141417 | 0.0120672 | 0.0140314 | 0.0122395 | 0.0146688 | 0.0131400 |

## Additional 2023 paired AP differences, 95% intervals over 2000 event draws

| Trial | Group | View | Parent AP | Trial AP | vs parent | vs archive |
|---|---|---|---|---|---|---|
| 13.1 | A | clean | 0.0032306 | 0.0039300 | -0.0004221 to +0.0023910 | -0.0000607 to +0.0029359 |
| 13.1 | A | block | 0.0034109 | 0.0038669 | -0.0007486 to +0.0028480 | -0.0004661 to +0.0036417 |
| 13.1 | B | clean | 0.0034131 | 0.0036158 | -0.0006383 to +0.0013835 | +0.0000299 to +0.0024613 |
| 13.1 | B | block | 0.0037035 | 0.0036207 | -0.0009005 to +0.0011662 | -0.0002878 to +0.0029497 |
| 13.2 | A | clean | 0.0040717 | 0.0046402 | -0.0003608 to +0.0022017 | +0.0002439 to +0.0040229 |
| 13.2 | A | block | 0.0048943 | 0.0055045 | -0.0005494 to +0.0032175 | +0.0005802 to +0.0064825 |
| 13.2 | B | clean | 0.0048153 | 0.0046129 | -0.0008776 to +0.0004357 | +0.0003374 to +0.0041253 |
| 13.2 | B | block | 0.0056425 | 0.0056240 | -0.0010977 to +0.0010770 | +0.0007951 to +0.0068084 |
| 13.3 | A | clean | 0.0040157 | 0.0046378 | -0.0006522 to +0.0024348 | +0.0001533 to +0.0040582 |
| 13.3 | A | block | 0.0045375 | 0.0056450 | -0.0007399 to +0.0040173 | +0.0005990 to +0.0065111 |
| 13.3 | B | clean | 0.0043084 | 0.0055819 | -0.0000257 to +0.0036093 | +0.0007677 to +0.0062586 |
| 13.3 | B | block | 0.0049017 | 0.0068266 | +0.0001873 to +0.0056695 | +0.0012713 to +0.0098068 |

Intervals average paired differences over identical event draws across masks. They are conditional on ensembles and simulated gaps and unadjusted for multiple comparisons.

## Clean individual mean AP and late divergence

| Arm | AP flags (seeds) | Any /6 | AP folds /3 | Any folds /3 | Selected train | Selected val | Last train | Last val |
|---|---|---|---|---|---|---|---|---|
| standard | 43, 44, 45 | 4 | 2 | 2 | 0.068949 | 0.064257 | 0.069823 | 0.063847 |
| hybrid | 46 | 2 | 2 | 3 | 0.064653 | 0.045034 | 0.064957 | 0.044064 |
| 13.1 | 43, 45, 47 | 3 | 1 | 1 | 0.057174 | 0.042081 | 0.058700 | 0.039595 |
| distance | 42, 43, 45, 46, 47 | 5 | 1 | 1 | 0.059000 | 0.052295 | 0.063443 | 0.048381 |
| 13.2 | 46, 47 | 2 | 0 | 0 | 0.051984 | 0.052327 | 0.056992 | 0.048580 |
| 12.2 | 42, 45, 46, 47 | 4 | 1 | 1 | 0.058503 | 0.054387 | 0.061823 | 0.051734 |
| 13.3 | 45, 46 | 3 | 2 | 2 | 0.057933 | 0.052305 | 0.057413 | 0.050267 |

Standard is the matched BCE rerun. AP flags indicate training AP rose while validation AP fell in the final interval. Any flag also includes falling training BCE with rising validation BCE. Four checks give limited resolution. Validation is used for checkpoint selection.

Run python -m docs.wsts_h13, python -m docs.wsts_h13_eval and python -m docs.wsts_h13_report with the saved controls. [Training and scores](../runs/wsts_h13/).

## Decision

Retain archive and unmasked controls. H13.3 is a candidate for independent distant detection evaluation. Additional 2023 AP rose versus H12.2 by 22.8% clean and 32.1% with gaps. Gains occurred in both groups, but clean paired intervals against H12.2 include zero. Clean AP declined on original 2023 and held-event macro AP fell. At equal distant alert count on clean held events, H13.3 found 239 versus 187 for H12.2 and 177 archive.

H13.2 reduced late seed warnings from five to two and fold warnings from one to zero. It lost clean AP on original 2023 and had weaker held-event AP under gaps. H13.1 lost held-event AP in both conditions. These simulated deletions cannot establish robustness under actual clouds. Do not replace the reference on reused cohorts.
