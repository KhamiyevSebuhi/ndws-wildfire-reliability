# H12.1 through H12.4

Primary AP-new is measured on valid pixels more than five pixels from current fire with no detection there during the preceding four days. Archive is the retained fixed-band baseline, standard the H5 matched rerun, hybrid the global 0.25 ranking model, distance the original H12. Each trial starts from the H12 recipe independently.

| Trial | Single change |
|---|---|
| 12.1 | Bottleneck dropout from 0.15 to 0.25 |
| 12.2 | AdamW decay from 0.0001 to 0.001 |
| 12.3 | Within-band ranking coefficient from 0.25 to 0.10 |
| 12.4 | 0.125 global ranking plus 0.125 within-band ranking |

The weighted BCE term stays fixed. H12.4 uses the full sampling caps for each ranking term with separate RNGs seeded like their parent experiments. Within-band ranking averages active bands (5,15] and over 15. A missing term contributes zero. All methods use the same backbone, 566 windows from 95 training events, 680 updates at batch 8 and cosine decay. Held events use seed 48 with proportional budgets. Each new run checks its band availability against H12. Replayed control metrics are checked against their saved values.

Primary checkpoint selection maximizes 2018 validation AP within 5% of minimum validation weighted BCE. AP-only selection is a sensitivity check. Groups A and B average predictions within seeds 42-44 and 45-47 separately. All cohorts have been examined during previous experiments.

## Additional 2023 group means

| Metric | archive | standard | hybrid | distance | 12.1 | 12.2 | 12.3 | 12.4 |
|---|---|---|---|---|---|---|---|---|
| ap | 0.0026834 | 0.0023960 | 0.0033219 | 0.0044435 | 0.0039572 | 0.0041621 | 0.0035564 | 0.0037180 |
| hits | 118.5 | 108.0 | 145.0 | 236.5 | 200.0 | 207.5 | 176.5 | 180.5 |
| far_alerts | 2671.5 | 2544.5 | 1079.5 | 3118.0 | 3438.0 | 2728.5 | 2928.0 | 1992.5 |
| far_hits | 4.5 | 4.0 | 11.0 | 47.5 | 36.0 | 36.0 | 18.0 | 15.0 |
| fixed_far_hits | 4.5 | 4.5 | 19.0 | 43.0 | 30.0 | 36.5 | 17.5 | 19.5 |
| far_ap | 0.0008940 | 0.0007513 | 0.0027940 | 0.0050048 | 0.0035611 | 0.0043849 | 0.0022441 | 0.0027622 |

## Held events

| Metric | archive | standard | hybrid | distance | 12.1 | 12.2 | 12.3 | 12.4 |
|---|---|---|---|---|---|---|---|---|
| macro | 0.0473828 | 0.0477045 | 0.0478958 | 0.0411635 | 0.0407308 | 0.0447823 | 0.0485314 | 0.0453388 |
| ap | 0.0325994 | 0.0298193 | 0.0434556 | 0.0355008 | 0.0378904 | 0.0442178 | 0.0440571 | 0.0397819 |
| hits | 3466.0 | 3492.0 | 3639.0 | 3429.0 | 3492.0 | 3509.0 | 3700.0 | 3525.0 |
| far_alerts | 9549.0 | 11876.0 | 4165.0 | 12952.0 | 11206.0 | 14307.0 | 13202.0 | 6807.0 |
| far_hits | 177.0 | 196.0 | 94.0 | 237.0 | 167.0 | 264.0 | 236.0 | 158.0 |
| fixed_far_hits | 177.0 | 155.0 | 216.0 | 225.0 | 145.0 | 187.0 | 173.0 | 203.0 |
| far_ap | 0.0034858 | 0.0033608 | 0.0056000 | 0.0052474 | 0.0047686 | 0.0053774 | 0.0047956 | 0.0057007 |

The 191 additional 2023 windows have 877 eligible positives and 29,975 alerts at 1%. Far hits use the same global budget and count true positives beyond 15 pixels. Fixed far hits instead match the distant alert count of archive within each group. Macro averages fold AP equally. Pooled AP ranks held predictions across folds.

## Mean primary AP

| Cohort | archive | standard | hybrid | distance | 12.1 | 12.2 | 12.3 | 12.4 |
|---|---|---|---|---|---|---|---|---|
| 2023_remaining | 0.0026834 | 0.0023960 | 0.0033219 | 0.0044435 | 0.0039572 | 0.0041621 | 0.0035564 | 0.0037180 |
| 2023_original | 0.0201210 | 0.0191909 | 0.0259463 | 0.0259554 | 0.0231643 | 0.0244761 | 0.0220184 | 0.0229608 |
| 2022 | 0.0039313 | 0.0039329 | 0.0039394 | 0.0041420 | 0.0037365 | 0.0036601 | 0.0036150 | 0.0040380 |
| 2016 | 0.0182205 | 0.0178035 | 0.0189082 | 0.0176686 | 0.0171846 | 0.0169352 | 0.0173356 | 0.0187110 |
| validation | 0.0694992 | 0.0678099 | 0.0439723 | 0.0559982 | 0.0487229 | 0.0561063 | 0.0474699 | 0.0481448 |

## Group AP with primary selection

| Cohort | Group | archive | standard | hybrid | distance | 12.1 | 12.2 | 12.3 | 12.4 |
|---|---|---|---|---|---|---|---|---|---|
| 2023_remaining | A | 0.0027736 | 0.0024338 | 0.0032306 | 0.0040717 | 0.0037816 | 0.0040157 | 0.0032529 | 0.0039174 |
| 2023_remaining | B | 0.0025932 | 0.0023582 | 0.0034131 | 0.0048153 | 0.0041328 | 0.0043084 | 0.0038599 | 0.0035186 |
| 2023_original | A | 0.0222648 | 0.0191264 | 0.0259448 | 0.0260005 | 0.0223538 | 0.0231606 | 0.0228379 | 0.0206231 |
| 2023_original | B | 0.0179772 | 0.0192555 | 0.0259478 | 0.0259103 | 0.0239748 | 0.0257915 | 0.0211989 | 0.0252986 |
| 2022 | A | 0.0039183 | 0.0040997 | 0.0038937 | 0.0044524 | 0.0036518 | 0.0037195 | 0.0039524 | 0.0038334 |
| 2022 | B | 0.0039442 | 0.0037661 | 0.0039852 | 0.0038315 | 0.0038212 | 0.0036008 | 0.0032776 | 0.0042426 |
| 2016 | A | 0.0184809 | 0.0182632 | 0.0193417 | 0.0184379 | 0.0184058 | 0.0176577 | 0.0181369 | 0.0189776 |
| 2016 | B | 0.0179601 | 0.0173437 | 0.0184746 | 0.0168993 | 0.0159634 | 0.0162127 | 0.0165343 | 0.0184445 |
| validation | A | 0.0714207 | 0.0749000 | 0.0403995 | 0.0555758 | 0.0491396 | 0.0548432 | 0.0555187 | 0.0533911 |
| validation | B | 0.0675776 | 0.0607198 | 0.0475452 | 0.0564206 | 0.0483061 | 0.0573694 | 0.0394211 | 0.0428986 |

## Group AP with validation AP-only selection

| Cohort | Group | standard | hybrid | distance | 12.1 | 12.2 | 12.3 | 12.4 |
|---|---|---|---|---|---|---|---|---|
| 2023_remaining | A | 0.0021725 | 0.0027294 | 0.0032968 | 0.0035114 | 0.0033406 | 0.0027501 | 0.0034897 |
| 2023_remaining | B | 0.0018013 | 0.0034163 | 0.0041386 | 0.0046935 | 0.0042775 | 0.0046711 | 0.0035938 |
| 2023_original | A | 0.0112218 | 0.0233431 | 0.0204677 | 0.0170139 | 0.0178467 | 0.0169125 | 0.0171079 |
| 2023_original | B | 0.0185375 | 0.0196341 | 0.0221685 | 0.0203383 | 0.0224364 | 0.0206158 | 0.0186639 |
| 2022 | A | 0.0032116 | 0.0034024 | 0.0039960 | 0.0027748 | 0.0035710 | 0.0027499 | 0.0038581 |
| 2022 | B | 0.0041885 | 0.0031451 | 0.0036287 | 0.0045972 | 0.0037210 | 0.0027948 | 0.0039534 |
| 2016 | A | 0.0158158 | 0.0181839 | 0.0175814 | 0.0170435 | 0.0162968 | 0.0161950 | 0.0191820 |
| 2016 | B | 0.0162825 | 0.0190315 | 0.0173010 | 0.0159862 | 0.0155791 | 0.0160636 | 0.0173266 |
| validation | A | 0.0997421 | 0.0498997 | 0.0604405 | 0.0536554 | 0.0618511 | 0.0713510 | 0.0593966 |
| validation | B | 0.0646475 | 0.0531130 | 0.0564075 | 0.0672247 | 0.0602832 | 0.0510558 | 0.0502823 |

## Additional 2023 paired AP differences, trial minus control, 95% intervals from 2000 event draws

| Trial | Group | archive | hybrid | distance |
|---|---|---|---|---|
| 12.1 | A | +0.0000979 to +0.0020317 | -0.0002123 to +0.0015227 | -0.0007903 to +0.0003295 |
| 12.1 | B | +0.0004188 to +0.0027297 | -0.0001991 to +0.0017699 | -0.0018529 to +0.0000480 |
| 12.2 | A | +0.0003053 to +0.0022844 | -0.0000301 to +0.0017229 | -0.0003502 to +0.0003545 |
| 12.2 | B | +0.0006291 to +0.0028281 | +0.0001086 to +0.0016909 | -0.0014375 to +0.0001386 |
| 12.3 | A | -0.0000229 to +0.0010575 | -0.0005363 to +0.0005794 | -0.0014345 to -0.0002031 |
| 12.3 | B | +0.0004302 to +0.0022050 | -0.0000461 to +0.0010709 | -0.0021614 to +0.0001813 |
| 12.4 | A | +0.0003108 to +0.0022503 | +0.0001018 to +0.0016460 | -0.0006222 to +0.0007117 |
| 12.4 | B | +0.0004143 to +0.0014882 | -0.0002192 to +0.0005007 | -0.0029332 to -0.0000303 |

Intervals are conditional on these ensembles and unadjusted for multiple comparisons.

## Individual mean AP and late divergence

| Arm | AP flags (seeds) | Any /6 | AP folds /3 | Any folds /3 | Selected train | Selected val | Last train | Last val |
|---|---|---|---|---|---|---|---|---|
| standard | 43, 44, 45 | 4 | 2 | 2 | 0.068949 | 0.064257 | 0.069823 | 0.063847 |
| hybrid | 46 | 2 | 2 | 3 | 0.064653 | 0.045034 | 0.064957 | 0.044064 |
| distance | 42, 43, 45, 46, 47 | 5 | 1 | 1 | 0.059000 | 0.052295 | 0.063443 | 0.048381 |
| 12.1 | 42, 45 | 3 | 0 | 1 | 0.062930 | 0.047535 | 0.063303 | 0.043704 |
| 12.2 | 42, 45, 46, 47 | 4 | 1 | 1 | 0.058503 | 0.054387 | 0.061823 | 0.051734 |
| 12.3 | 43, 44, 45, 47 | 4 | 2 | 2 | 0.063285 | 0.046235 | 0.065443 | 0.045342 |
| 12.4 | 42, 44, 45, 46 | 4 | 1 | 2 | 0.062077 | 0.047670 | 0.064240 | 0.045420 |

AP flags mark rising training AP with falling validation AP between the final two checks. Any flag includes falling training BCE with rising validation BCE. Four checks give limited resolution. Checkpoint selection uses validation.

Run python -m docs.wsts_h12_sweep followed by python -m docs.wsts_h12_sweep_eval and python -m docs.wsts_h12_sweep_report with saved controls. [Curves and scores](../runs/wsts_h12_sweep/).

## Decision

Keep the archive and 0.25 hybrid as references. Retain H12 as a distant detection candidate. All four variants trailed H12 on additional 2023 AP in both groups under primary selection. H12.2 came closest and led pooled held-event AP, but both paired intervals against H12 included zero. It also lost on 2016 and 2022 versus archive. Its 264 distant hits in held events used 14,307 distant alerts. At the same 9,549 distant alerts as archive it found 187 versus 225 for H12.

H12.1 reduced late warnings most, yet selected validation AP fell and the gap widened. H12.3 led equal-fold AP. H12.4 improved on the archive in the four non-validation cohort means but lost distant detections against H12. No variant demonstrated a consistent solution to overfitting. Keep H13 block masking and H14 BlurPool for separate trials.
