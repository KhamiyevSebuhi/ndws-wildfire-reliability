# H14 BlurPool on four ranking models

The archived fixed-band baseline and all no-blur parents are replayed on identical windows. H14.1 adds BlurPool to the global 0.25 hybrid. H14.2 uses H12 distance-aware ranking. H14.3 and H14.4 use H13.2 and H13.3 respectively with the same training-only block masks. H14.4 retains weight decay 0.001. All other arms use 0.0001. The only change within each pair is a dense 2 by 2 max followed by a fixed separable [1,2,1]/4 low-pass filter with reflection padding and stride two at each encoder stage.

All fits retain the original 566 windows from 95 events, 680 updates, batch size 8, dropout 0.15 and cosine decay. Event folds use proportional budgets and seed 48. Select maximum clean 2018 validation AP within 5% of minimum weighted validation BCE. Primary AP-new uses valid pixels over five pixels from today's fire with no detection at that pixel in the prior four days. The cohorts have been examined previously.

Shift all channels together one pixel up, down, left or right with zero padding, then inverse-register the predictions. Clean and shifted use the same interior with the outer pixel removed. Full includes the original edges. Average metrics over directions, then over two ensembles of seeds 42-44 and 45-47. MAE is the mean absolute score change from clean after registration. A smaller change alone does not imply better ranking.

Additional 2023 contains 191 windows. Its common interior contains 2,901,950 eligible pixels, 858 positives and 29,019 alerts at 1%. Far hits beyond 15 pixels share this budget. Fixed far hits match the archive distant alert count on each view. Macro gives the three held folds equal weight.

## Additional 2023

| View | Metric | archive | hybrid | 14.1 | distance | 14.2 | 13.2 | 14.3 | 13.3 | 14.4 |
|---|---|---|---|---|---|---|---|---|---|---|
| full | ap | 0.0026834 | 0.0033219 | 0.0033176 | 0.0044435 | 0.0040143 | 0.0046265 | 0.0046538 | 0.0051099 | 0.0048584 |
| clean | ap | 0.0026954 | 0.0033442 | 0.0033367 | 0.0044925 | 0.0040410 | 0.0046652 | 0.0046884 | 0.0051564 | 0.0048744 |
| clean | hits | 113.50 | 139.00 | 126.50 | 226.00 | 208.50 | 222.50 | 222.50 | 234.50 | 222.00 |
| clean | far_hits | 4.00 | 11.00 | 8.00 | 45.00 | 37.50 | 54.00 | 50.00 | 60.00 | 56.50 |
| clean | fixed_far_hits | 4.00 | 18.50 | 20.00 | 41.50 | 35.50 | 45.00 | 37.00 | 41.00 | 35.50 |
| clean | far_ap | 0.0009051 | 0.0028837 | 0.0029531 | 0.0051704 | 0.0039794 | 0.0058754 | 0.0052671 | 0.0071775 | 0.0061302 |
| shifted | ap | 0.0026612 | 0.0033041 | 0.0033203 | 0.0044289 | 0.0040078 | 0.0046433 | 0.0046562 | 0.0051207 | 0.0048471 |
| shifted | hits | 112.50 | 136.38 | 127.00 | 227.75 | 207.00 | 221.50 | 222.75 | 229.25 | 222.25 |
| shifted | far_hits | 3.50 | 10.75 | 8.25 | 44.50 | 35.75 | 52.88 | 50.25 | 59.12 | 54.75 |
| shifted | fixed_far_hits | 3.50 | 18.00 | 19.75 | 42.00 | 35.62 | 44.75 | 38.75 | 41.38 | 36.38 |
| shifted | far_ap | 0.0008834 | 0.0027779 | 0.0029248 | 0.0051362 | 0.0039063 | 0.0058319 | 0.0051689 | 0.0070992 | 0.0061001 |
| shifted | mae | 0.0013177 | 0.0011418 | 0.0010336 | 0.0013756 | 0.0013232 | 0.0014031 | 0.0014270 | 0.0013014 | 0.0014029 |

## Held events

| View | Metric | archive | hybrid | 14.1 | distance | 14.2 | 13.2 | 14.3 | 13.3 | 14.4 |
|---|---|---|---|---|---|---|---|---|---|---|
| full | ap | 0.0325994 | 0.0434556 | 0.0489646 | 0.0355008 | 0.0406582 | 0.0362086 | 0.0405751 | 0.0403841 | 0.0389191 |
| clean | ap | 0.0330223 | 0.0437526 | 0.0492663 | 0.0357825 | 0.0410090 | 0.0365064 | 0.0409428 | 0.0407626 | 0.0392601 |
| clean | hits | 3404.00 | 3580.00 | 3622.00 | 3382.00 | 3365.00 | 3279.00 | 3512.00 | 3466.00 | 3418.00 |
| clean | far_hits | 168.00 | 85.00 | 58.00 | 235.00 | 233.00 | 188.00 | 312.00 | 312.00 | 254.00 |
| clean | fixed_far_hits | 168.00 | 206.00 | 145.00 | 221.00 | 180.00 | 153.00 | 200.00 | 225.00 | 200.00 |
| clean | far_ap | 0.0037639 | 0.0057899 | 0.0050814 | 0.0053667 | 0.0043427 | 0.0038507 | 0.0054662 | 0.0053379 | 0.0041422 |
| clean | macro | 0.0479020 | 0.0482028 | 0.0539173 | 0.0414758 | 0.0433515 | 0.0423098 | 0.0430639 | 0.0401673 | 0.0428675 |
| shifted | ap | 0.0325918 | 0.0426368 | 0.0491854 | 0.0353620 | 0.0408090 | 0.0360870 | 0.0409382 | 0.0405277 | 0.0393151 |
| shifted | hits | 3404.50 | 3575.00 | 3600.00 | 3378.00 | 3347.50 | 3281.00 | 3511.00 | 3451.00 | 3419.00 |
| shifted | far_hits | 172.75 | 84.25 | 59.00 | 233.25 | 232.25 | 184.50 | 310.25 | 310.50 | 254.50 |
| shifted | fixed_far_hits | 172.75 | 204.50 | 144.75 | 219.50 | 174.25 | 147.75 | 197.25 | 218.75 | 198.25 |
| shifted | far_ap | 0.0036503 | 0.0055184 | 0.0050678 | 0.0051943 | 0.0042909 | 0.0037611 | 0.0054113 | 0.0052598 | 0.0041083 |
| shifted | macro | 0.0466960 | 0.0464854 | 0.0538719 | 0.0406420 | 0.0431916 | 0.0417710 | 0.0429563 | 0.0398977 | 0.0428813 |
| shifted | mae | 0.0022976 | 0.0034030 | 0.0026248 | 0.0036972 | 0.0031308 | 0.0034992 | 0.0031162 | 0.0030637 | 0.0031450 |

## AP by cohort

| Cohort | View | archive | hybrid | 14.1 | distance | 14.2 | 13.2 | 14.3 | 13.3 | 14.4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 2023_remaining | full | 0.0026834 | 0.0033219 | 0.0033176 | 0.0044435 | 0.0040143 | 0.0046265 | 0.0046538 | 0.0051099 | 0.0048584 |
| 2023_remaining | clean | 0.0026954 | 0.0033442 | 0.0033367 | 0.0044925 | 0.0040410 | 0.0046652 | 0.0046884 | 0.0051564 | 0.0048744 |
| 2023_remaining | shifted | 0.0026612 | 0.0033041 | 0.0033203 | 0.0044289 | 0.0040078 | 0.0046433 | 0.0046562 | 0.0051207 | 0.0048471 |
| 2023_original | full | 0.0201210 | 0.0259463 | 0.0201389 | 0.0259554 | 0.0210606 | 0.0216687 | 0.0219669 | 0.0223176 | 0.0216670 |
| 2023_original | clean | 0.0211142 | 0.0272678 | 0.0211459 | 0.0272392 | 0.0220968 | 0.0227311 | 0.0230516 | 0.0234410 | 0.0227436 |
| 2023_original | shifted | 0.0212907 | 0.0275720 | 0.0211453 | 0.0271804 | 0.0222676 | 0.0222799 | 0.0230696 | 0.0232795 | 0.0228201 |
| 2022 | full | 0.0039313 | 0.0039394 | 0.0036597 | 0.0041420 | 0.0039581 | 0.0037526 | 0.0034365 | 0.0037730 | 0.0037982 |
| 2022 | clean | 0.0039999 | 0.0039945 | 0.0037103 | 0.0042105 | 0.0040127 | 0.0038099 | 0.0034882 | 0.0038261 | 0.0038626 |
| 2022 | shifted | 0.0040569 | 0.0040111 | 0.0037183 | 0.0042304 | 0.0044726 | 0.0038671 | 0.0034970 | 0.0039416 | 0.0038925 |
| 2016 | full | 0.0182205 | 0.0189082 | 0.0185331 | 0.0176686 | 0.0164618 | 0.0160696 | 0.0159423 | 0.0169402 | 0.0157161 |
| 2016 | clean | 0.0184313 | 0.0191193 | 0.0187437 | 0.0179213 | 0.0166526 | 0.0162388 | 0.0161327 | 0.0171219 | 0.0158745 |
| 2016 | shifted | 0.0185039 | 0.0190739 | 0.0187241 | 0.0178528 | 0.0166288 | 0.0162573 | 0.0160977 | 0.0171308 | 0.0158604 |
| validation | full | 0.0694992 | 0.0439723 | 0.0460712 | 0.0559982 | 0.0608619 | 0.0566773 | 0.0496684 | 0.0543797 | 0.0548109 |
| validation | clean | 0.0701477 | 0.0444114 | 0.0465113 | 0.0563588 | 0.0613065 | 0.0569701 | 0.0498979 | 0.0546782 | 0.0550869 |
| validation | shifted | 0.0687166 | 0.0443820 | 0.0465297 | 0.0562836 | 0.0610731 | 0.0562985 | 0.0493793 | 0.0533253 | 0.0556691 |

## Additional 2023 AP by direction

| Direction | archive | hybrid | 14.1 | distance | 14.2 | 13.2 | 14.3 | 13.3 | 14.4 |
|---|---|---|---|---|---|---|---|---|---|
| up | 0.0026805 | 0.0033030 | 0.0033271 | 0.0044431 | 0.0040229 | 0.0046713 | 0.0047153 | 0.0051706 | 0.0048988 |
| down | 0.0026357 | 0.0032943 | 0.0033111 | 0.0043741 | 0.0039843 | 0.0045897 | 0.0045908 | 0.0050733 | 0.0047712 |
| left | 0.0026485 | 0.0032998 | 0.0033048 | 0.0044386 | 0.0039939 | 0.0046338 | 0.0046271 | 0.0050970 | 0.0048426 |
| right | 0.0026802 | 0.0033195 | 0.0033382 | 0.0044599 | 0.0040303 | 0.0046785 | 0.0046916 | 0.0051418 | 0.0048757 |

## Additional 2023 paired AP differences, 95% intervals from 2000 event draws

| Trial | Group | View | Archive | Parent | Trial | vs parent | vs archive |
|---|---|---|---|---|---|---|---|
| 14.1 | A | clean | 0.0027908 | 0.0032507 | 0.0034341 | -0.0002238 to +0.0008310 | +0.0000258 to +0.0014583 |
| 14.1 | A | shifted | 0.0027531 | 0.0032450 | 0.0034174 | -0.0002240 to +0.0007260 | +0.0000574 to +0.0014194 |
| 14.1 | B | clean | 0.0026000 | 0.0034376 | 0.0032394 | -0.0004373 to +0.0000577 | +0.0002561 to +0.0010838 |
| 14.1 | B | shifted | 0.0025693 | 0.0033632 | 0.0032232 | -0.0003411 to +0.0001132 | +0.0002823 to +0.0010852 |
| 14.2 | A | clean | 0.0027908 | 0.0041108 | 0.0039409 | -0.0004912 to +0.0001272 | +0.0002653 to +0.0019700 |
| 14.2 | A | shifted | 0.0027531 | 0.0040738 | 0.0039054 | -0.0005078 to +0.0001375 | +0.0003048 to +0.0019575 |
| 14.2 | B | clean | 0.0026000 | 0.0048742 | 0.0041411 | -0.0016125 to +0.0000182 | +0.0004685 to +0.0028554 |
| 14.2 | B | shifted | 0.0025693 | 0.0047841 | 0.0041103 | -0.0015606 to +0.0000878 | +0.0004697 to +0.0028313 |
| 14.3 | A | clean | 0.0027908 | 0.0046883 | 0.0047019 | -0.0004834 to +0.0005473 | +0.0003242 to +0.0038035 |
| 14.3 | A | shifted | 0.0027531 | 0.0046732 | 0.0046470 | -0.0005140 to +0.0004893 | +0.0003299 to +0.0037645 |
| 14.3 | B | clean | 0.0026000 | 0.0046420 | 0.0046749 | -0.0007476 to +0.0007481 | +0.0005974 to +0.0037442 |
| 14.3 | B | shifted | 0.0025693 | 0.0046135 | 0.0046654 | -0.0007148 to +0.0007614 | +0.0006209 to +0.0037873 |
| 14.4 | A | clean | 0.0027908 | 0.0046783 | 0.0044852 | -0.0008956 to +0.0004095 | +0.0001927 to +0.0036431 |
| 14.4 | A | shifted | 0.0027531 | 0.0046394 | 0.0044477 | -0.0008264 to +0.0003921 | +0.0002229 to +0.0036191 |
| 14.4 | B | clean | 0.0026000 | 0.0056344 | 0.0052637 | -0.0013392 to +0.0002316 | +0.0006532 to +0.0053003 |
| 14.4 | B | shifted | 0.0025693 | 0.0056019 | 0.0052465 | -0.0012712 to +0.0002320 | +0.0006479 to +0.0053313 |

Intervals condition on the fitted ensembles and are unadjusted for multiple comparisons.

## Individual mean clean AP and late divergence

| Arm | AP flags (seeds) | Any /6 | AP folds /3 | Any folds /3 | Selected train | Selected val | Last train | Last val |
|---|---|---|---|---|---|---|---|---|
| standard | 43, 44, 45 | 4 | 2 | 2 | 0.068949 | 0.064257 | 0.069823 | 0.063847 |
| hybrid | 46 | 2 | 2 | 3 | 0.064653 | 0.045034 | 0.064957 | 0.044064 |
| 14.1 | 42, 46, 47 | 3 | 3 | 3 | 0.063554 | 0.043914 | 0.064109 | 0.042687 |
| distance | 42, 43, 45, 46, 47 | 5 | 1 | 1 | 0.059000 | 0.052295 | 0.063443 | 0.048381 |
| 14.2 | 45, 46, 47 | 3 | 0 | 1 | 0.057226 | 0.058441 | 0.060869 | 0.054213 |
| 13.2 | 46, 47 | 2 | 0 | 0 | 0.051984 | 0.052327 | 0.056992 | 0.048580 |
| 14.3 | 42, 45, 46, 47 | 4 | 1 | 1 | 0.055502 | 0.047292 | 0.056052 | 0.046036 |
| 13.3 | 45, 46 | 3 | 2 | 2 | 0.057933 | 0.052305 | 0.057413 | 0.050267 |
| 14.4 | 47 | 1 | 0 | 0 | 0.056494 | 0.050385 | 0.055228 | 0.045717 |

Standard is the matched BCE rerun. AP flags indicate rising train AP with falling validation AP in the final interval. Any flag includes falling train BCE with rising validation BCE. Four observations limit resolution. Validation is used in selection.

Run python -m docs.wsts_h14, python -m docs.wsts_h14_eval and python -m docs.wsts_h14_report with saved controls. [Curves and metrics](../runs/wsts_h14/).

## Decision

Retain H13.3 as the additional 2023 distant-detection candidate. No paired 95% event interval for BlurPool versus its own parent excluded zero on these windows, either clean or shifted. H14.4 had the fewest late warnings. It still trailed H13.3 in both seed groups and had greater mean score movement. Its mean training and validation AP both fell from selection to the final checkpoint. The divergence rule does not capture simultaneous deterioration.

H14.1 led pooled and equal-fold AP in held events and reduced registered score movement. It lost on original 2023, and shifted held-event hits beyond 15 pixels fell from 84.25 to 59. H14.2 reduced late warnings relative to H12 but lost additional 2023 AP. H14.3 barely changed AP on additional 2023 and increased seed warnings. Keep controls until independent events are available. This experiment measures whole-image translations only.
