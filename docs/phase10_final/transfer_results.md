# Does the larger supplemental pool improve transfer?

[Registered comparisons](preregistration.md) · [terminal scores](../../results/phase10_final/transfer.csv) · [paired differences](../../results/phase10_final/paired.csv) · [rule outcomes](../../results/phase10_final/effects.csv) · [samplers and exposure counts](../../configs/phase10_final/registry.json)

T0, T1 and T2 use Sanan’s U-Net, 6,552 AdamW steps at batch 32 (209,664 presentations). Positive weight three, BCE divided by valid pixel count, shared base rate .001, cosine over fourteen blocks of 468, decay .0001. Optimizer state continues across the switch. Initial tensor digests agree within seed. The first 2,184 updates draw original NDWS for T0, earlier mask pairs for T1 or expanded pairs for T2. The following 4,368 NDWS updates have identical batch indices and rates. T3 starts fresh on the suffix alone, matching 139,776 NDWS presentations and the suffix rates. No checkpoint selection.

T2 sees all 17,973 rows in 69,888 presentations. Each seeded permutation drops 21 rows to fill batches. Depending on seed, 2–6 rows occur twice, 1,992–2,000 three times and 15,971–15,975 four times. T1 has 9.28 presentations per available row on average versus 3.89 in T2. Diversity and repetition change together.

|Seed|T0 AP|T1 AP|T2 AP|T3 AP|T2 − T0|T2 − T1|T2 new AP|T2 recall at 1%|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|42|.29800|.31239|.31561|.31679|+.01761|+.00322|.26959|29.26%|
|43|.29847|.30851|.31258|.28958|+.01412|+.00407|.26351|29.09%|
|44|.29334|.30203|.30391|.30499|+.01058|+.00188|.25661|28.66%|
|101|.29664|.29868|.30669|—|+.01005|+.00801|.25694|29.16%|
|202|.29867|.30564|.31079|—|+.01212|+.00515|.26106|28.93%|
|303|.30683|.30731|.30714|—|+.00032|−.00017|.25672|29.02%|

|Arm / seeds|AP ± sample SD|New AP ± SD|Recall ± SD|F1 ± SD|
|---|---:|---:|---:|---:|
|T0 42–44|.29660 ± .00284|.24648 ± .00321|.28531 ± .00137|.34655 ± .00412|
|T1 42–44|.30764 ± .00523|.25855 ± .00683|.28788 ± .00303|.34618 ± .00616|
|T2 42–44|.31070 ± .00607|.26324 ± .00649|.29006 ± .00307|.35171 ± .01275|
|T3 42–44|.30378 ± .01364|.25344 ± .01377|.28352 ± .01283|.35007 ± .01166|
|T0 additional|.30071 ± .00539|.25063 ± .00547|.28714 ± .00275|.34468 ± .00222|
|T1 additional|.30388 ± .00458|.25587 ± .00455|.28782 ± .00486|.34827 ± .00517|
|T2 additional|.30821 ± .00225|.25824 ± .00244|.29037 ± .00117|.34659 ± .00517|

|Paired contrast|AP gain ± SD|New AP gain ± SD|Recall gain ± SD|AP wins|Rule|
|---|---:|---:|---:|---:|---|
|T2 − T0 primary|.01410 ± .00352|.01675 ± .00415|.00475 ± .00170|3/3|Pass|
|T2 − T1 primary|.00306 ± .00111|.00469 ± .00099|.00218 ± .00178|3/3|Below .010|
|T2 − T3 primary|.00692 ± .01393|.00980 ± .01217|.00654 ± .01303|1/3|Below .010 and two wins|
|T2 − T0 additional|.00750 ± .00630|.00761 ± .00634|.00323 ± .00339|3/3|Below .010|
|T2 − T1 additional|.00433 ± .00415|.00237 ± .00372|.00255 ± .00603|2/3|Below .010|

![Seed pairs with primary and additional cohorts separated](../../report/figures/phase10_final/transfer.png)

The AP line denotes the cohort mean criterion. Primary T2 versus T0 passed all four conditions and triggered all additional seeds. All six improved AP and new AP, five improved recall. The additional cohort replicated the direction but fell short on magnitude. Descriptive six-seed AP means were .29866 / .30576 / .30946 for T0 / T1 / T2. Paired gains against T0 and T1 were .01080 ± .00583 and .00370 ± .00281. Neither cohort independently cleared the expansion-specific criterion over T1. Seed 303 nearly tied T0. The T3 mean gap depends on seed 43. Reduced NDWS exposure, source order and initialization before the suffix remain plausible contributors. Seeds measure optimization variability on the same examples.

## SegFormer transfer

A1 used a fixed .001 rate and masked focal for 4,680 expanded steps (149,760 presentations, every supplemental row 7–9 times), then 9,360 identical NDWS steps to the prior transfer. At 14,040 updates the five seed-42 endpoints were as follows.

|Source|AP|New AP|Recall at 1%|
|---|---:|---:|---:|
|NDWS|.22816|.18075|25.52%|
|Earlier mixed continuation|.23396|.18267|25.17%|
|Expanded mixed continuation|.23725|.19445|24.29%|
|Earlier transfer|.23466|.18517|25.18%|
|Expanded transfer|.23369|.18478|25.26%|

Expanded transfer gained .00554 AP over NDWS with lower recall and lost .00097 to previous transfer. The extension rule failed. Seeds 43 and 44 were deliberately omitted. See [continuation caveats](segformer_comparison.md).
