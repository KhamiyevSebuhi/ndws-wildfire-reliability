# Environmental inputs and spatial reliability

## Full validation

We replaced each channel group by normalized zero while holding labels, masks and model weights fixed. Original, earlier and expanded A1 are AP-selected seed 42. Transfers are means of three terminal scores for seeds 42–44. New AP restricts to known raw previous zero and valid next day. The model receives a separate binary detection channel.

|Model|Intact AP|All environment zero|Previous zero|Intact new AP|Environment zero new AP|Previous zero new AP|
|---|---:|---:|---:|---:|---:|---:|
|Original A1|.26939|.19888|.13782|.23193|.15725|.12293|
|Earlier mix A1|.26170|.19620|.12499|.22267|.14950|.11194|
|Expanded mix A1|.26466|.17890|.14605|.22062|.14225|.13323|
|Earlier transfer U-Net|.30764|.26141|.15192|.25855|.21857|.13818|
|Expanded transfer U-Net|.31070|.25685|.16082|.26324|.22006|.14780|

Increasing the supplemental share from 33.46% to 54.54% coincided with **greater** A1 sensitivity to environmental removal. AP fell .08576 versus .06550 earlier and .07051 on NDWS. Weather removal alone cost .02396 versus .01155 earlier. Sensitivity to previous fire remained larger than to environment for all five rows. A network could use the all-zero pattern to distinguish sources and react differently to atypical inputs. Joint removal also disrupts correlations among channels. These interventions cannot identify a causal effect of weather, rule out a domain shortcut or separate mixture share from longer training.

![Sensitivity and assessment recall](../../report/figures/phase10_final/reliability.png)

Weather comprises channels 1–6. Terrain includes population (0 and 9). Vegetation* includes drought index, NDVI and energy release component (7, 8, 10). See [intervention scores](../../results/phase10_final/environment.csv).

## Spatial errors

We reused Yaqub’s assessment convention, sorting the first 625 indices of NumPy’s seed-2026 validation permutation. These tiles were already part of validation. There are 2,504,914 valid targets with 36,542 positives. We allocated 1% of all valid assessment pixels, sharing fractional boundary mass across ties. Each cell below is the percentage of stratum positives reached under the same global allocation. The strata overlap.

|Model|All|New|Adjacent|Far|Outer|Small|Unknown previous|FP / FN at .5|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Original A1|24.70|18.20|37.49|9.82|4.06|22.30|6.96|1367 / 35107|
|Earlier mix|23.82|15.57|36.86|7.61|1.70|20.74|3.16|185 / 36317|
|Expanded mix|24.85|17.67|37.15|9.56|4.40|20.16|1.90|2153 / 34629|
|Earlier transfer|26.76|18.07|33.34|11.33|1.60|48.46|15.82|21195 / 24880|
|Expanded transfer|27.06|17.76|32.97|11.54|2.15|48.07|14.77|22137 / 24420|

Adjacent means new candidates within √2 pixels of a detection. Far requires finite distance above five pixels. Outer means new candidates outside the central 32 × 32. Small tiles have at most 19 target detections including empty tiles. Unknown previous has only 158 positives. No-source cells were absent here. Transfer counts are rounded means.

T2 improved new AP (.24419 to .24711) while global allocation recovered a smaller share of new positives. Outer AP fell .08986 to .08636 despite improved outer recall. The weakest intersection was distant outer spread. T2 captured **zero of 4,725** such positives in each primary seed. Expanded A1 reached about .13% there. Region-specific ranking, global alert allocation and probability scale answer different questions. The large FP increase from earlier to expanded mixed A1 at .5 accompanies only a modest shift in ranking. See [regional AP, counts and alerts](../../results/phase10_final/spatial.csv). No deployment threshold or calibration was fitted.
