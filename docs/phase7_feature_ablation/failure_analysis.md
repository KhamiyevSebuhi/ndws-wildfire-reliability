# Archived failure analysis

Mean of three per-run AP values on fixed populations, using archived FP16 scores. Small includes empty tiles and at most 19 positives. Fragmented means over two 8-connected components. Near is observed previous zero within two pixels of previous detection. Far exceeds five pixels with a known source. The front is a 3x3 neighborhood containing both detected and non-detected pixels. Wind speed and NDVI split at validation medians, excluding missing weather for wind. Missing and unknown are diagnostic only. See archive_strata.csv for all runs.

|Model|Small|Large|Fragmented|Existing|Near|Far|Shared terrain|Other|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Standard|.36291|.32348|.27137|.48733|.36665|.19505|.29505|.31835|
|ResNet scratch|.27284|.31042|.26251|.46715|.34419|.19704|.29210|.30151|
|MiT ImageNet|.15751|.28117|.23691|.40102|.29142|.17887|.23793|.26920|

The small-tile contrast favors a resolution intervention. Far AP slightly favors scratch ResNet, weakening a universal detail explanation. Shared terrain is not uniformly easier. Differences in prevalence between strata can dominate AP. These summaries cannot estimate the causal contribution to pooled AP because AP is nonlinear. Some missing-weather strata have very few positives. Avoid extrapolating those ranks. The result concerns active detection, not physical spread boundaries.
