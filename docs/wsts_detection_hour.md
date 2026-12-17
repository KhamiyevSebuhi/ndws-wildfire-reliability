# H4. Detection hour at active pixels

Keep the baseline for the primary distant task. Follow up on the broader new-fire target separately. All cohorts have been inspected repeatedly.

## Input checks and controls

[Band extraction](wsts_fetch_hours.py) recovered band 23 only on active input dates in the 224 selected event files. Positive finite pixels matched the existing detections. [WSTS](https://zenodo.org/records/8006177) observations ranged from 0742 to 2218 as HHMM. We divided by 100 and floored as in the [authors' loader](https://github.com/SebastianGer/WildfireSpreadTS/blob/f62dc49f2c2a6d249c071533ae5340c0d01bfb95/src/dataloader/FireSpreadDataset.py#L640). [WSTS+](https://zenodo.org/records/17584629) had positive integer values 6 through 22 with gaps consistent with the same observation periods. We interpreted them as hours directly. Time zone and midnight handling were not independently established. Zero remains background under the existing mask convention.

[Training and evaluation](wsts_detection_hour.py) used hour/24 on current active pixels in the spare tenth channel. All other inputs retained baseline values, including crop-based distance. No time from tomorrow was used. The shuffled control independently retrained with a fixed permutation among active pixels within each window and used the same procedure for evaluation. Only 400/566 training windows and 117/191 additional 2023 windows had more than one hour. Shuffling retains the hour distribution within each window. Both variants used 95 training events and 680 optimizer steps for each of seeds 42, 43 and 44.

## Three-seed mean AP

Primary AP-new uses pixels more than five pixels from today's observed fire with no detection at that location on the four preceding days. All-new AP covers all eligible pixels without current fire.

| Sample | Primary base | Hour | Shuffled | All-new base | All-new hour | All-new shuffled |
|---|---:|---:|---:|---:|---:|---:|
| 2018 validation | .049349 | .044937 | .039935 | .146441 | .173959 | .150903 |
| 2016 | .014655 | .014931 | .014944 | .050772 | .049289 | .049591 |
| 2022 | .003158 | .003658 | .003372 | .059650 | .072094 | .066122 |
| Original 2023 | .010346 | .014842 | .013721 | .183858 | .204179 | .201525 |
| Additional 2023 | .002369 | .002201 | .002386 | .178581 | .199873 | .194056 |

The original 2023 primary gain was sensitive to seed (deltas -0.003314, +0.004512, +0.012290). On 191 additional windows with 877 primary positives, top 1% recall moved from 13.15% to 13.42%. The paired 95% percentile interval for primary AP change was [-0.000750, +0.000359] against base and [-0.000526, +0.000158] against shuffled, using 2,000 resamples of 37 events. Neither comparison establishes a reliable gain. The all-new improvement may include information about the window as a whole because shuffled hours also improved that metric.

Run python -m docs.wsts_fetch_hours with rasterio and the existing event caches, then python -m docs.wsts_detection_hour in the CUDA environment. [Detailed results](../runs/wsts_detection_hour/summary.json) and [input tests](../tests/test_wsts_hour.py).
