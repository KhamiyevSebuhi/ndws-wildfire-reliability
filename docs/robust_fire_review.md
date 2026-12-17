# Distant detections and observation gaps

## Direct audit of the cached observations

A location with no detection on the preceding four days can still have a nearby historical source. I compared today's crop distance with the distance to the union of detections on those four days. I used the same 128-square crops, excluded current detections and past detections at the target, and used tomorrow only for labels. This is a descriptive analysis of reused cohorts.

| Cohort | Windows | Primary positives | Positives beyond 15 today | Of these, within 5 of a past source | Past proximity AP-new | Past proximity AP beyond 15 |
|---|---:|---:|---:|---:|---:|---:|
| Additional 2023 | 191 | 877 | 389 | 216 | .014989 | .016728 |
| Original 2023 | 133 | 1049 | 452 | 116 | .005927 | .004212 |
| 2016 | 164 | 10426 | 5572 | 757 | .006552 | .004500 |
| 2022 | 84 | 919 | 688 | 42 | .001501 | .001532 |

In additional 2023, just 17,005 of 2,710,933 candidates beyond 15 pixels lie within five of an earlier source (0.63%). They account for 216/389 positives (55.5%). Nine events contribute those 216, with Idaho ID4470311374220230719, California CA4177812304120230815 and New Mexico NM3371010845920230715 contributing 66, 60 and 49 respectively. Together these three contribute 81%. Across the full primary mask the corresponding count is 493/877 in 52,004 candidate pixels. The remaining 173 beyond 15 and farther than five from historical detections deserve their own diagnostic.

On this cohort a deterministic historical proximity score beats the [fixed-band graph](wsts_ssl_replicate.md). On the other three cohorts it loses. A global fallback to this rule could fit the composition of one sample. The event concentration also limits inferences about new fires. Confirm coordinate registration across adjacent dates before interpreting individual detections.

## Observation mechanism and prior work

- [Gerard et al., NeurIPS 2023, sections 2 and 5](https://papers.nips.cc/paper_files/paper/2023/file/ebd545176bdaa9cd5d45954947bd74b7-Paper-Datasets_and_Benchmarks.pdf) use daily VIIRS active detections as a proxy for spread and document missing detections within event dates. The original sampling frame selects large historical events. The [WSTS+ release](https://zenodo.org/records/17584629) expands the years. Neither a first detection nor a long jump establishes a new ignition or physical ember transport.
- [Satellite data likelihood for wildfire assimilation, 2018](https://par.nsf.gov/servlets/purl/10280979) models detection given fire arrival. [Object-based VIIRS tracking, 2022](https://www.nature.com/articles/s41597-022-01343-0) follows spatiotemporal fire objects. These motivate testing historical source continuity before introducing a larger temporal network.
- [NASA's VIIRS 375 m guide, Table 1](https://www.earthdata.nasa.gov/s3fs-public/2024-07/VIIRS_C2_AF-375m_User_Guide_1.0.pdf) separates cloud, unprocessed, land and detected fire classes in the swath fire mask. The [project cache](wsts_archive.py) reduces a different daily detection layer to finite positive values. Its zero cannot recover swath QA. Any coverage feature needs timestamped, georegistered matching swaths and explicit missingness.
- [Yang et al., 2026 preprint](https://arxiv.org/pdf/2603.09042) evaluate reconstruction followed by forecasting on WSTS under synthetic point and block corruption. This motivates a robustness stress test. It does not establish a clean-input gain on this rare-pixel task. The [existing SSL experiment](wsts_band_ssl_budget.md) reconstructs yesterday during pretraining and discards the reconstruction head.

## Architecture test

[Current edges](../src/models/fire_graph.py) originate from today's active 8×8 patches. The [loader](wsts_temporal_pilot.py) exposes history to the CNN, and [earlier work](wsts_history_proximity.py) already supplied a distance channel to a U-Net. A distinct hypothesis is to permit a separate historical message only where the graph lacks a nearby current source.

1. Freeze the baseline for a diagnosis. Score historical distance alone, then compare within the four fixed strata formed by today at (5,15] or beyond 15 and history at up to five or farther. Report prevalence, AP, global top 1% allocation and local precision at matched alert counts. Preserve windows with empty history.
2. Add one nearest historical patch without current activity as an optional source. Keep all current edges. Reuse the message projection, give a small zero-initialized residual access to distance, days since detection and repeated-day support. Skip the residual for empty histories. Never impute old activity as observed today or assign today's wind to historical movement. Compare to a parameter-matched distance-only correction and a shuffled-age control.
3. Hold whole events together, block nearby overlapping footprints and dates, and tune only within training folds. Check sensitivity to leaving each dominant event out. Require a consistent gain across held events and seed groups with no material degradation on the history-distant remainder. Record validation AP and BCE at every check. Use genuinely untouched data for any final claim.
4. For a synthetic missing-observation challenge mask only past input blocks at first. Recompute all dependent features and fix the uncorrupted evaluation mask for comparison. For masking today, also recompute source edges, detection hour and distance and report changes in eligibility separately. Never expose future QA, tomorrow's detections or event end dates as predictors.

## Reproduction

Run this diagnostic from the repository root with the cached fire arrays. It mirrors the ordinary crop in [load_windows](wsts_temporal_pilot.py) and uses [stepwise AP](../src/metrics.py).

~~~python
import numpy as np
from pathlib import Path
from scipy.ndimage import distance_transform_edt
from docs.wsts_exposure_eval import NEW_2023,DATA_2023, DATA_2016,DATA_2022
from src.metrics import average_precision
for folder,year in [(NEW_2023,2023),(DATA_2023,2023),(DATA_2016,2016),(DATA_2022,2022)]:
 paths=sorted(folder.glob(f"{year}_fire_*.npz"))
 scores=[];ys=[];seen=[];cur=[]
 for path in paths:
  fire=np.load(path)["fire"].astype(bool)
  pos=0
  for today in range(4,len(fire)-1):
   rows,cols=np.nonzero(fire[today])
   if not len(rows):continue
   r=int(np.clip(np.median(rows)-64,0,fire.shape[1]-128))
   c=int(np.clip(np.median(cols)-64,0,fire.shape[2]-128))
   x=fire[today-4:today+2,r:r+128,c:c+128]
   if not x[-2].any():continue
   d=distance_transform_edt(~x[-2])
   h=x[:4].any(0)
   dh=distance_transform_edt(~h) if h.any() else np.full(h.shape,np.inf)
   m=(d>5)&~h
   scores.append((1/(1+dh[m])).astype('f'));ys.append(x[-1][m]);cur.append((d[m]>15))
   pos+=((d>15)&m&(dh<=5)&x[-1]).sum()
  if pos:seen.append((int(pos),path.stem))
 a,b,c=map(np.concatenate,[scores,ys,cur])
 print(folder,len(scores),b.sum(),c.sum(),b[c].sum(),(c&(a>=1/6)).sum(),(c&(a>=1/6)&b).sum(),average_precision(a,b),average_precision(a[c],b[c]),sorted(seen,reverse=True)[:3])
~~~
