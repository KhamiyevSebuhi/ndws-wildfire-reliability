# WSTS+ source geometry and detection timing

## A measured crop effect

[The window loader](wsts_temporal_pilot.py) computes the nearest active pixel and wind alignment after a 128 × 128 crop. An active pixel outside this crop can be closer. I checked the [additional 2023 development sample](experiment_results.md) using only observations available on the input day for distance. The next day supplies labels only.

Of 2,997,507 eligible pixel observations in 191 windows, 103,143 have a shorter distance on the full event grid. They include 52 of the 877 positives. Of those 103,143 observations, 549 (including 10 positives) lie within five pixels of a source on the full grid.

| Mask held fixed within row | Positives | Crop distance AP-new | Full-grid distance AP-new |
|---|---:|---:|---:|
| Original primary mask | 877 | 0.00295575 | 0.00335502 |
| Original mask intersected with full-grid distance > 5 | 867 | 0.00287511 | 0.00292357 |

Both scores are deterministic nearest-fire rules. The relative gain drops from 13.5% to 1.7% when the ten near-source positives and 539 negatives are excluded. This sensitivity limits the evidence for better distant prediction. No neural model was retrained. Even the full grid is bounded by the event raster.

**Experiment.** Keep the original mask in a separate array before changing features. First replace just input distance, then also recompute wind alignment from full-grid nearest-source coordinates. Use identical crops, seeds and checkpoints selection rules. Evaluate both rows for every model and report paired event bootstrap intervals. Use a disjoint sample for confirmation.

## Restore timing while retaining binary detections

[Gerard et al., sections 3–5](https://papers.nips.cc/paper_files/paper/2023/file/ebd545176bdaa9cd5d45954947bd74b7-Paper-Datasets_and_Benchmarks.pdf) describe an hour of last active detection per pixel. Their persistence rule using only the final overpass performed worse than retaining the day’s detections. They discuss variable coverage and obscuration. The [original loader](wsts_archive.py) and [extension loader](wsts_plus_external.py) reduce the raw band to finite positive values as a Boolean mask. The [extension record](https://zenodo.org/records/17584629) describes the four additional years but does not specify the hour encoding.

**Experiment.** Inspect source-band histograms, units, time zone, midnight and missing-value codes for both archives before interpreting time. If consistent, keep all binary observations, add normalized hours from the latest detection to the input cutoff at each active source and propagate that age from the nearest source. Compare against an identical pipeline shuffling timestamps among sources within each day. Never infer absence of fire solely from missing coverage. Keep tomorrow’s data out of features.

## Reproduce the geometry check

Run from the repository root with the local event cache, NumPy, SciPy and scikit-learn. The cache contains the event grids before cropping.

```python
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt as edt
out = []
arr=[]
for p in sorted(Path('data/raw/wsts_plus_2023_confirmation_wind').glob('2023_fire_*.npz')):
    f = np.load(p)['fire'].astype(bool)
    for t in range(4,len(f)-1):
        y,x = np.nonzero(f[t])
        if not len(y): continue
        r,c = [int(np.clip(np.median(a)-64,0,n-128)) for a,n in zip([y,x],f.shape[-2:])]
        s = np.s_[r:r+128,c:c+128]
        if not f[t][s].any(): continue
        d = edt(~f[t][s])
        full = edt(~f[t])[s]
        m = (d>5) & ~f[t-4:t].any(0)[s]
        target = f[t+1][s]
        arr.append(np.stack([target[m],d[m],full[m]]))
        out.append([1,m.sum(),(target&m).sum(),(m&(full<=5)).sum(),(target&m&(full<=5)).sum(),(m&(full<d)).sum(),(target&m&(full<d)).sum()])
print(np.sum(out,axis=0))
from sklearn.metrics import average_precision_score
labels,crop,full = np.concatenate(arr,axis=1)
for dist in (crop, full):
    print(average_precision_score(labels, 1/(1+dist)))
common = full > 5
for dist in (crop,full):
    print(average_precision_score(labels[common], 1/(1+dist[common])))
```
