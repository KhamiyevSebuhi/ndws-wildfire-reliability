# Q1 – WSTS reflectance availability pilot

**Keep the archived BandGraph.** This tests five observation indicators derived from reflectance. It cannot establish the utility of actual active-fire visibility masks.

## Inputs and safeguards

[Extraction](wsts_archive.py) flags a daily I1/I2 pair as valid if both scaled values are in [0, 1.6] and their sum is positive. Q1 appends the five invalidity flags from t−4 through t. No t+1 variable is used as input. Missing reflectance can have multiple causes. The flag does not distinguish smoke, cloud, missing data or failure to detect active fire. The historical cache includes days preceding each anchor. The 566 training windows have 195 fully invalid day-crops out of 2,830, counting overlapping dates repeatedly.

The local archive lacks [VIIRS FireMask classes](https://www.earthdata.nasa.gov/s3fs-public/2025-06/VIIRS_C2_AF-375m_User_Guide_1.2.pdf). The [LAADS download service](https://ladsweb.modaps.eosdis.nasa.gov/learn/download-files-using-edl-tokens/) requires authenticated access. No Earthdata credentials were configured for the local job. Q2 exclusion of unknown labels was not attempted. Never infer next-day availability from which days were cached around active anchors.

Only the first convolution was widened. Extra weights start at zero and the graph uses the original ten channels. Initial predictions agreed on two examples. IDs, labels and eligibility matched saved datasets. Primary AP-new uses distance >5 from current fire and no detection at that pixel on t−4 through t−1. Training uses the BandGraph weighted BCE control, not H14.1. H5 standard is an existing matched rerun, distinct from the archived reference. Both are reported to show training variability.

## Event splits

Seed 48, 95 events, proportional updates. Select among four checkpoints on the same 2018 validation set as both controls, maximizing AP within 5% of minimum validation BCE. This is a matched diagnostic, not nested selection.

| AP-new | Archive | H5 standard | Q1 |
|---|---:|---:|---:|
| Fold 0 | .033582 | .036260 | .022253 |
| Fold 1 | .093665 | .094874 | .064165 |
| Fold 2 | .014902 | .011979 | .012182 |
| Equal fold mean | .047383 | .047704 | .032867 |
| Pooled | .032599 | .029819 | .025019 |
| Pooled >15 | .003486 | .003361 | .002742 |

Paired 2,000-event-resample 95% interval for pooled Q1 minus archive [−.015063, −.001604], versus H5 [−.012901, +.002376]. These condition on fixed models, ignore fold training dependence and do not describe uncertainty on the equal-fold mean.

## Previously examined 2023 additional cohort

566 training windows, 680 updates, three seeds 42–44. Average scores before AP. 37 events, 191 windows, 877 positives, 2,997,507 eligible pixels. Archive scores verified against the frozen ensemble cache.

| Measure | Archive | H5 standard | Q1 |
|---|---:|---:|---:|
| AP-new | .002774 | .002434 | .002571 |
| AP-new >15 | .001065 | .000723 | .000623 |
| Hits in 29,975 alerts | 113 | 100 | 113 |
| Hits >15 in same budget | 4 | 2 | 1 |
| AP with ≥1 invalid day at that pixel | .003999 | .003718 | .003136 |
| AP with all five valid | .002572 | .002170 | .002533 |

Q1 trailed archive on each individual seed. Paired intervals for overall AP differences versus archive [−.000663, +.000248] and H5 [−.000330, +.000904] include zero. This cohort was already used in development. No claim of independent confirmation.

## Late divergence

From step 510 to 680, seed 42 Q1 training BCE fell .002530 while validation BCE rose .000822. Both APs improved. For seed 44 train AP rose .004086 while validation AP fell .002121. Seed 43 showed neither warning. Q1 and H5 both flagged 2/3 full runs, and Q1 flagged 1/3 folds versus H5 2/3. Four checkpoints give limited sensitivity. The last checkpoint was selected for all full Q1 runs. No reliable improvement in generalization.

## Reproduction

Run from the repository with the previous WSTS caches, H5 controls and CUDA.

~~~text
python -m docs.wsts_obs_proxy
python -m docs.wsts_obs_full
python -m docs.wsts_obs_eval cv
python -m docs.wsts_obs_eval additional
~~~

[Fold curves and metrics](../runs/wsts_q1_reflectance/cv.json) · [Full runs and metrics](../runs/wsts_q1_reflectance/additional.json)
