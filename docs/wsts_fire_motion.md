# H7. Learned displacement and direct detection

Keep the five-day U-Net. H7 improved primary AP in the original 2023 sample only. The same weights with transport disabled did slightly better there.

The [model](../src/models/fire_motion.py) adds a residual branch to the direct segmentation logit. Two decoder outputs parameterize backward sampling offsets bounded by 12 pixels per axis. Bilinear sampling moves the current binary mask, inverse distance channel and 5 × 5 averaged mask. A learned fusion layer uses the sampled fields, decoder features and offset channels. Both branches train on the combined next-day target. No physical flow labels or separate ignition labels are available, so these offsets cannot be interpreted as observed trajectories.

Static keeps all 486,468 parameters but trains without resampling. Unwarped disables resampling only at inference on the motion weights. Both trained variants use seeds 42, 43 and 44 with 680 steps per seed on 95 events and 566 windows. The baseline has 483,745 parameters.

| Cohort | Base | Motion | Static | Unwarped |
|---|---:|---:|---:|---:|
| 2018 validation | .049349 | .043263 | .035916 | .043595 |
| 2016 | .014655 | .014026 | .014747 | .013993 |
| 2022 | .003158 | .002763 | .002907 | .002768 |
| Original 2023 | .010346 | .010713 | .010698 | .010928 |
| Additional 2023 | .002369 | .002243 | .002266 | .002273 |

Primary AP-new pools pixels over five pixels from current fire with no observed fire there on the previous four days. On 191 additional windows motion lost to base on all three seeds. Its paired 95% percentile interval against base spans zero [-0.000540, +0.000228] across 2,000 event resamples. Relative to unwarped the interval was [-0.000059, -0.000012]. All-new AP rose from .178581 to .183809 and top 1% primary recall rose from 13.15% to 13.38%. These are repeatedly used development cohorts.

Run python -m docs.wsts_fire_motion then python -m docs.wsts_fire_motion_eval with CUDA and the benchmark caches. [Training](wsts_fire_motion.py) · [Evaluation](wsts_fire_motion_eval.py) · [Results](../runs/wsts_fire_motion/summary.json)
