# Conservative augmentation for hour-aware wildfire graphs

Keep the existing no-augmentation reference. Horizontal reflection is the leading candidate for replication, with uneven results across events. The control here is the previously fitted three-seed cosine + dropout recipe. Comparisons to the six-seed V1 ensemble are outside this experiment.

## Sources and design

The [WSTS authors' loader](https://github.com/SebastianGer/WildfireSpreadTS/blob/f62dc49f2c2a6d249c071533ae5340c0d01bfb95/src/dataloader/FireSpreadDataset.py#L365-L435) crops, rotates by multiples of 90 degrees and reflects inputs and labels together, correcting directional angles. [Huot et al.](https://arxiv.org/pdf/2112.02447#page=4) also use geometric augmentation on NDWS. Neither establishes the best transform for the distant WSTS+ target. Our 25% rate and four-pixel bound are experimental choices.

V1 uses binary fire histories, distance, vector wind, wind validity and detection hour. Image color jitter has no scene-wide interpretation for this stack. We avoided rescaling, interpolated rotations, synthetic borders, mixing events and temporal reversal. A horizontal reflection keeps north and south fixed but can alter east-west priors. An integer recrop preserves orientation and pixel scale but can change which edge labels are included.

- Horizontal reflects all five days, scalar fields, validity, detection hour and next-day labels along the width axis. Negate column wind (channel 7) after reflection and retain row wind (6). Rebuild the graph from the transformed fields. This preserves relative wind alignment for corresponding sources and destinations, subject to ties.
- Shift precomputes one candidate per training window using independent integer row and column offsets from −4 through 4 (seed 2026). Clip to the original event extent. Revert if the current active pixel set would change. The target does not select the crop. Recompute distance in the new 128 × 128 crop. 493 of 566 windows had a different current mask position.
- Each training draw independently requests the alternate view with probability .25. The two variants use matching request streams independent of model RNG. 4,043 of 16,320 draws requested a transform per variant. The shift can fall back to the original view. Training diagnostics, validation and evaluation use the unchanged data.

## Results

Each variant used 95 training events, seeds 42–44, cosine decay, 15% bottleneck dropout and the same [checkpoint rule](wsts_v1_regularization.md). All six runs reached 680 updates. Horizontal selected steps 510, 510 and 680. Shift selected 680, 680 and 510. Selection used the highest 2018 validation ensemble AP. We excluded the additional 2022 sample. Earlier cohorts have been inspected repeatedly.

Primary AP-new uses pixels over five pixels from current detections with no detection there in the four preceding days. Values are AP after averaging three prediction maps.

| Cohort | Control | Horizontal | Shift | Horizontal vs control |
|---|---:|---:|---:|---:|
| 2018 validation | .069227 | .078628 | .073541 | +13.58% |
| 2016 | .018240 | .018992 | .019870 | +4.12% |
| 2022 | .004430 | .004526 | .004294 | +2.15% |
| Original 2023 | .018368 | .015915 | .021710 | −13.36% |
| Additional 2023 | .002592 | .002787 | .002346 | +7.52% |

On 191 additional windows, top 1% recall rose from 11.63% to 15.05% for reflection and fell to 10.15% for shift. The paired 95% percentile interval for reflection minus control was [−.000206, +.001114] from 2,000 event resamples. Reflection reduced top 1% recall on the three other evaluation cohorts. Its mean train / validation BCE was .14153 / .13719 compared with .14054 / .13989 for control. There is no clear evidence of an increased train–validation gap or a reliable improvement across all conditions. Repeat on event-grouped folds before adopting either transform.

Run python -m docs.wsts_v1_augmentation then python -m docs.wsts_v1_augmentation_eval in the existing CUDA environment. [Transforms](wsts_v1_augmentation.py) · [Checks](../tests/test_wsts_augmentation.py) · [Training curves](../runs/wsts_v1_augmentation/training.json) · [Evaluation](../runs/wsts_v1_augmentation/evaluation.json)
