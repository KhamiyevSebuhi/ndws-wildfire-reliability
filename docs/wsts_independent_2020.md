# WSTS 2020 independent event comparison

H14.1 had the highest observed primary AP-new in both seed groups. None of the three paired intervals against archive excludes zero. Keep archive as the reference. H14.1 is a candidate for further independent confirmation. No model was fitted, calibrated, tuned or combined with another architecture on this sample.

## Frozen sample

[Original WSTS archive](https://zenodo.org/records/8006177), 2020. The [manifest](../runs/wsts_independent_2020/manifest.json) fixed event IDs and date paths, four models, seeds and primary endpoint before inference. SHA-256 d8b85f834430c4eaae7a369358eb913abe8574c107b612ac34b0c3a4eaa1eba8. The [weight inventory](../runs/wsts_independent_2020/checkpoints.json) records the 24 selected checkpoint hashes.

Of 201 events, 178 had 14 consecutive days. Prior experiments used 72, leaving all 106 remaining events. The [identity audit](../runs/wsts_independent_2020/identity.json) found no ID overlap with 384 previous events or duplicate dated fire-mask sequences in the 2020 sample. Event 2020_fire_24104857 yielded no usable window. The evaluated 105 events include 85 with positive labels in the primary region. The other 20 contribute negatives to pooled AP. This is an event holdout within a previously examined year. It does not establish spatial separation or independence between nearby fires.

Use the established centered 14-day interval, 128 by 128 crop and clean 10-channel inputs. Decode original band 23 HHMM as floor(HHMM/100) divided by 24. Use only current-day time. The 626 windows have 9,517,702 eligible pixels and 19,314 positives. Eligibility requires valid target, distance over five crop pixels from current detections and no detection at that pixel in the preceding four days. No observed fire does not establish absence of fire.

## Primary AP-new

A averages predictions of seeds 42-44, B seeds 45-47. Average their two pooled AP values. Each paired 95% percentile interval uses 2,000 resamples of whole events with the same draw for both groups and all models. Intervals condition on these checkpoints and are unadjusted for multiple comparisons.

| Model | A | B | Mean | Relative change | Difference vs archive and 95% interval |
|---|---:|---:|---:|---:|---|
| Archive | .030662 | .029162 | .029912 | reference | reference |
| H13.3 | .029085 | .027617 | .028351 | -5.22% | -.001561 [-.004210, +.001184] |
| H14.1 | .031246 | .031607 | .031427 | +5.06% | +.001514 [-.001472, +.004130] |
| H14.4 | .028465 | .028091 | .028278 | -5.46% | -.001634 [-.004951, +.001342] |

H14.1 beat archive in 53 of 85 positive events on mean within-event AP. Removing the largest event by positive count (2020_fire_24332939, 3,490 positives) left AP .033639 versus archive .031698. The event-weighted mean among positive events was .043664 versus .041097.

## Secondary checks

Averages of hits over two groups can be fractional. The global top 1% contains 95,177 alerts. The region over 15 pixels contains 8,118 positives. The fixed distant budget uses the archive count within each group, 8,376 in A and 7,347 in B.

| Model | Hits | Precision | Recall | AP over 15 | Alerts over 15 | Hits over 15 | Hits at fixed distant budget |
|---|---:|---:|---:|---:|---:|---:|---:|
| Archive | 4385.5 | 4.61% | 22.71% | .003576 | 7861.5 | 20.5 | 20.5 |
| H13.3 | 4282 | 4.50% | 22.17% | .002639 | 11640.5 | 60 | 38 |
| H14.1 | 4691.5 | 4.93% | 24.29% | .003492 | 2907.5 | 2.5 | 13.5 |
| H14.4 | 4282.5 | 4.50% | 22.17% | .002845 | 11694.5 | 59.5 | 38.5 |

H14.1 allocates fewer alerts beyond 15 pixels and still trails at equal distant budget. H13.3 and H14.4 find more distant positives at the specified cutoffs, while their distant AP across thresholds is lower than archive. Gains previously observed on additional 2023 events did not consistently transfer. Future model changes require another independent sample.

## Reproduction

Run the following from the repository with saved checkpoints and the original manifest. The downloader needs rasterio and Zenodo range access.

~~~text
python -m docs.wsts_independent_fetch
python -m docs.wsts_independent_audit
python -m docs.wsts_independent_eval
~~~

[Per-event metrics and complete results](../runs/wsts_independent_2020/summary.json)
