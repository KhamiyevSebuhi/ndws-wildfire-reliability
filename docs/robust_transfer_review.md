# Cross-domain experiments for robust distant detection

These are hypotheses for the WSTS fixed-band graph. None has been validated here. The immediate decision is whether the graph contribution helps the difficult cases enough to justify another trainable mechanism.

## 1. Diagnose the residual before adding a gate

[GraphUNet](../src/models/fire_graph.py) adds a projected message to the bottleneck. [BandGraph](../src/models/band_graph.py) gates individual edges, then gives the available distance bands a unit sum of weights. A destination with one valid band assigns it weight one. Edge gates, cancellation and projection can already suppress the update. A large band weight alone does not imply harmful influence.

In transformer experiments [Bondarenko et al. (2023)](https://arxiv.org/abs/2306.12929) studied attention heads learning to make partial or negligible residual updates. [Qiu et al. (2025)](https://arxiv.org/abs/2505.06708) tested query-dependent sigmoid gating after attention in language models. Neither paper measures satellite forecasting. Their transferable question is whether a destination needs to control the **total** incoming update after the sources have competed.

1. Freeze each held-event model in evaluation mode. Scale only the projected message by 0, 0.5 and 1. Keep input, decoder, target, masks and global budget identical. Verify gain 1 reproduces the reference. Record relative residual norm and per-event hit changes. A zero-gain intervention can disrupt co-adapted features, so it cannot replace a separately trained graph-free control.
2. If amplification or suppression appears context-dependent across folds, test one scalar gain per destination, 2 × sigmoid(w·q + b), on the final message before projection. q is the existing 16-dimensional destination embedding. Initialize all 17 parameters at zero for exact unit gain. Compare against a bias-only scalar gain and unchanged bands. Log gain quantiles and the fraction of near-zero or saturated gains. Preserve the zero message on empty graphs.
3. Drop the conditional gate if a constant matches it or gains depend on one event. [Source ranking and wind-gate trials](wsts_band_trials.md), [adaptive neighbor counts](wsts_v1_discrete.md) and [edge dropout](wsts_exterior.md) make more routing complexity a poor default.

## 2. Seismology as a low-capacity rival

[Ogata (1998)](https://www.ism.ac.jp/editsec/aism/50/21.html) modeled earthquake occurrence in space and time with ETAS and inverse-power kernels. In [EarthquakeNPP](https://arxiv.org/abs/2410.08226), three neural point processes failed to surpass ETAS on spatial or temporal log-likelihood. That result motivates a strong classical control here without establishing any wildfire performance expectation.

Test a fixed score on training folds. For each day lag d from 0 through 4, convolve the binary detection mask with K(r) = (1 + (r/5)^2)^(-1.5) using zero padding. Sum the maps with weights 2^(-d). Distances are in input pixels. Compare today-only, five-day and nearest-current-distance ranking. Parameters are proposed constants for a diagnostic. There is no need to estimate a point process or infer causality. This score includes all source pixels and ages, unlike [pointwise distance fusion](wsts_hybrid.md) and the [learned displacement branch](wsts_fire_motion.md). Repeated observation of a large fire can dominate the sum. Inspect dependence on visible fire area and distance to crop edge. A constant background rate cannot change rank. Avoid learning a spatial background map from event-centered crops.

## 3. Separate displacement errors from absent evidence

[Earlier evaluation notes](research_evaluation.md) suggested neighborhood verification. [Lagerquist and Ebert-Uphoff (2022)](https://arxiv.org/abs/2203.11141) investigated neighborhood and spectral loss functions for thunderstorm forecasting. [Yan et al. (2024)](https://arxiv.org/abs/2410.23159) report improved precipitation skill with a trade-off in pixel accuracy for Fourier-based training. For this project retain exact-pixel AP as the selection criterion.

On identical global top 1% maps compare exact, 3×3 and 5×5 neighborhood fractions skill against a distance control. Use identical eligible denominators, omit neighborhoods with no eligible cells, and mark an entirely empty comparison undefined. Compute within windows, aggregating numerator and denominator across them. Diagnose both (5,15] and >15 separately. If near-misses consistently explain errors, compare unchanged BCE to BCE plus one weak masked 3×3 local fraction error term on training folds. Normalize the auxiliary coefficient once on a training-only pilot to 5% of the BCE gradient norm. Retain strict targets and guard against blurred false alarms. If neighborhood skill stays poor, deprioritize spatial smoothing.

## 4. Instance imbalance as a conditional follow-up

[Blob loss (2022)](https://arxiv.org/abs/2205.08209) addresses large lesions dominating voxel objectives. The [BiCC preprint (2026)](https://arxiv.org/abs/2609.30223) explicitly considers predicted false-positive components. Here connected detections may merge unrelated fires or fragment through missed observations. Components are descriptive groups only.

Measure recall by true component size and false-positive components per window at fixed global budget. Label the uncut valid new-detection map first using eight-connectivity, then intersect with the scoring mask to avoid artificial splits at the distance threshold. If small groups are systematically missed across events, test a bounded positive BCE multiplier proportional to inverse square root of component size, capped at a 2:1 ratio and renormalized to preserve the positive weight sum. Keep all background pixels and empty windows. Reject a rise in isolated false alarms without improved primary ranking. This changes positive allocation, whereas [count supervision](wsts_band_count_light.md) constrained total area.

## Evaluation discipline

Use the [replication](wsts_ssl_replicate.md) as the warning case. A top 1% gain can reflect a different number of distant alerts. Alongside pooled AP-new record >15 AP, distant hits and alerts, and a separate within-zone budget diagnostic. Report how many distinct events have distant positives and how many benefit. Keep zero-positive events for false alarms. Resample whole events, hold out related windows together, and inspect leave-one-event-out changes. Use a later untouched cohort for confirmation. Check the final two training and validation AP and BCE measurements separately, with the existing checkpoint rule and both seed triples. Compare only one change per run.
