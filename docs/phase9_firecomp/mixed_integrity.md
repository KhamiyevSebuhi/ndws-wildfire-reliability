# Source-domain audit

The first 14,979 rows retain all NDWS duplicates and unknowns. The next 7,532 match the NPZ directly. The resulting 22,511 rows have 1,068,398 positives and 86,626,629 negatives. All 1,877 NDWS validation tiles and stats match byte for byte. Each training tile contains 4,096 cells. Counts include empty and invalid tiles.

| Training characteristic | NDWS | FireComp |
|---|---:|---:|
| Previous positives | 503555 | 422876 |
| Previous unknowns | 670613 | 1600559 |
| Next positives | 658270 | 410128 |
| Next negatives | 59254803 | 27371826 |
| Next unknowns | 1440911 | 3069118 |
| Positive among valid | 1.10% | 1.48% |
| Empty previous / next | 0 / 1706 | 34 / 48 |
| All-invalid targets | 35 | 0 |
| New / persistent / unknown-origin positives | 482818 / 172847 / 2605 | 330835 / 65985 / 13308 |
| New share of positives | 73.35% | 80.67% |
| Persistence among valid previously burning | 34.62% | 16.68% |
| Next / current detections | 1.307 | 0.970 |
| Next fire size Q1 / median / Q3 | 6 / 17 / 50 | 17 / 40 / 75 |
| Positive mass in largest tenth of tiles | 49.63% | 31.33% |
| Median / 95th percentile new distance in cells | 3 / 26.25 | 3 / 14.14 |

Distance excludes tiles without previous detections (246 supplemental new pixels). See audit.json for both 3×3 transition tables in −1,0,1 order. Size and concentration describe observed detections, not physical burned area.

FireComp is 33.46% of rows. Only index 11 carries an observation. The supplied mean-fill plus 0 K tmmx at index 4 yields exact normalized zeros in channels 0–10 throughout the suffix. The frozen loader clips and standardizes, resets missing weather and maps signed previous fire to a binary detection. Unknown and absent detections coincide in model input. The raw signed mask remains available for scoring. Domain is potentially identifiable from the constant vector. Missingness, sensor, geography, time and label construction change together. Neutralizing measured covariates probes reliance but cannot isolate a causal effect.
