# Spatial and reliability findings

Inspected remote-tracking branches main 65d4dfc, feat/yaqub-reliability d83c274, feat/sanan-unet dd5a523 and feat/sebuhi-data-benchmark 8eeed9e. Main uses raw previous zero in evaluate_spread. Sebuhi's prepare_data uses training statistics. Sanan has derived wind, slope and distance features. No changes were made to those implementations.

The independent implementation follows Yaqub's analysis/reliability.py, strata.py and budget.py. A NumPy default generator with seed 2026 permutes 1,877 tile IDs. The first 625 sorted IDs define the assessment subset. No scaling or threshold was fitted on the remaining 1,252. This partition is nested inside validation, which has influenced model selection. Spatial budgets use fractional mass including uniform ties across all valid targets. Location and distance restrict to valid previous-zero candidates. Center is the middle 32-square. Adjacent includes diagonal neighbors. Far is finite distance above five. No-source and previous-unknown pixels are separate. Small is the Phase 7 definition of at most 19 positive targets per tile, including empty tiles. AP ranks within each stratum, while region recall inherits a single global alert allocation.

| Assessment region | U-Net AP | Transfer AP | U-Net recall | Transfer recall |
|---|---:|---:|---:|---:|
| Outer new-fire | .0779 | .0899 | 3.02% | 1.60% |
| Far new-fire | .1526 | .1764 | 10.85% | 11.33% |
| Adjacent | .3761 | .3688 | 34.50% | 33.34% |
| Previous unknown | .1471 | .1574 | 13.50% | 15.82% |
| Small tiles | .3560 | .3383 | 47.84% | 48.46% |

These are seed means over 42–44 at a 1% overall budget. Better within-outer ranking coincided with fewer detected outer positives under the pooled ranking. For selected A1 at seed 42, mixing reduced outer recall 4.06% → 1.70%, far recall 9.82% → 7.61% and small-tile AP .15094 → .11524. The [spatial table](../../results/phase9_firecomp/spatial.csv) includes both populations. AP is computed on 1% rows independently of that budget.

On all validation tiles, the primary tables use the historical integer-floor alert count and fractional boundary ties. The new_ columns rank only among known previous-zero valid pixels. Selected A1 new-candidate 1% recall was 27.38% original versus 26.55% mixed. F1 at .5 applies to the original scores without scaling. Brier score worsened from .01550 to .01734 on the two selected seed-42 A1 models. U-Net Brier shifted .01310 → .01288 in the first cohort and .01283 → .01293 in the second. No robust calibration claim.
