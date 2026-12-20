# Optimization study

Eight independent training runs supplied sixteen terminal endpoint scores. Each row below averages seeds 42 and 43 on the elevation-group development split. The reference uses a positive weight of three with AdamW, cosine block decay and 6,552 updates. All training uses batch 32.

| Change | Raw AP | EMA AP | EMA new AP | EMA recall at 1% |
|---|---:|---:|---:|---:|
| Reference | .41973 | .42130 | .34193 | .40342 |
| Focal | .43435 | .43906 | .36360 | .41739 |
| Half initial LR | .44203 | .44667 | .37224 | .41886 |
| 9,828 steps | .45110 | .45206 | .37924 | .42699 |

Both longer endpoints ranked highly. The long raw endpoint exceeded standard raw by .03137. Averaging and refreshing the long endpoint added just .00096 and slightly reduced 1% recall. For seed 42, long EMA AP rose from .43565 at update 6,552 to .45054 at update 9,828. The longer cosine still used .000346 at 6,552. Its comparison to the short schedule combines duration and taper. The half-rate arm had the largest EMA SD (.01079). Raw and EMA share each optimization trajectory. No validation checkpoint search was used.

The selected recipe failed on full P1. Standard raw AP was .30669, .30058, .30473. Long EMA AP was .28699, .29311, .27829 in the same order. Its 314,496 presentations per seed exceed the short run's 209,664. Neither mean reaches the validation-selected historical .31232. The experiment isolates the combined schedule and averaging policy on P1. Full P1 does not isolate each component. Reversing the primary choice after seeing these results would make this validation set another tuning split.

See [curves](../../report/figures/phase8_multistream/optimization.pdf), [development endpoints](../../results/phase8_multistream/optimization_summary.csv) and [paired effects](../../results/phase8_multistream/matched_comparisons.csv).
