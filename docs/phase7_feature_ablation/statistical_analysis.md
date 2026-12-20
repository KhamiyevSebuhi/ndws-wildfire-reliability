# Estimands

The unit for stability is a training seed. Pair the same seed, optimizer steps, sampler order and protocol. Report means, sample SD with two degrees of freedom and medians. Seed pairing does not imply every layer shares initialization across families. Pairing within P1 or P2 is stricter than across protocols where the index space changes. A three-pair difference is descriptive. No p-values or equivalence claims.

Recalculate pooled average precision by descending score groups. A threshold of 0.5 is diagnostic. Dice equals positive-class F1. AUC uses trapezoidal integration of grouped ROC points. Recall, precision, F1, alert count and IoU at 0.1%, 0.5%, 1%, 2% and 5% use expected TP under fractional selection of cutoff ties. New-fire budgets operate within a different denominator. Prediction row order is original validation order or sorted internal indices. Archive restoration checks every quantized score and FP32 rank and confusion counts.

For paired F1 sensitivity, resample 1,877 whole validation tiles with replacement 2,000 times, NumPy seed 7719. Share the same draw between models and across seeds. Recompute pooled F1 per seed and average paired differences before taking the 2.5 and 97.5 percentiles. This conditions on trained models, disregards possible correlations across tiles and does not correct architecture selection. The intervals do not apply to AP. AP uncertainty is summarized by seed variation only.

The P2 minus P1 change for each model measures response to duplicate removal including altered exposure order. The difference of those changes is a descriptive interaction. The P2 native contrast additionally changes clipping and normalization. No inference uses an independent-pixel error model.
