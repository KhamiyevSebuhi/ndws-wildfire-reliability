# H5. Does a recurrent bottleneck improve distant detection?

Keep the baseline. Mean distant AP-new and recall at the top 1% both fell with ConvGRU in every cohort. Concatenation deserves a separate check on unseen events if pursuing the 2023 gains.

## Design

[TemporalResidualUNet](../src/models/temporal_residual.py) retains the five-day spatial U-Net, including its stacked fire channels and skip connections. A shared encoder maps each binary mask from t-4 through today to 16 channels at 16 × 16 resolution. A 16-channel ConvGRU starts from zero for each window. A zero-initialized 1 × 1 projection adds the final hidden state to the 128-channel bottleneck. There is no observation-hour input.

The controls share that encoder and projection. One averages features across days then applies spatial convolutions. One concatenates days in order and applies pointwise convolutions. Parameter counts are 483,745 for base, 503,233 for ConvGRU, 503,249 for mean and 503,248 for concatenation. All nine runs used 95 training events, 566 windows, 680 updates and seeds 42, 43, 44. The stored baseline reproduced on all four evaluation sets.

## Three-seed mean AP-new

The mask requires distance greater than five pixels from today's observed fire and no detection at the same pixel in the preceding four days. Reverse is inference with the ConvGRU inputs reversed only in the auxiliary branch.

| Cohort | Base | ConvGRU | Mean | Concat | Reverse |
|---|---:|---:|---:|---:|---:|
| 2018 validation | .049349 | .047148 | .051814 | .037852 | .047102 |
| 2016 | .014655 | .013810 | .014320 | .013868 | .013804 |
| 2022 | .003158 | .002957 | .002720 | .002592 | .002957 |
| Original 2023 | .010346 | .009956 | .010000 | .011871 | .009958 |
| Additional 2023 | .002369 | .002153 | .002332 | .002466 | .002154 |

Reversing the additional branch changed mean AP by less than 0.000007 in each evaluation cohort. The original spatial path still sees chronological channels, so this does not establish that history lacks information. In 191 additional windows with 877 positives, the 95% paired interval for ConvGRU minus base was [-0.000559, +0.000087] from 2,000 resamples of 37 events. Top 1% recall was 13.15% for base, 12.13% for ConvGRU and 15.36% for concatenation. Concat beat base on two of three seeds in each 2023 sample but lost on all three in 2022. These are repeatedly inspected development cohorts.

Reproduce with python -m docs.wsts_convgru and then python -m docs.wsts_convgru_eval using the existing WSTS caches, control checkpoints and CUDA. [Training](wsts_convgru.py) · [Evaluation](wsts_convgru_eval.py) · [Results](../runs/wsts_convgru/summary.json) · [Tests](../tests/test_temporal_residual.py)
