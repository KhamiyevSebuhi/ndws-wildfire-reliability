# Forensic report before candidate construction

The initial gate in independent_audit.md is superseded by the authorization in decision_log.md. Additional numerical diagnostics are in archive_replay.csv, archive_strata.csv and feature_diagnostics.csv. Validation denominators are known targets. New-fire requires raw previous zero. Use archived FP16 for strata only and restored FP32 for pooled comparisons.

## Architecture and training audit

The reference UNET constructor defaults to identities for attention and multiscale context, with no weather encoder or fusion gates. Its 7,765,633 parameters include a large 256 to 512 to 512 bottleneck. Four full pre-pool skips at 64,32,16,8 store 245,760 floats per tile (30 MiB at B32 before other saved activations). Repeated padded 3x3, BN and ReLU precede each 2x2 max pool. Longest theoretical receptive field grows from 1 to 5,14,32,68 before pooling and 140 at the bottleneck, about 200 through the decoder. Theoretical reach includes padding. The first skip can reach the output via only two additional 3x3 convolutions. Non-overlapping stride-two transposed kernels avoid unequal overlap but can learn phase-specific weights. The final 1x1 preserves resolution. Neither this topology nor its parameter count proves causation.

Torchvision ResNet18 uses 64 channels at 32 then 64/128/256/512 at 16/8/4/2. A padded stride-two 7x7 and 3x3 pool precede residual stages. Bilinear skip alignment and decoder widths 128/64/32/32 end at 32 then interpolate a single logit map. This forces local smoothness. The scratch stem is Kaiming normal. ImageNet stem adaptation takes mean across RGB then repeats with factor 3/12. Initial response is invariant to channel permutations. In the frozen variant layer1 and layer2 stay in eval with no parameter gradients, while the stem and BN there remain trainable. The independent hybrid adds four heads over 16 learned-position tokens and depthwise local mixing at the stride-16 skip.

MiT-B0 uses overlapping 7/3/3/3 projections, widths 32/64/160/256 at 16/8/4/2. Reduction factors 8/4/2/1 give only four key positions per stage per head. Local padded convolutions provide spatial cues without a learned absolute position table. LayerNorm in the encoder and a 256-channel fusion decoder differ from both CNNs. Bilinear upsampling expands quarter-resolution logits. MiT transfer discards the classifier and adapts its first projection. Verify restoration using architecture-specific construction and strict state loading.

Historical AdamW uses 0.001, decay 0.0001, no clipping or schedule in primary controls, initialization per model, 32 examples, drop last, 468 updates per complete epoch, seed plus epoch minus one. NumPy and torch seeds are set, workers zero. Adjacent seeds reproduce the same sampler permutation at a one-epoch shift. This is dependence of data order, not identical initializations. Use a SeedSequence pair on new runs. No historical reshuffling changes. Best is earliest strict maximum pooled AP, patience six where enabled. Read individual resolved settings for fixed schedules. Resume includes optimizer, history and RNG states. FP32 eager, cuDNN TF32 allowed, matmul TF32 off, autocast off. BF16 optional in source, no FP16 training. Validity masking removes unknowns before reduction. Empty-valid batches skip updates. Gamma-two focal normalizes by total valid pixels, so mixed batches with many positives can dominate early positive gradients. Imbalance is not balanced sampling.

Feature diagnostics sample every tenth training tile for ranges and correlations, with all rows checked for nonfinite values. Correlations with area are descriptive and spatially confounded. Previous-fire occupancy r=0.676 and ERC r=0.423. Negative speed and extreme direction values undermine unguarded wind transport. Weather masking uses tmmx below 200 K for a defined subset excluding precipitation. Normalization collapses unknown previous pixels into absence of detection. A negative label and absence of evidence are distinct for scoring. No auxiliary predictor may use the next mask.

## Hypotheses and controls

|Question|Evidence for and against|Confidence and discriminating test|
|---|---|---|
|Spatial loss|Small-fire gap much larger than large, far rank can reverse|Moderate. Change only ResNet stem stride or only pool|
|Optimization|Scratch beats pretrained ResNet, opposite MiT direction|Moderate. Equal-budget matched decay|
|Imbalance|BCE3 raises F1, ratio BCE loses AP|High for score sensitivity only. Compare fixed multipliers|
|Domain mismatch|Equal RGB adaptation constrains modalities, MiT benefits despite this|Low. Matched adapters versus scratch|
|Fusion|Strong fire correlation, nonzero environment association|Low. Separate conditioning against identical derived feature control|
|Decoder|Final interpolation restricts localization, similar large-fire scores|Moderate. Hold channels fixed and change final resolution|
|Duration|Different epochs, some models run full budget|Low. Same update count and terminal score|
|LR|Two differential trials lose AP, just one seed|Low. Schedule control|
|Score scale|Focal weighted F1 rises despite AP loss|High for thresholds. Rank and fixed diagnostics|
|Dataset|Repeats concentrate positives, exact cross-input overlap absent|High for weighting only. P2 and terrain strata|

H1 tests positive exposure via group counts, not gradient magnitude. H2 uses architecture by protocol differences. H3 compares paired P2 minus P1. H4 checks U-Net versus finalist under P2, without generalizing to all historical variants. H5 requires same-sign matched gains under both. H6 compares explicit neighborhood features against their removal at fixed training distribution. H7 compares same-grid and other validation strata. No inference of incident identity.
