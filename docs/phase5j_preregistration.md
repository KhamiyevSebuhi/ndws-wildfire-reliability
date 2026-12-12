# Phase 5J preregistration

Run one fresh, fully trainable ImageNet ResNet18 U-Net at seed 42 with
encoder LR 0.0001 and decoder LR 0.001. The encoder group includes the
RGB-to-12 adapted stem, and the decoder group includes the segmentation
head. Match the archived ImageNet full seed-42 run in architecture,
initial tensors and 11 realized epochs (5,148 updates). Copy its
12-channel native 64x64 and training-derived normalization, FP32 and
TF32 policy, batch 32, zero workers, unweighted Focal gamma 2, and
AdamW weight decay 0.0001. Disable AMP, early stopping and scheduling.
Select the first maximum validation AP epoch. Validate observed
sampler hashes against the reconstructed archive order.

The sole intervention is the differential AdamW LR policy. Changing
LR also changes the per-update decoupled weight decay. No feature
preservation mechanism is inferred from a score difference.

Evaluate overall AP, AP restricted to valid next-day targets and
observed previous fire equal to zero, and precision, recall and F1
for matched alert budgets of 0.5%, 1% and 2% of valid validation pixels.
For a budget, floor its alert count and allocate remaining alerts
uniformly in expectation within any boundary score tie. Also report
fixed score 0.5 metrics and TP/FP/FN, convergence, parameter count and
realized timing and memory. Use FP32 replay and preserve the original
FP16 exports. Do not fit thresholds or calibrators.

Require +0.020 overall AP, new-fire AP delta at least -0.010, and
strictly positive recall delta at the same 1% budget against the
archived ImageNet full control to justify follow-up replication on
screening evidence. Contextual references use the archived scratch
ResNet18, independent hybrid, pretrained SegFormer A1 and standard
U-Net. Those architectures or initialization and realized budgets
differ. Keep the official test split sealed and Phase 5I blocked.
