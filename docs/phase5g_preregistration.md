# Phase 5G preregistration

Run pretrained SegFormer A1 at seed 43, then seed 44 in fresh run directories.
The matched pairs are pretrained A1 versus scratch at seeds 42, 43 and 44.
Reuse every substantive A1 setting. FP32, AMP off, no scheduler, no early
stopping, 30 epochs, 468 AdamW updates per epoch, 14,040 total. Input is
12 channels at native 64x64, batch 32, zero workers, train-derived
normalization, and the established precision and TF32 settings. Use
unweighted Focal gamma 2, a shared 0.001 learning rate and 0.0001 weight
decay. Checkpoint selection uses the first maximum validation AP. Use the
pinned, digest-checked NVIDIA checkpoint and the inherited 12-channel
projection adaptation. Reconstruct the archived scratch initialization
and verify the paired decoder and sampler hashes. Preserve the inherited
epoch seed seed + epoch - 1, so adjacent seeds reuse shifted orders.

Use FP32 replay of AP-selected checkpoints for overall AP, new-fire AP on
valid pixels with observed previous fire equal to zero, and precision,
recall and F1 at 0.5%, 1% and 2% of valid validation pixels. Floor each alert
count and allocate remaining alerts uniformly in expectation inside ties
at the boundary. Also report fixed score 0.5 metrics, convergence and measured
training efficiency. Preserve and verify the FP16 arrays. For each paired
seed and the paired means, assess +0.020 overall AP, new-fire AP delta at
least -0.010, and +0.050 recall at the same 1% budget. Use sample standard
deviation and direction counts. These are descriptive gates under shared
validation data. No calibration or deployment threshold will be fitted.

## Conditional hybrid protocol

Only proceed after project permission and an established distribution path,
complete synthetic forward/backward, exact ResNet18 encoder state matching,
and bounded real-data smoke compatibility. Use seed 42, the same cached
torchvision ImageNet ResNet18 weights and adapted stem as the full pretrained
ResNet18 U-Net comparator. Compare 11 epochs and 5,148 updates, no early
stopping, at the same Focal/AdamW/FP32/native-resolution protocol. Replace the
decoder as a package. Require +0.020 overall AP, new-fire AP delta at least
-0.010, and positive recall delta at the same 1% budget. Use the same replay
and artifact checks. Leave the official test split sealed.
