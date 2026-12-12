# Phase 5H preregistration

Run one seed-42 hybrid after synthetic and bounded real smoke checks.
Use the complete existing pretrained ResNet18 U-Net and append the
independently designed stride-16 refinement after initializing all
shared tensors. The raw layer3 output still feeds layer4. Only its
decoder skip is refined. Native layer3 geometry is B x 256 x 4 x 4.
Flatten row-major to 16 spatial tokens and project to 64 channels.
Add a learnable per-location positional table to the pre-normalized
attention input (normal initialization with standard deviation 0.02).
Use standard four-head global self-attention and a pre-normalized
64-to-128-to-64 GELU FFN, both with token residuals. Project back to
256 channels. The local path is a padded depthwise 3x3 convolution,
GELU and 1x1 convolution on the original skip. Fuse as original
skip plus 0.1 times the sum of both branch outputs. Both branches
receive gradients immediately. There is no windowing or auxiliary head.
Use only PyTorch, torchvision and existing project code. This is
an independent global/local skip refinement, with no GeoSeg code.

Use the cached, verified torchvision ImageNet V1 weights and existing
normalized NDWS inputs, 12 channels at native 64x64, FP32, AMP off,
batch 32, zero workers, unweighted Focal gamma 2, shared AdamW LR
0.001, weight decay 0.0001, and the established precision and TF32
settings. Lock the horizon to 11 epochs, 468 updates per epoch
(5,148 total), no scheduler, no early stopping, and first maximum
validation AP checkpoint selection. Compare against the archived
full ImageNet ResNet18 U-Net seed 42 at the same realized budget and
reconstruct its sample orders. Save observed hashes for the hybrid.

Use FP32 validation replay for overall AP, AP among valid pixels whose
observed previous-fire mask equals zero, and matched-budget metrics
at floor(0.005, 0.01, or 0.02 times valid pixels). Allocate remaining
alerts uniformly in expectation within any score tie at the boundary.
Report fixed 0.5 metrics and counts, per-tile false alerts, class
score distributions, convergence and training efficiency. Preserve
the exact original float16 exports. Do not fit calibration or a
deployment threshold. Keep the official test split sealed.

Promising requires at least +0.020 overall AP, a new-fire AP difference
of at least -0.010, and strictly positive recall change at a 1% budget,
all relative to the archived full pretrained ResNet18 U-Net. Also
compare contextually to standard U-Net, scratch ResNet18 U-Net and
pretrained SegFormer, with their actual update counts. This compares
the entire extra module, including additional parameters. It cannot
isolate the effect of attention.
