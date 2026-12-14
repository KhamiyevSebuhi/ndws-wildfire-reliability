# Phase 6C inference efficiency findings

The seed-42 checkpoints ran on an AMD Ryzen 9 8940HX, an RTX 5060 Laptop
GPU (7.96 GiB), and Windows 11. The Windows memory API reported 15.21 GiB
usable host RAM and 2.45 to 4.37 GiB available in round snapshots. The
Balanced power plan was active. GPU temperatures were 40 to 54 C in
snapshots. The initial GPU utilization sample was zero. This gives
context for the measurements without isolating background CPU activity
or controlling clocks and thermals.

## Model choice by resource constraint

- Standard U-Net had the highest replicated validation AP (0.31232),
  the lowest GPU batch-1 FP32 median (4.11 ms, P95 4.48 ms), and the
  highest measured GPU batch-32 FP32 throughput (5,653 tiles/s).
  Its batch-32 peak was 187.7 MiB allocated and 268 MiB reserved.
- Scratch ResNet18 U-Net retained 0.29821 mean validation AP with
  112.6 MiB allocated and 126 MiB reserved at batch 32 and about
  5,498 tiles/s. It is the intermediate choice on the allocated-memory
  frontier. All three standard ResNet variants had identical CUDA
  allocated and reserved peaks at every tested batch, for each precision.
  Freezing changes the training optimizer and gradient memory but leaves
  all layers active at inference.
- Pretrained SegFormer had the highest AP among the minimum-parameter
  models (0.26283, 3.73 million parameters). It shared the minimum
  allocated GPU peak at batch 32 (103.3 MiB) but used 132 MiB reserved.
  Its 11.65 ms GPU batch-1 and 11.89 ms batch-32 medians were slower
  than U-Net and ResNet. At batch 1 its peak allocated GPU usage was
  only 27.4 MiB. On four CPU threads the pretrained SegFormer led
  batch-8 throughput (330 tiles/s). Scratch SegFormer had the lowest
  batch-1 CPU median (13.50 ms), while U-Net was a stronger
  validation-AP option at 15.64 ms.
- The hybrid added 135,936 parameters to its matched ImageNet ResNet
  comparator and increased GPU median latency about 17% at both
  batch 1 and batch 32. Its batch-32 allocated peak rose by about
  1.0 MiB. Its AP evidence comes from a single seed.

The exact Pareto points in pareto.json use FP32 device timings.
Standard U-Net is the sole nondominated point for GPU batch-1 latency
and GPU batch-32 throughput. Standard U-Net, scratch ResNet, and
pretrained SegFormer form the batch-32 allocated-memory frontier.
Standard U-Net and pretrained SegFormer form the parameter frontier.
Membership is descriptive. Observe the distinction between inference
memory allocated by the model and the allocator reservation.

## Precision and timing boundaries

GPU validation FP32 repeats were exact. Re-quantization matched the
archived FP16 subset exactly for four checkpoint runs and on 99.028%
to 99.969% of pixels for the other three. The maximum absolute
FP32-to-archive difference was 0.0002444. BF16 increased forward
medians on all 28 model/batch comparisons, by 1.7% to 53.3%.
Depending on the checkpoint it changed zero to seven reference
threshold decisions among 251,548 observed pixels. Maximum
probability errors ranged from 0.00242 to 0.00615, and subset AP
deltas ranged from -0.00053 to +0.00048. These results characterize
this subset and precision policy, not general deployment equivalence.

Standard U-Net's FP32 synchronized host-request path had median latency
of 4.24 ms at batch 1 and 6.35 ms at batch 32. The input-copy CUDA event
medians were 0.031 and 0.446 ms, respectively. The request path also
includes output transfer and host synchronization. Training throughput
and training peaks are separate measurements in the Phase 6A registry.
