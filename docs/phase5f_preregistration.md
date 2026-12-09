# Phase 5F preregistration

Run A1 (shared 0.001), then A2 (encoder 0.0001, decoder 0.001).
Use the exact archived seed-42 SegFormer protocol except the pretrained
encoder, run identifiers and explicit 30-epoch horizon without early
stopping. Hold FP32, AMP off, 32 tiles, zero workers, native 64x64 tiles,
train-derived normalization, hardware precision policy, unweighted Focal
gamma 2, AdamW decay 0.0001 and no scheduler fixed. Use the same adapted
12-channel stem and scratch-initialized decoder in A1/A2. Include the stem
in the encoder LR group. Expect 468 updates per epoch and 14,040 total.
Select the first maximum validation AP epoch within that horizon. Do not
run a new scratch control. Reconstruct its order from loader code and
seed because its archive lacks observed sampler hashes.

Use the original train/validation dataset fingerprint
22579572b1e1d013130e043df4fd092a015955307b317da7f580a6345b64bc9d.
Use finite float32 validation replay for all comparisons and preserve all
float16 exports. Report overall AP, AP on valid pixels with observed
previous fire equal to zero, and recall at the 1% alert budget as primary
diagnostics. Budgets are floor(0.005, 0.01, or 0.02 times valid pixels)
with remaining alerts shared uniformly across any boundary score tie.
Report precision, recall and F1 for each budget, fixed 0.5 precision,
recall, F1 and counts, class-conditional score quantiles and per-tile
false-alert burden. No thresholds or calibrators will be fitted.

A positive A1-minus-scratch AP difference is initial directional evidence
for pretrained initialization with the specified stem adaptation.
A positive A2-minus-A1 AP difference is initial directional evidence
for this LR policy under the same initialization. Practical screening
against scratch requires +0.020 overall AP, new-fire AP loss at most
0.010, and at least +0.050 recall at the same 1% budget. Use the same
criteria for both arms. These gates are descriptive, and one seed and
one reused validation split cannot establish generalization. Compare
contextually with the archived seed-42 standard U-Net. Record timing and
training memory without treating throughput as inference performance.

## Source and use terms

Hugging Face NVIDIA repository: nvidia/mit-b0, ImageNet-1K classifier.
Immutable revision: e60a9a037d1e59053ba06f2eff21344e9524176b.
pytorch_model.bin: 14,380,029 bytes; SHA-256
4af8348c2a802bf76115d34797ff5ce1d9f110bb8593c22d9b66d8bd7fa227fc.
config.json SHA-256:
99388a06b9956e985c82872812630fcc7fd23cb8aa24138db52f088aa29e679c.

The official revision lists the PyTorch binary and TensorFlow format.
Use the PyTorch binary with CPU weights-only loading and no remote
code. Cache outside tracked Git. The NVIDIA model card links the
SegFormer license, whose limitations specify noncommercial research
or evaluation use. Redistribution of the original work requires the
same license, a complete license copy, and retention of notices.
For distributed derivatives, identify derivative works subject to
additional terms and carry forward the use restriction.

- [Immutable Hub commit and published LFS pointer](https://huggingface.co/nvidia/mit-b0/commit/e60a9a037d1e59053ba06f2eff21344e9524176b)
- [Model card](https://huggingface.co/nvidia/mit-b0)
- [NVIDIA source license](https://github.com/NVlabs/SegFormer/blob/master/LICENSE)

RGB weights are averaged, repeated to 12 channels, and multiplied by
3/12. This preserves the summed convolution response on identical-channel
inputs. It gives no guarantee about activation variance or physical
channel semantics. Transfer the projection bias and all other encoder
tensors unchanged. Omit the source classifier and keep all decoder
parameters and buffers from the freshly seeded segmentation model.
Differential LR also scales the effective per-step AdamW weight decay.
