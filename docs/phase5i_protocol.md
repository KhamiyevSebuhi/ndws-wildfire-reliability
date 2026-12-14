# Phase 5I encoder-body preregistration and provenance

## Protocol and decision rules

T1 uses the ImageNet V1 ResNet18 body. T2 uses the TorchGeo Sentinel-2
L1C MoCo ResNet18 body. Construct the complete existing ResNet18 U-Net
from seed 42 before transfer, leaving its randomly initialized,
Kaiming-normal 12-channel convolution, decoder and binary head untouched.
Both models fully fine-tune with 12,505,249 trainable parameters.
Transfer valid body weights and buffers from bn1 through layer4. For
the legacy ImageNet artifact, keep the destination's zero counters for
its 20 absent BatchNorm num_batches_tracked buffers. For Sentinel-2,
copy the supplied counters. All transferred BatchNorm running means,
running variances and affine tensors are retained. Neither arm applies
the source dataset's normalization or a spectral adapter to NDWS.

After provenance clearance, run T1 then T2 sequentially from fresh
initialization. Each uses FP32, AMP off, native 64x64 tiles, all 12
NDWS inputs, the established training-derived normalization, batch 32,
zero workers, shared AdamW LR 0.001, decay 0.0001, and unweighted
masked Focal gamma 2. Use no scheduler or early stopping. Train for
15 epochs and 468 updates per epoch (7,020 total). Select the first
maximum validation AP epoch. Verify observed sampler hashes against
the common seed-42 order and keep original FP16 exports.

Measure FP32 overall AP, AP on valid pixels with observed previous
fire equal to zero, and precision, recall and F1 at 0.5%, 1%, and 2%
of valid validation pixels. Rank by score, floor the count and assign
remaining alerts uniformly in expectation within any boundary tie.
Report fixed 0.5 metrics and counts, per-tile false-alert burden,
class-conditional score distributions, AP convergence, and realized
training and memory costs. T2 must gain at least 0.020 overall AP
and positive 1%-budget recall over T1, with a new-fire AP delta of
at least -0.010. Compare contextually with the archived variants,
hybrid and standard U-Net seed 42 (AP 0.314574). Keep the official
test split sealed. Fit no thresholds or calibration.

This pair tests the combined differences in pretrained body,
pretraining domain and objective, including pretrained BN statistics.
To later test ResNet-specific differential LR, hold the archived
RGB-adapted ImageNet stem, body, decoder, AdamW and seed fixed, and
compare shared 0.001 against encoder 0.0001 / decoder 0.001 at the
same realized horizon. This is a separate question and arm.

## Checkpoint source and license

Use TorchGeo's ResNet18_Weights.SENTINEL2_ALL_MOCO at Hub revision
5b8cddc9a14f3844350b7f40b85bcd32aed75918, file
resnet18_sentinel2_all_moco-59bfdff9.pth (44,915,225 bytes). The
expected SHA-256 is
59bfdff99c7af41adfa2557e684ec59aec79f4cf6bb1a2e9714b802f08e2222e.
The Hub card and TorchGeo documentation identify the checkpoint
as CC BY 4.0. For distribution of licensed material, retain attribution
and license links and indicate changes. The checkpoint stays in the
ignored local cache. Both sources are plain CPU weights-only loads.
No TorchGeo or timm package is needed.

The authors describe SSL4EO-S12 as 251,079 unlabeled locations sampled
around 10,000 cities worldwide with four seasonal acquisitions in
2020/2021. The checkpoint uses Sentinel-2 L1C top-of-atmosphere data
and momentum-contrast self-supervision with time-separated views.
The 13 bands are B1, B2, B3, B4, B5, B6, B7, B8, B8A, B9, B10,
B11, B12. The authors describe division by 10,000 with clipping to
[0,1] for released pretraining models. TorchGeo's reference inference
transform resizes to 256, center-crops to 224 and divides by 10,000.
NDWS physical and weather rasters have different meanings and scales.

## Provenance gate and reproduction

The published geographic domains overlap within the contiguous United States.
Their published date ranges intersect in 2020. Precise repeat coverage
of a particular NDWS validation tile or date is unverified. Later
Sentinel-2 observations may capture burned terrain and reveal future
conditions relative to some NDWS forecast dates. The available NDWS
release contains raster variables and target masks with no verified
join from train/validation record to coordinates and capture date.
The archive's train/validation duplicate counter does not address
cross-corpus exposure. No direct use of NDWS target masks is documented
in the SSL4EO recipe. This does not demonstrate absence of leakage.

Require team approval of the disclosed unresolved record-level overlap,
or an adequate provenance audit with matching footprint/time metadata,
before official T1/T2 enrollment. Keep the pair together. Bounded
non-scoring smoke checks are technical checks, separate from the
official run directory and without a validation AP calculation.

Run from the repo root with the existing CUDA environment and the
verified checkpoint under
.torch-cache/ssl4eo-r18/5b8cddc9a14f3844350b7f40b85bcd32aed75918/.
The nearby URLs identify the exact weights and scientific sources.

```powershell
$py = '.\.venv-gpu\Scripts\python.exe'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:TORCH_HOME=Join-Path (Get-Location) '.torch-cache'
& $py -m pytest -q
if ($LASTEXITCODE -ne 0) { throw 'Regression suite failed' }
& $py -m tools.phase5i.preflight
```

- [TorchGeo pinned weight declaration](https://github.com/torchgeo/torchgeo/blob/main/torchgeo/models/resnet.py)
- [TorchGeo model card and CC BY 4.0 notice](https://huggingface.co/torchgeo/resnet18_sentinel2_all_moco)
- [Pinned checkpoint](https://huggingface.co/torchgeo/resnet18_sentinel2_all_moco/resolve/5b8cddc9a14f3844350b7f40b85bcd32aed75918/resnet18_sentinel2_all_moco-59bfdff9.pth)
- [CC BY 4.0 attribution terms](https://creativecommons.org/licenses/by/4.0/)
- [SSL4EO-S12 paper](https://arxiv.org/pdf/2211.07044)
- [SSL4EO-S12 authors' model and scaling notes](https://github.com/zhu-xlab/SSL4EO-S12)
- [NDWS paper](https://arxiv.org/pdf/2112.02447)

## Recorded readiness

The gate is blocked by unresolved record-level provenance. The complete
feature-name scan covered all 14,979 train and 1,877 validation records
across the listed 17 shards. Every record exposed exactly the project
input and target fields. An exact overlap audit needs an authoritative
footprint/time crosswalk for the exact NDWS release and membership
information for the SSL4EO-S12 pretraining artifact. Team authorization
to accept the unresolved overlap was not available during this phase.

Both exact source files passed SHA-256 and weights-only loading. The
original ImageNet file has 102 tensors, of which 99 transferred. The
discarded tensors are the RGB stem and two classifier tensors. It has no
BN counters, so 20 inherited zero counters remain. Sentinel-2 has 120
tensors, of which 119 transferred, including all 20 BN counters (97,600
in each). Its 13-channel stem is discarded and there is no classifier.
Both share the bitwise-identical fresh 12-channel stem and 50 freshly
initialized decoder/head tensors and buffers. Their trainable body
hashes differ. The first preflight detected a transcription error in
the expected ImageNet digest; the constant was corrected against both
the recorded archive digest and the cached file before continuing.

The full regression suite passed 79 tests. After the digest correction
and smoke run, the targeted transfer and ResNet regression group
passed 16 tests. Both arms passed four batch-32 non-scoring smoke
updates and one sequential validation-batch restore check. Neither
smoke computed ranking metrics. The T1 smoke includes cold GPU and
loader startup, so the observed short check rates are not comparative
efficiency evidence. No official Phase 5I runs are in the registry.

- [Tensor inventory, initialization and data-field scan](../results/phase5i/compatibility.json)
- [Technical smoke measurements](../results/phase5i/smoke.json)
- [Blocked provenance status](../results/phase5i/status.json)
