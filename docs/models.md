## Phase 4 readiness and protocol

Use the authors' Kaggle release `fantineh/next-day-wildfire-spread`, version 2
(2021-11-17). The full archive contains held-out shards. The train/validation
extraction allowlist opens only the 15 original training shards and two original
`eval` shards. The converter preserves their order, checks train/validation
overlap, derives statistics from training, and fingerprints the ordered record
hashes and normalization statistics. Keep the archive and arrays under ignored
`data/` paths.

The downloaded archive was 2,235,125,032 bytes and matched the Kaggle storage
CRC32C `kaKRtw==`. Its SHA-256 is
`917b2839f3f7dab67cc0492d21ae43c1b78aa4f994aba694dc7993897332fb6a`.
The prepared splits contain 14,979 train and 1,877 validation tiles. Their
combined record and normalization fingerprint is
`22579572b1e1d013130e043df4fd092a015955307b317da7f580a6345b64bc9d`.

```powershell
$py = '.\.venv-gpu\Scripts\python.exe'
& $py -m src.download_data --train-val-only --keep-zip
& $py -m src.prepare_data --raw-dir data/raw --out-dir data/processed --train-val-only
& $py -m src.train --config configs/phase4/segformer_focal_fp32.yaml --smoke --probe-workers
```

The smoke command uses fresh scratch weights, FP32, Focal gamma 2, batch 32,
and a maximum of 20 optimizer updates and five validation batches. Optional
worker probes fetch a few training batches without optimizer updates. Metrics
are labeled as partial. The isolated directory under `runs/smoke/` contains
the smoke checkpoint, prefix predictions and diagnostics. The local registry
`runs/experiment_registry.jsonl` distinguishes these runs from official runs.

For A–E, match the plain U-Net, scratch SegFormer, scratch ResNet, fully
fine-tuned ImageNet ResNet, and partially frozen ImageNet ResNet. Use scratch
initialization for A–C and the existing controlled encoder initialization and
freezing policies for D/E. Start each official run in an empty directory.
Match seed 42, resolution 64×64, canonical 12 channels, batch 32, AdamW with
LR 0.001 and weight decay 0.0001, no scheduler, epoch cap 30, patience 6,
validation AP selection and threshold 0.5. Use plain inputs and heads.

The proposed common precision is FP32 (BF16 autocast disabled). Zero workers
is the starting proposal for Windows; apply the same worker count across
models. Focal gamma 2 and training-frequency weighted BCE are candidate
common losses. No tracked validation selection establishes an approved
choice. Match the selected loss and precision for the plain U-Net comparison.
The older controls enable BF16 when supported and their YAML alone cannot
establish what precision any completed run used.

At 14,979 training tiles, each epoch exposes 14,976 tiles across 468
full batches and drops three. At most 14,040 optimizer updates are possible
over 30 epochs. All-invalid batches can reduce the actual update count.
The trainer records update counts per epoch. The budget controls data
exposure rather than compute. Patience counts consecutive epochs without a
strict improvement in validation AP.

After confirming a common loss and precision, select the corresponding
SegFormer candidate and run exactly one experiment:

```powershell
# Choose focal or bce only after the common protocol is approved.
$loss = 'focal'
& $py -m src.train --config "configs/phase4/segformer_${loss}_fp32.yaml" --record-experiment
```

The matched control uses `configs/phase4/unet_${loss}_fp32.yaml`. The other
three variants can use the existing model YAMLs with the same approved loss,
precision and worker settings and distinct run directories in a later phase.
The official registry entry records the dataset and config fingerprints,
code commit, training time, resource peaks, steps, best epoch and full
validation metrics. Historical baseline F1 values may use a different threshold
policy. Compare AP directly on matching validation data and report the threshold
policy whenever comparing F1.

## Shared trainer integration (Phase 3)

The local integration branch includes Senan's trainer at
`4b0147f70c1c166264891edd1809686340a82762`. The standard controls are
`unet_bce.yaml` (train-frequency weighted BCE) and `unet_focal.yaml` (Focal,
gamma 2). Both use widths 32/64/128/256 and one output. The tracked branch
contains no neural validation metrics establishing a final choice. The four
Ferid configurations provisionally match the plain Focal control.

Train with seed 42, 30 epochs maximum, patience 6, batch 32, two workers,
full 64×64 tiles, and AdamW (LR 0.001, weight decay 0.0001). There is no
scheduler. CUDA uses BF16 autocast when supported. Best checkpoints use
validation average precision and F1 uses threshold 0.5. U-Net configuration
options remain available. Ferid comparisons require the canonical 12 channels
and one logit, with augmentation, engineered channels and specialized heads disabled.

The trainer skips all-invalid training batches and averages its loss by valid
pixel count. Validation is sequential and includes the final partial batch.
Metrics use float32 sigmoid scores. Export uses float16 per the team artifact
contract and existing baseline format. Quantization can change AP ties and
round scores across the decision threshold. Use the JSON metrics for the
original checkpoint evaluation.

In the five synthetic smoke runs, float16 re-evaluation changed AP by at most
about 0.00040 in absolute terms and F1 by at most about 0.00025. These bounds
describe only the fixture. No real validation scores were used.

ResNet decoder and head initialization are identical across C/D/E for the same
seed. D and E also have identical initial encoder tensors. Checkpoints reconstruct
the model without fetching ImageNet weights. New epoch checkpoints store PyTorch
CPU and active CUDA RNG state. Old checkpoints remain readable but cannot recover
that RNG state. Loader order and augmentation use epoch-derived seeds.
Exact continuation across hardware and library versions is unverified. Individual
checkpoint files are replaced atomically. Best and last checkpoints can still
disagree if a process stops between the two writes.

### Prepare and run after protocol approval

Obtain the team's original training and validation TFRecords under `data/raw`.
The converter preserves file and record ordering within each split and computes
normalization from training only. Use the following commands in PowerShell from
the repository root. Use empty run directories for new experiments.

```powershell
$env:TORCH_HOME = Join-Path (Get-Location) '.torch-cache'
.\.venv-gpu\Scripts\python.exe -m src.prepare_data --raw-dir data/raw --out-dir data/processed --train-val-only
.\.venv-gpu\Scripts\python.exe -m src.train --config configs/unet_focal.yaml
.\.venv-gpu\Scripts\python.exe -m src.train --config configs/segformer_b0_scratch.yaml
.\.venv-gpu\Scripts\python.exe -m src.train --config configs/resnet18_unet_scratch.yaml
.\.venv-gpu\Scripts\python.exe -m src.train --config configs/resnet18_unet_pretrained.yaml
.\.venv-gpu\Scripts\python.exe -m src.train --config configs/resnet18_unet_frozen.yaml
```

To repeat the matched synthetic GPU measurement, run
`python -m src.benchmark_shared_training` in the CUDA environment. The benchmark
measures the existing Focal training step with pinned synthetic host tensors,
five warmups and ten measurements. It includes host-to-device copies and excludes
dataset reading, validation, checkpointing and the separate finite-gradient check.
Pretrained-full uses the same computation as scratch. Frozen timing preserves the
freezing policy and optimizer parameter filter.

RTX 5060 Laptop GPU, batch 32, 64×64. Memory is peak allocated/reserved MiB
after optimizer warmup.

| Model | Precision | Median ms (min–max) | Samples/s | MiB |
|---|---|---:|---:|---:|
| U-Net | FP32 | 28.06 (27.17–28.49) | 1140 | 465/630 |
| U-Net | BF16 | 22.97 (22.15–23.64) | 1393 | 303/356 |
| SegFormer | FP32 | 59.01 (50.30–67.97) | 542 | 238/288 |
| SegFormer | BF16 | 73.59 (69.96–82.57) | 435 | 212/238 |
| ResNet full | FP32 | 29.28 (28.44–29.62) | 1093 | 301/340 |
| ResNet full | BF16 | 34.14 (30.97–37.75) | 937 | 267/314 |
| ResNet frozen | FP32 | 26.94 (25.63–27.92) | 1188 | 296/334 |
| ResNet frozen | BF16 | 29.28 (28.74–34.08) | 1093 | 261/308 |

The workspace lacked raw and processed NDWS train/validation data. The GPU
results are synthetic measurements and real-data throughput is unmeasured.

On a three-sample synthetic batch, Windows first-batch time was 0.005 s with
zero workers and 2.86 s with two spawned workers. Each worker showed about
476–478 MiB working set and 885–918 MiB private committed memory. Working
sets can include shared pages. Arrays open lazily via memory maps. The trainer
releases training workers before starting validation workers to avoid retaining
both pools. Start with `num_workers: 0` across all controls if host RAM is tight,
then measure with the real training and validation arrays.

## Earlier phase notes

## ResNet18 U-Net (phase 2)

API: `ResNetUNet(weights=None, freeze_early=False)` from
`src.models.resnet_unet`. Pass `ResNet18_Weights.IMAGENET1K_V1` for D;
add `freeze_early=True` for E. C uses no weights. All return raw logits with
the same spatial size as normalized 12-channel inputs. No RGB normalization.

Strategy: torchvision encoder plus a small custom decoder avoids the extra
segmentation-models-pytorch dependency and exposes adaptation/freezing directly.
SMP would supply a tested decoder but adds abstractions and default policies that
would still need auditing. No existing repository U-Net was available for reuse.

Standard ResNet18 downsampling is unchanged: stem stride 2, maxpool stride 2,
stage widths 64/128/256/512, stages 2–4 downsample by 2. Feature shapes:

| Input | Stem | layer1 | layer2 | layer3 | layer4 |
|---|---|---|---|---|---|
| 32 | 64×16×16 | 64×8×8 | 128×4×4 | 256×2×2 | 512×1×1 |
| 64 | 64×32×32 | 64×16×16 | 128×8×8 | 256×4×4 | 512×2×2 |

The decoder fuses layer3/layer2/layer1/stem skips, with widths 128/64/32/32,
two 3×3 conv-BN-ReLU layers per block, then a one-channel 1×1 head.
Bilinear interpolation always uses explicit skip/input sizes and align_corners=False.
Inputs require H,W >=32; odd dimensions are supported. Training B=1 at 32×32 is
rejected explicitly because deepest BatchNorm sees one value per channel. B=1 at
64×64 and eval B=1 at 32×32 work. The 1×1 bottleneck may limit localization;
no performance claim follows from correctness tests.

Pretrained conv adaptation: W'[o,c,h,w] = (3/12) mean_RGB W[o,:,h,w].
All physical channels are treated symmetrically. For identical channel values,
the summed filter response equals the RGB filter sum; this does not preserve
variance for independent heterogeneous channels. It discards color-opponent
structure and is a transfer hypothesis, not an equivalence between NDWS and RGB.
C uses ordinary Kaiming initialization. Only conv1 is adapted; classifier removed.
Official source: https://download.pytorch.org/models/resnet18-f37072fd.pth
Identifier IMAGENET1K_V1; local ignored cache `.torch-cache/hub/checkpoints/`.
SHA256: f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec.
Actual official initialization was verified: every remaining encoder tensor matches
the source, and D/E initial state dictionaries match under seed 42.

E freezes exactly `encoder.layer1` and `encoder.layer2` (673,536 parameters).
The adapted stem, layer3/layer4, decoder and head remain trainable. Total 12,505,249;
C/D trainable 12,505,249; E trainable 11,831,713. Frozen modules stay in eval mode
after every model.train() call, preserving BatchNorm buffers. Construct the same
freeze_early policy before checkpoint loading; state_dict does not encode requires_grad.
Build optimizers from `(p for p in model.parameters() if p.requires_grad)`.
Frozen forward operations still execute; with a trainable stem, gradients must
also traverse frozen stages, so backward savings may be modest.

### Isolated CUDA environment

CPU `.venv` remains on torch 2.15.0+cpu; torchvision 0.29.2 was added and checked.
Optional GPU setup (PowerShell, repository root):

```powershell
.\.venv\Scripts\python.exe -m venv .venv-gpu
.\.venv-gpu\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv-gpu\Scripts\python.exe -m pip install -r requirements-gpu.txt
$env:TORCH_HOME = Join-Path (Get-Location) '.torch-cache'
.\.venv-gpu\Scripts\python.exe -m pytest -q tests
.\.venv-gpu\Scripts\python.exe -m src.benchmark_models --device cuda
```

The official cu128 index did not provide torch 2.15; 2.11.0/0.26.0 is a matched
available pair with cp313 Windows wheels. Verify dependencies with pip check.
Sources: https://pytorch.org/get-started/previous-versions/ and
https://download.pytorch.org/whl/cu128/torch/ and
https://download.pytorch.org/whl/cu128/torchvision/ .
CUDA wheel runtime is 12.8; nvidia-smi reports the driver's supported CUDA level,
not the runtime in use. No separate toolkit or driver change was needed.
Verified RTX 5060 Laptop GPU: compute capability 12.0, wheel includes sm_120,
CUDA matrix multiply and backward succeeded, BF16 available.

The phase-2 benchmark uses two warmups and three measured iterations, synchronized
wall-clock timing, seed 42, AdamW lr 1e-4, synthetic masked BCE, backward, optimizer
step, and gradient clearing. FP16 sanity checks use GradScaler init_scale=128:
the default 65536 produced finite loss but nonfinite gradients in the initial GPU
test. This explicit test scale is not a shared training-policy decision.
Forward is eval/no-grad model-only;
training includes finite gradient checks and their synchronization overhead.
Peak allocated/reserved memory includes warmed optimizer states. No dataset loading,
validation, checkpointing or shared-GPU overhead is represented. Frozen timing uses
scratch weights with the E freezing policy: initialization does not change operation
structure, so separate D timing is redundant. Comparisons require identical device,
precision, batch and resolution. The old benchmark remains available with its
different forward+BCE+backward semantics.

Verification outcome: pre-change 35/35 tests passed. CPU final run 44 passed,
3 CUDA skips. GPU final run 47 passed with no skips (12 focused ResNet tests).
One initial FP16 check failed with default scale, then passed with the explicitly
documented conservative scale; FP32/BF16 passed initially. Both pip checks passed.
The 15 completed bounded GPU measurements are in
`results/phase2_synthetic_gpu.jsonl` (UTF-8). FP32/BF16 paired model measurements
use B=2 at 32 and 64 pixels. Additional SegFormer BF16 measurements use B=8/16/32
at 32 pixels. Largest measured reserved allocation was 288 MiB; no OOM occurred.
All measured training losses and gradients were finite. BF16 was not consistently
faster for these tiny workloads. FP16 timing was omitted because BF16 is supported;
FP16 correctness was checked separately. Three samples and two warmups do not
establish stable performance rankings; launch overhead, gradient validation and
laptop power/clock variation affect measurements. No full-epoch throughput claims.

The phase-0/1 staging index remains preserved. Phase-2 changes are unstaged/new,
including the move of the earlier README section into this file. No local commit
was created because author name/email remain unset; no identity was invented.
No remote changes, real test arrays, test aggregate artifacts, real-data training,
dataset download, or pretrained SegFormer downloads were used in phase 2.

At the end of Phase 2 the shared trainer, loss, factory and schema were absent.
Agree on matched cropping, loss, optimizer, scheduler, AMP, early stopping,
budget and validation artifact saving before real training. Compare C/D to isolate
initialization and D/E to isolate freezing; use controlled seeds and identical decoder
initialization. All architectures must share splits, normalization, metrics and
selection rules. Parameter differences from SegFormer are reported, not equalized.

### Phase 0–1 notes (historical)

`src.models.segformer.SegFormerB0` wraps the official Hugging Face
`SegformerForSemanticSegmentation`, initialized directly from `SegformerConfig`.
It does not download weights or use image processors. Install the pinned requirements
in a virtual environment; Transformers 4.57.3 is the only new direct dependency.

```python
import torch
from src.data import get_dataloaders
from src.models.segformer import SegFormerB0

torch.manual_seed(42)  # set before constructing the model
model = SegFormerB0()
loaders = get_dataloaders(crop_size=None, seed=42, include_test=False)
# logits = model(x)  # normalized (B,12,64,64) -> raw (B,1,64,64)
```

The architecture is canonical MiT-B0: four stages, widths `[32,64,160,256]`,
depths `[2,2,2,2]`, heads `[1,2,5,8]`, reduction ratios `[8,4,2,1]`, patch sizes
`[7,3,3,3]`, strides `[4,2,2,2]`, MLP ratios `[4,4,4,4]`, and decoder width 256.
The only architecture adaptations are 12 input channels (from `src/constants.py`)
and one output channel. Other Hugging Face B0 defaults remain unchanged, including
drop path 0.1, classifier dropout 0.1, GELU, and LayerNorm epsilon 1e-6.
The wrapper restores input resolution with bilinear interpolation and
`align_corners=False`, preserving gradients. Apply sigmoid externally.
See the [official configuration](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512/blob/main/config.json)
and [versioned implementation](https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/segformer).

Match training crop size across architecture controls once the team agrees on the
shared protocol; no mandatory 64×64 training resolution is imposed. Validation uses
full tiles (`crop_size=None`). The canonical implementation also supports 32×32:
its first feature map is 8×8, sufficient for reduction ratio 8. Each input axis
must be at least 29; smaller inputs receive an actionable error. Tests cover the
29-pixel boundary, 32×32, and a non-square 65×61 input without architecture changes.
Recommend a matched full-resolution U-Net control even though 32×32 is supported.

### Shared training integration still required

At the audited commit `00ad41b`, there is no `src/train.py`, `src/losses.py`, model
factory, or neural training configuration schema. The documented training CLI is
not implemented. No replacement framework or speculative runnable YAML is added:
`src.reproduce` automatically dispatches every non-baseline YAML to the future trainer.
The baseline L-BFGS settings are not a neural-model training protocol.

When Senan supplies the framework:

1. Map architecture name `segformer_b0` to `SegFormerB0()` in the shared factory.
   Record random initialization, seed 42, full input resolution, and `crop_size: null`.
2. Pass the existing normalized `x` directly, with all channels in constants order.
   Compute shared loss externally from `(logits, y, valid)`; never pass labels to HF.
   Sanitize invalid targets before elementwise BCE and agree on an all-invalid
   batch policy. The README's earlier division by `valid.sum()` is undefined when
   that sum is zero. Tests use a local helper returning differentiable zero for this
   case; it is **not** the missing shared loss or a confirmed training policy.
3. Use the validation loader unchanged (`shuffle=False`, no cropping, no dropped
   samples). Concatenate sigmoid probabilities in iteration order, remove only the
   singleton channel axis, and save float16 `(N,64,64)` to `val_pred.npy`. Compute
   metrics in float32 before storage quantization, pooling the entire split rather
   than averaging batch F1/AP. AP is NaN if there are no valid positive labels.
4. Save `runs/<experiment>/config.yaml`, `best.pt`, `metrics.json`, and `val_pred.npy`.
   The wrapper supports ordinary `state_dict` serialization. Save the resolved
   model config, package versions, seeds, and agreed optimizer/schedule/budget too.
5. Agree on loss, optimizer, learning rate, batch size, epoch/compute budget, early
   stopping, and checkpoint selection before training. None is established here.

Existing normalization is train-only clipping/standardization, with previous fire
kept binary and missing weather mapped to normalized zero. No ImageNet normalization
is appropriate. Metrics are pooled valid-pixel precision, recall, F1, IoU and
average precision. New-fire-spread metrics and calibration need the shared team
evaluation pipeline; they are not implemented by this wrapper.

### Correctness and local timing

```bash
python -m pytest -q tests/test_segformer.py
python -m pytest -q tests
python -m src.benchmark_segformer --device cpu
# Only on a verified CUDA environment:
python -m src.benchmark_segformer --device cuda
```

All model tests use synthetic inputs; construction tests forbid network connections
and pretrained loading. The DataLoader integration uses temporary fake TFRecords
and converts train/validation only. Existing pipeline tests also exercise a temporary
synthetic test split; they do not access real test data. Checkpoints are temporary.
Seed equality is checked within one CPU runtime, not across devices or platforms.
The timing utility uses batch 2, FP32, two warmups and five measured iterations,
two CPU threads, eval/no-grad forward and train-mode forward+BCE+backward with gradient
clearing. CUDA timing synchronizes and reports peak allocated memory. It performs no
optimizer steps, includes no data-loading costs, and cannot estimate training duration.

Local verification on 2026-12-06: Windows 11 Pro, Ryzen 9 8940HX, Python 3.13.14,
PyTorch 2.15.0+cpu and Transformers 4.57.3 in ignored `.venv/`; `pip check` passed.
The pre-change suite passed 19 tests; the focused model suite passed 16 tests;
the final combined suite passed all 35 tests (no failures or skips).
CPU benchmark: 3,728,513 total/trainable parameters; median forward 13.153 ms
(range 13.083–13.629), forward+BCE+backward 51.098 ms (50.900–53.308).
These are five local samples under the configuration above, not research results.
The machine reports an RTX 5060 Laptop GPU (8151 MiB, driver 596.13), but this
PyTorch build has no CUDA: GPU timings, GPU peak memory and CUDA BF16 were not verified.
No real dataset arrays were opened. During the audit, the existing aggregate
`results/eda_stats.json` was read, including its test-summary entries; no test
predictions, visualization, or model selection were performed.

### Controlled comparisons for later phases

The planned matrix is A: standard U-Net/random, B: B0/random, C: ResNet18 U-Net/random,
D: identical ResNet18 U-Net/ImageNet/full fine-tuning, E: identical pretrained model
with partially frozen encoder. Attention U-Net remains a fallback. C versus D most
directly tests initialization; A versus B tests architecture under a matched protocol.
Use identical official splits, normalization, resolution, losses and metric definitions;
fix seeds, validation-only selection and early-stopping rules; record optimizer,
learning-rate policy, parameter counts, elapsed time and memory. Equal epochs do not
establish equal compute budgets. No later-phase model or experiment is implemented here.

Do not run `src.reproduce`, `src.prepare_data`, or `src.eda` on real data for this phase:
the first can download/train and the latter two inspect every split, even without
`--final-test`. The existing report's 20 GB GPU/BF16 claim is not a verified description
of the local machine. Existing dataset counts and validation baseline scores are
reported artifacts, not independently reproduced by these synthetic checks.
