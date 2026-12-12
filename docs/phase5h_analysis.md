# Phase 5H analysis and reproduction

The hybrid is an independent PyTorch refinement of the existing ResNet18
U-Net. The source is [resnet_unet.py](../src/models/resnet_unet.py).
It adds to the stride-16 decoder skip after layer4 has consumed the
unmodified feature. It does not change the encoder, shared decoder,
data normalization, or segmentation objective. See the
[preregistered design and decision gates](phase5h_preregistration.md).

Run with the prepared train and validation arrays and the existing
torchvision ImageNet V1 weights under `.torch-cache/hub/checkpoints`.
Preflight checks the cached weights, archive hashes, configuration,
initialization and sample order. Its bounded smoke requires a fresh
study directory. For existing completed runs, skip preflight and training.

```powershell
$py = '.\.venv-gpu\Scripts\python.exe'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:TORCH_HOME=Join-Path (Get-Location) '.torch-cache'
& $py -m pytest -q
if ($LASTEXITCODE -ne 0) { throw 'Regression suite failed' }
& $py -m tools.phase5h.preflight
if ($LASTEXITCODE -ne 0) { throw 'Phase 5H preflight or smoke failed' }
$env:NDWS_OFFICIAL_TELEMETRY='1'
$env:PYTHONPATH=Join-Path (Get-Location) 'tools/phase4'
& $py -m src.train --config configs/phase5h/hybrid.yaml --record-experiment
if ($LASTEXITCODE -ne 0) { throw 'Hybrid training failed' }
Remove-Item Env:NDWS_OFFICIAL_TELEMETRY
Remove-Item Env:PYTHONPATH
& $py -m tools.phase5h.analyze
if ($LASTEXITCODE -ne 0) { throw 'Verification failed' }
& $py -m tools.phase5h.plot
```

The summary retains the complete epoch telemetry, verification evidence
and checksums, initialization tensor counts, score distribution quantiles,
and false-alert burden. The FP32 diagnostic metrics are re-evaluated
using the AP-selected weights. Float16 is preserved for the original
prediction export. The archived control lacks contemporaneous sampler
hashes. The study reconstructs its seeded order and verifies all observed
hybrid hashes against it. The test split remains sealed.

- [Results and receipts](../results/phase5h/summary.json)
- [Per-run metrics, counts and efficiency](../results/phase5h/comparison.csv)
- [Validation convergence and new-fire AP](../results/phase5h/validation_ap.pdf)
- [Matched alert budgets](../results/phase5h/validation_budgets.pdf)
- [Class-conditional score distributions](../results/phase5h/validation_distributions.pdf)

## Verified results

The full regression suite passed 75 tests. Preflight verified the 23
archived artifacts, the official ImageNet checkpoint, and bitwise equality
of all 170 shared state tensors to the reconstructed archived initial
state. The hybrid adds 135,936 trainable parameters to 12,505,249 shared
parameters. Its eight-update smoke changed the encoder, decoder,
attention, local branch and position table and restored predictions
exactly. The isolated smoke peak was 419.7 MiB allocated and 444 MiB
reserved, including checkpoint restoration with two model instances.
Smoke throughput was 163 tiles/s with gradient checks and is separate
from timed official throughput.

| Seed-42 arm | Overall AP | New-fire AP | Recall at 1% | F1 at 0.5 | Best epoch |
|---|---:|---:|---:|---:|---:|
| Archived pretrained ResNet18 U-Net | 0.287647 | 0.240867 | 0.282336 | 0.134895 | 5 |
| Hybrid | 0.291464 | 0.239617 | 0.289364 | 0.148793 | 9 |

Both arms consumed 5,148 updates in 11 epochs. The hybrid improved AP
by 0.003817, below the prespecified +0.020 target. New-fire AP changed
by -0.001250, within the -0.010 guardrail. Recall at the same 75,003
alerts improved by 0.703 percentage points. The hybrid added 721 true
positives at that budget and reduced mean false-alert burden from
24.53 to 24.14 pixels per tile, while its 95th percentile increased
from 98.0 to 102.2. At fixed 0.5, the hybrid added 888 true positives
and 153 false positives. Ranking performance improved modestly overall,
with a small loss on the new-fire subset. Neither a ranking-only
explanation for the fixed-threshold change nor a calibration conclusion
follows from these data.

The hybrid took 269.7 s versus 281.4 s in the archived run and processed
761.3 versus 735.0 tiles/s inside the training loop. Its peak GPU use
was 307.3 MiB allocated / 352.0 MiB reserved compared with 286.0 / 318.0.
The observed wall-time difference can reflect archive-versus-current
host and laptop conditions. There is no inference benchmark. Both
FP32 replays reproduced the original sequential float16 exports exactly.
Float16 AP differences were -0.000149 for the hybrid and -0.000171
for the archived control. All 23 previously recorded artifact sets
were verified again after training.

As contextual references with different architectures or realized
budgets, seed-42 U-Net achieved AP 0.314574 at 8,892 updates, scratch
ResNet18 U-Net achieved 0.292340 at 5,616, and pretrained SegFormer A1
achieved 0.269386 at 14,040. The hybrid was 0.023110 below standard
U-Net. Its best epoch was 9 of 11, with AP declining in epochs 10 and
11. The short horizon leaves room for budget sensitivity, but there is
no sustained late increase supporting an automatic extension.

The screen used one seed and selected checkpoints on the same validation
split used to compare them. The hybrid tested one full refinement package
with extra capacity. To pursue this small effect, pair seed-43/44
replications with matched controls and prioritize a parameter-matched
convolution-only refinement. Local-only and attention-only ablations
could follow a reproducible effect. Defer a longer budget unless a
separate controlled learning-curve study is justified. Treat Sentinel-2
encoder transfer and MobileViT as separate research questions. No such
runs, calibration fitting, threshold selection or test evaluation
were performed.
