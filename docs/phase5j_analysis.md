# Phase 5J analysis and reproduction

Use the [preregistered protocol](phase5j_preregistration.md) and
[resolved source config](../configs/phase5j/resnet18_differential.yaml)
with the existing CUDA environment, verified torchvision ImageNet V1
cache and prepared NDWS train/validation arrays. The smoke run is
isolated from training. The archived control is reused at its
realized 11-epoch budget.

```powershell
$py = '.\.venv-gpu\Scripts\python.exe'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:TORCH_HOME=Join-Path (Get-Location) '.torch-cache'
& $py -m pytest -q
if ($LASTEXITCODE -ne 0) { throw 'Regression suite failed' }
& $py -m tools.phase5j.preflight
if ($LASTEXITCODE -ne 0) { throw 'Preflight or smoke failed' }
$env:NDWS_OFFICIAL_TELEMETRY='1'
$env:PYTHONPATH=Join-Path (Get-Location) 'tools/phase4'
& $py -m src.train --config configs/phase5j/resnet18_differential.yaml --record-experiment
if ($LASTEXITCODE -ne 0) { throw 'Training failed' }
Remove-Item Env:NDWS_OFFICIAL_TELEMETRY
Remove-Item Env:PYTHONPATH
& $py -m tools.phase5j.analyze
```

For an existing run, start at analysis. The official checkpoint
artifacts are under `runs/phase5j/phase5j_resnet18_differential_seed42`.
The archive lacks contemporaneous shuffle hashes; the differential
run records the actual order and checks it against the reconstructed
archived order. The validation replay is sequential and uses FP32
scores for AP and matched budgets, with exact FP16 re-export checking.

- [Paired results, checksums and initialization evidence](../results/phase5j/summary.json)
- [Metrics, alert counts, and training efficiency](../results/phase5j/comparison.csv)
- [Validation AP convergence](../results/phase5j/validation_convergence.pdf)

## Verified seed-42 result

| Arm | Overall AP | New-fire AP | 1% recall | F1 at 0.5 | Best epoch |
|---|---:|---:|---:|---:|---:|
| Shared LR | 0.287647 | 0.240867 | 0.282336 | 0.134895 | 5 |
| Differential LR | 0.271672 | 0.217946 | 0.274938 | 0.116998 | 5 |
| Difference | -0.015975 | -0.022921 | -0.007398 | -0.017897 | 0 |

The differential policy missed all three gates. Its AP loss was
0.015975, its new-fire loss exceeded the 0.010 guardrail, and at the
same 75,003 alerts it found 759 fewer true fire pixels. Precision
at fixed 0.5 rose from 0.5601 to 0.5708 as the total alerts fell
from 14,045 to 11,716. At matched alert counts, precision, recall
and F1 fell at all three budgets. Both arms peaked at epoch 5;
the candidate did not regain its peak by epoch 11 despite falling
training loss. This pattern describes the tested policy on this split.
No feature retention mechanism was measured.

Both runs used 12,505,249 parameters and 5,148 optimizer updates.
The 11,204,736 encoder and 1,300,513 decoder/head parameters form
complete disjoint AdamW groups in the candidate. The 170 initial
state tensors, including the adapted RGB stem and all buffers,
matched the archived initial-state hash. All 81 regression tests
passed. Four batch-32 smoke updates passed with finite logits,
masked loss, gradients, and actual updates in the stem, body and
head. Offline restore matched logits and preserved group rates.
All 11 observed official sampler hashes matched reconstruction and
the 24 prior run artifact sets reverified after training.

The differential run took 226.6 s versus 281.4 s archived and
processed 930.3 versus 735.0 tiles/s inside the training loop.
Both peaked at 286.0 MiB allocated and 318.0 MiB reserved. Timing
includes uncontrolled cache and machine-load differences. No
inference benchmark was measured. Both FP32 replays recovered the
original sequential float16 arrays exactly. Recomputing on float16
changed AP by -0.000141 and -0.000171 respectively (differential,
shared). The primary comparison uses FP32.

The tested policy does not warrant immediate multi-seed replication.
This single-seed validation result does not determine whether other
ResNet LR policies would perform differently. The intervention also
changes how much AdamW shrinks encoder weights per update, even
though the configured weight-decay coefficient is identical.

## Final integration recommendation

Retain the shared-LR ResNet18 U-Net as the ImageNet baseline and the
standard U-Net as the primary learned validation reference. Archive
the differential-LR and hybrid findings alongside the prior results,
and keep the Phase 5I Sentinel-2 training on hold.
Consolidate verified configs, result tables, receipts and dataset
and code hashes into a local release manifest. Keep model binaries
and prediction arrays outside Git.

Before a separate final evaluation phase, have the team freeze the
model/checkpoint roster, seed handling, metrics, and any operating
rules with Yaqub. Final test access requires team authorization and
a fixed manifest. This phase ran no calibration, threshold fitting,
official test evaluation, or additional training experiments.
