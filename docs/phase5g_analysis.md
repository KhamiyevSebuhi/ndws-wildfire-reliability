# Phase 5G replication and reproduction

Read the [preregistration](phase5g_preregistration.md) and
[hybrid licensing record](phase5g_hybrid_license.md). Use the same pinned
NVIDIA cache and prepared train and validation dataset as Phase 5F.
The [Phase 5F instructions](phase5f_analysis.md) show how to verify or
recreate that cache. Run from the repository root with the recorded CUDA
environment.

```powershell
$py = '.\.venv-gpu\Scripts\python.exe'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:TORCH_HOME=Join-Path (Get-Location) '.torch-cache'
& $py -m tools.phase5g.preflight
if ($LASTEXITCODE -ne 0) { throw 'Phase 5G preflight failed' }
& $py -m pytest -q tests/test_segformer.py tests/test_phase5f.py tests/test_phase5f_resume.py
if ($LASTEXITCODE -ne 0) { throw 'SegFormer regression tests failed' }
$env:NDWS_OFFICIAL_TELEMETRY='1'
$env:PYTHONPATH = Join-Path (Get-Location) 'tools/phase4'
foreach ($arm in Get-ChildItem configs/phase5g/a1_seed*.yaml | Sort-Object Name) {
    & $py -m src.train --config $arm.FullName --record-experiment
    if ($LASTEXITCODE -ne 0) { throw "Training failed for $($arm.Name)" }
}
Remove-Item Env:NDWS_OFFICIAL_TELEMETRY
Remove-Item Env:PYTHONPATH
& $py -m tools.phase5g.analyze
if ($LASTEXITCODE -ne 0) { throw 'Artifact verification failed' }
& $py -m tools.phase5g.plot
```

Preflight requires fresh replication directories. For completed runs
with existing local artifacts, start with analysis using the persisted
preflight record in `runs/phase5g/preflight.json`. The validator writes
all six new verification receipts under `results/phase5g` and checks
against the original receipts. Prior files remain untouched.

The working dataset fingerprint is
22579572b1e1d013130e043df4fd092a015955307b317da7f580a6345b64bc9d.
Both arms retain the same parameter count and data pipeline.
Within a seed, the paired training order is intentional. Orders shift by
one epoch between adjacent seeds, reusing 29 of their 30 permutations.
Seeds 43 and 44 have observed hashes for scratch and pretrained. Seed 42
has an observed pretrained order and reconstructed scratch order.
Checkpoint selection and scoring use the same validation split. The
repeated measurements describe sensitivity to initialization and sample
order; the data and paired runs support no independent test conclusion.

- [Per-run metrics and resource measurements](../results/phase5g/per_run.csv)
- [Paired differences and screening checks](../results/phase5g/paired_differences.csv)
- [Initialization, complete metrics and receipt references](../results/phase5g/summary.json)
- [Validation AP trajectories](../results/phase5g/validation_convergence.pdf)
- [Paired overall and new-fire metrics](../results/phase5g/validation_paired.pdf)
- [Matched-budget curves](../results/phase5g/validation_budgets.pdf)
- [Hybrid gate status](../results/phase5g/hybrid_status.json)

## Findings

Both replications finished at 30 epochs and 14,040 optimizer updates.
They took 1,011.4 s (seed 43) and 985.8 s (seed 44) in recorded trainer
wall time. The exact six FP16 exports reproduced from their AP-selected
checkpoints in original validation order. Rechecking the 21 pre-existing
experiment artifact hashes after training found no change. Nineteen
focused SegFormer weight-transfer, optimizer, restore and regression
tests passed before launching.

| Seed | Scratch AP | Pretrained AP | AP delta | New-fire AP delta | 1% recall delta (pp) |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.220540 | 0.269386 | +0.048846 | +0.060139 | +4.186 |
| 43 | 0.252174 | 0.256122 | +0.003948 | +0.007881 | -0.251 |
| 44 | 0.249631 | 0.262994 | +0.013363 | +0.018318 | +0.456 |
| Mean | 0.240782 | 0.262834 | +0.022052 | +0.028779 | +1.464 |
| Sample SD of paired differences | — | — | 0.023677 | 0.027655 | 2.384 |

The direction of the AP and new-fire AP gains replicated in every pair.
The gain at seed 42 accounts for about 74 percent of the summed paired
overall AP improvement. Neither new seed met the +0.020 individual AP
target, although the paired mean met it. All three met the new-fire
guardrail, two gained recall at the 1% alert budget, and zero met the
five-percentage-point recall target. No paired run or paired mean met all
three gates. At seed 43, higher recall at threshold 0.5 coincided with
slightly worse recall at the same 1% alert budget.

Pretraining moved selected epochs from 29/26/30 to 9/8/7 while retaining
the same realized budget. This is evidence of earlier validation peaks
under the tested policy. It cannot establish that a shorter independent
training protocol would keep the ranking gain. Mean training wall time
was 1,107.6 s for scratch and 1,084.5 s for pretrained with across-seed
sample SDs of 69.4 and 149.4 s. Both variants used the same 3,728,513
parameters and 238.6/288.0 MiB peak allocated/reserved GPU memory. Wall
times include hardware and loading variability. There are no inference
measurements. Re-evaluation from archived FP16 reduced overall AP by
0.000096 to 0.000139, so main comparisons use FP32.

The pretrained mean AP of 0.26283 remains below standard U-Net
(0.31232), scratch ResNet18 U-Net (0.29821), and full ImageNet
ResNet18 U-Net (0.28844) in the archived comparison. Those are context:
architecture and realized budgets differ. The three paired seeds share
one validation split and overlapping shuffle streams, and use that
validation split for checkpoint selection. These experiments do not
measure generalization or establish statistical significance.

Adapted UNetFormer stayed blocked at the licensing gate. No downstream
hybrid tests, smoke work or official run were performed. The matched
comparator retains AP 0.287647 at epoch 5, with 5,148 updates over 11
epochs. Retain pretrained A1 as the SegFormer reference and prioritize a
team-approved hybrid path over more loss or scheduler variants. No
additional training, calibration fitting, deployment threshold selection
or official test evaluation followed these runs.
