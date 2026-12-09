# Phase 5F reproduction

Read [the preregistration](phase5f_preregistration.md) before running
the two official arms. The pinned model and config can be acquired with
the following PowerShell commands from the repository root.

```powershell
$revision = 'e60a9a037d1e59053ba06f2eff21344e9524176b'
$cache = Join-Path '.torch-cache/mit-b0' $revision
New-Item -ItemType Directory -Force $cache | Out-Null
$expected = @{
    'config.json' = '99388a06b9956e985c82872812630fcc7fd23cb8aa24138db52f088aa29e679c'
    'pytorch_model.bin' = '4af8348c2a802bf76115d34797ff5ce1d9f110bb8593c22d9b66d8bd7fa227fc'
}
foreach ($name in $expected.Keys) {
    $path = Join-Path $cache $name
    if (!(Test-Path -LiteralPath $path)) {
        $temp = "$path.part"
        & curl.exe --fail --silent --show-error --location --output $temp "https://huggingface.co/nvidia/mit-b0/resolve/$revision/$name"
        if ($LASTEXITCODE -ne 0) { throw "Download failed for $name" }
        if ((Get-FileHash -LiteralPath $temp -Algorithm SHA256).Hash -ne $expected[$name]) {
            throw "Unexpected SHA-256 for $name"
        }
        Move-Item -LiteralPath $temp -Destination $path -ErrorAction Stop
    }
    if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $expected[$name]) {
        throw "Unexpected SHA-256 for $name"
    }
}
```

Preflight requires fresh Phase 5F paths and the original prepared train and
validation files. The smoke test writes to the isolated smoke path and does
not initialize either official run. For already completed runs, skip
preflight and training and start with the verification and plot commands.

```powershell
$py = '.\.venv-gpu\Scripts\python.exe'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:TORCH_HOME=Join-Path (Get-Location) '.torch-cache'
& $py -m tools.phase5f.preflight
if ($LASTEXITCODE -ne 0) { throw 'Preflight or smoke test failed' }
& $py -m pytest -q
if ($LASTEXITCODE -ne 0) { throw 'Regression suite failed' }
$env:NDWS_OFFICIAL_TELEMETRY='1'
$env:PYTHONPATH = Join-Path (Get-Location) 'tools/phase4'
foreach ($arm in Get-ChildItem configs/phase5f/a?.yaml | Sort-Object Name) {
    & $py -m src.train --config $arm.FullName --record-experiment
    if ($LASTEXITCODE -ne 0) { throw "Training failed for $($arm.Name)" }
}
Remove-Item Env:NDWS_OFFICIAL_TELEMETRY
Remove-Item Env:PYTHONPATH
& $py -m tools.phase5f.analyze
if ($LASTEXITCODE -ne 0) { throw 'Artifact verification failed' }
& $py -m tools.phase5f.plot
```

The experiment artifacts remain under `runs/phase5f` locally.
The [summary](../results/phase5f/summary.json) and
[per-run CSV](../results/phase5f/per_run.csv) point to the verification
receipts, record the complete epoch telemetry, and distinguish raw
float32 evaluation from any float16 quantization differences.

## Seed-42 validation results

| Run | Overall AP | New-fire AP | Recall at 1% | F1 at 0.5 | Best epoch |
|---|---:|---:|---:|---:|---:|
| Archived SegFormer scratch | 0.220540 | 0.171793 | 0.226251 | 0.000019 | 29 |
| A1 pretrained, shared LR | 0.269386 | 0.231932 | 0.268115 | 0.077562 | 9 |
| A2 pretrained, differential LR | 0.246841 | 0.203767 | 0.249722 | 0.039758 | 3 |

Both pretrained runs completed 30 epochs and 14,040 updates, used identical
starting tensors and matched all 30 expected sampler hashes. A1 improved
overall AP by 0.048846 and new-fire AP by 0.060139 compared with scratch.
Its 1% recall gain was 4.19 percentage points, below the prespecified
5-point target. A2 improved on scratch in all three diagnostics and fell
below A1 by 0.022545 overall AP, 0.028165 new-fire AP and 1.84 percentage
points of 1%-budget recall. Both met the AP and new-fire gates. Neither met
all three gates. The standard U-Net seed-42 AP of 0.314574 remained 0.045188
above A1.

A1 ranked more true fire pixels into the same 75,003 alerts: 27,507 versus
23,212 for scratch. Expected mean false alerts per tile fell from 27.59 to
25.30 and the 95th percentile fell from 122 to 119. A2 recorded 25,620 true
positives at that budget. The matched-budget diagnostics show an AP and
ranking improvement beyond the fixed-0.5 shift. At 0.5, A1 detected only
4.19% of valid positives. No threshold was fitted.

A1 took 1,256.4 s and A2 1,152.2 s. Training-loop throughput was 411.1 and
450.5 tiles/s, respectively. Both used 238.6 MiB of live peak allocation,
288.0 MiB of peak reserved GPU memory, and about 4.64 GiB host peak process
working set. The archived scratch run took 1,027.7 s with the same GPU
memory peaks. The three runs have the same architecture and parameter
count. Timing can vary with host caching and laptop load, and does not
establish inference performance.

The selected pretrained checkpoints occurred earlier in training than
scratch. The later decline in validation AP and rise in validation loss
while training loss fell are consistent with overfitting to this split.
This screen cannot distinguish how much of the initialization gain comes
from transferable features versus the particular stem adaptation. It also
cannot establish that changing the encoder LR preserved or damaged any
specific representation. Checkpoint selection and the screen share the
validation data; one matched seed cannot establish a robust advantage.
The validation-only replay exactly reproduced all three original
float16 arrays. Float16 reduced overall AP by roughly 0.00010 to 0.00013,
so the reported point estimates and budget results use float32.

For confirmation, prioritize A1 at seeds 43 and 44 against the already
completed scratch counterparts using this same fixed protocol. Retain
adapted UNetFormer as the next architecture comparison after the
license and shape checks, with priority behind this replication.
No additional seeds, architectures, threshold fitting or official test
evaluation were performed.

- [Validation AP and new-fire comparison](../results/phase5f/validation_ap.pdf)
- [Matched alert budgets](../results/phase5f/validation_budgets.pdf)
- [Class-conditional score distributions](../results/phase5f/validation_distributions.pdf)
