$ErrorActionPreference='Stop'
$py="$env:ASTRA_SOURCE/.venv-gpu/Scripts/python.exe"
$env:OMP_NUM_THREADS='4'
$env:OPENBLAS_NUM_THREADS='1'
$limit=(Get-Date).AddHours(5)
while (!(Test-Path 'runs/astra_phase7/fresh_phase5f_a1_shared_lr_seed42/timing.json')) {
 if ((Get-Date) -gt $limit) {throw 'previous stage wait limit'}
 Start-Sleep -Seconds 20
}
Start-Sleep -Seconds 10
& $py -B -m pytest -q tools/astra_phase7 tests/test_metrics.py tests/test_resnet_unet.py tests/test_shared_training.py tests/test_phase5f_resume.py tests/test_phase5h_hybrid.py tests/test_phase5j_resnet_lr.py tests/test_segformer.py --disable-warnings --tb=short --basetemp "runs/astra_phase7/synthetic-$([guid]::NewGuid())"
if ($LASTEXITCODE -ne 0) {throw 'tests'}
foreach ($stage in @('direct','schedule','benchmark','analysis','figures')) {
 & $py -B -u -m "tools.astra_phase7.$stage"
 if ($LASTEXITCODE -ne 0) {throw $stage}
}
