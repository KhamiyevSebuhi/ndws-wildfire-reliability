$ErrorActionPreference='Stop'
$py="$env:ASTRA_SOURCE/.venv-gpu/Scripts/python.exe"
$env:OMP_NUM_THREADS='4'
$env:OPENBLAS_NUM_THREADS='1'
$limit=(Get-Date).AddMinutes(75)
while (!(Test-Path 'runs/astra_phase7/fresh_phase4_resnet18_unet_pretrained_focal_fp32_seed42/timing.json')) {
 if ((Get-Date) -gt $limit) {throw 'historical time guard'}
 Start-Sleep -Seconds 15
}
Start-Sleep -Seconds 5
& $py -B -m tools.astra_phase7.smoke
if ($LASTEXITCODE -ne 0) {throw 'smoke'}
& $py -B -u -m tools.astra_phase7.engine
if ($LASTEXITCODE -ne 0) {throw 'training'}
& $py -B -u -m tools.astra_phase7.historical 3 4
if ($LASTEXITCODE -ne 0) {throw 'historical'}
