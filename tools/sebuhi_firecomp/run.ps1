param(
    [ValidateSet('Sanan', 'Ferid')]
    [string]$Model,
    [Parameter(Mandatory)]
    [ValidateSet('22511', '32952')]
    [string]$Variant,
    [Parameter(Mandatory)]
    [string]$MaskArchive,
    [string]$Python = 'python'
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$MaskArchive = (Resolve-Path -LiteralPath $MaskArchive).Path
Push-Location -LiteralPath $repo
try {

    if (!$Model) {
        $choice = Read-Host 'Sanan ucun 1, Ferid ucun 2 yazin'
        switch ($choice) {
            '1' { $Model = 'Sanan' }
            '2' { $Model = 'Ferid' }
            default { throw '1 ve ya 2 secin.' }
        }
    }

    switch ($Model) {
        'Sanan' {
            $sourceConfig = 'runs/unet_focal_distance_aux_count/config.yaml'
            $modelName = 'unet'
        }
        'Ferid' {
            $sourceConfig = 'configs/phase5f/a1.yaml'
            $modelName = 'segformer'
        }
    }

    if (!(Test-Path -LiteralPath 'src/train.py') -or !(Test-Path -LiteralPath $sourceConfig)) {
        throw "Model config was not found in this checkout: $sourceConfig"
    }
    if (!(Test-Path -LiteralPath 'data/processed/train_x.npy')) {
        throw 'Evvelki NDWS data/processed qovlugunu hazirlayin.'
    }

    & $Python -c 'import numpy, yaml, torch; assert torch.cuda.is_available()'
    if ($LASTEXITCODE -ne 0) { throw 'NumPy, PyYAML ve CUDA destekli PyTorch olan Python muhitini aktiv edin.' }

    $mixed = "data/ndws_firecomp_$Variant"
    $expected = if ($Variant -eq '22511') { 7532 } else { 17973 }
    $metadata = Join-Path $mixed 'meta.json'
    if (!(Test-Path -LiteralPath $metadata)) {
        $staging = "$mixed.build-$([guid]::NewGuid().ToString('N'))"
        & $Python -m tools.sebuhi_firecomp.build --ndws data/processed --output $staging --firecomp $MaskArchive --expected-firecomp $expected
        if ($LASTEXITCODE -ne 0) { throw "Qarisiq data hazirlana bilmedi. Yari qalan qovluq: $staging" }
        Move-Item -LiteralPath $staging -Destination $mixed
    }
    $dataInfo = Get-Content -Raw -LiteralPath $metadata | ConvertFrom-Json
    $archiveHash = (Get-FileHash -LiteralPath $MaskArchive -Algorithm SHA256).Hash
    if ($dataInfo.splits.train.n -ne [int]$Variant -or $dataInfo.firecomp_archive_sha256 -ne $archiveHash) {
        throw "The existing dataset does not match the selected variant and archive: $mixed"
    }

    $tag = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
    $config = "configs/${modelName}_ndws_firecomp_${Variant}_${tag}.yaml"
    $run = "runs/${modelName}_ndws_firecomp_${Variant}_${tag}"
    $configure = @'
import sys
from pathlib import Path
import yaml

source, output, data, run = sys.argv[1:]
cfg = yaml.safe_load(Path(source).read_text(encoding="utf-8"))
cfg.update(data_dir=data, run_dir=run)
Path(output).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
'@
    $configure | & $Python - $sourceConfig $config $mixed $run
    if ($LASTEXITCODE -ne 0) { throw 'Yeni config yaradila bilmedi.' }

    & $Python -m src.train --config $config
    if ($LASTEXITCODE -ne 0) { throw 'Telim tamamlanmadi.' }

    Write-Output "Neticeler: $run/metrics.json"


} finally {
    Pop-Location
}
