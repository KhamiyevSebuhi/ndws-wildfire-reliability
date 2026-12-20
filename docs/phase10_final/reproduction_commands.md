# Evidence reproduction

The local stores in ndws-wildfire-reliability, ndws-astra and ndws-astra-phase8 are needed, including the cached ImageNet weights, original supplied archive in Downloads, extracted members, generated config and ignored run directories. Use the original bytes for SHA-256 checks. Line-ending conversion may change file digests. Do not use optimized Python, because guard checks rely on assertions.

## Local checks without fitting research models

```powershell
Set-Location C:/Users/ADMIN/ndws-astra-phase8
$env:ASTRA_SOURCE=(Resolve-Path ../ndws-wildfire-reliability).Path
$py="$env:ASTRA_SOURCE/.venv-gpu/Scripts/python.exe"
$env:TORCH_HOME="$env:ASTRA_SOURCE/.torch-cache"
$env:HF_HUB_OFFLINE='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OMP_NUM_THREADS='4'
$env:OPENBLAS_NUM_THREADS='1'
& $py -B -m tools.phase10_final.preserve
& $py -B -m tools.phase10_final.verify
& $py -B -m pytest -q -p no:cacheprovider tools/phase10_final/test_final.py tools/phase9_firecomp/test_fire.py tools/phase8_multistream/test_models.py tools/phase7_feature_ablation/test_feature_ablation.py tools/phase7_feature_ablation/test_direct.py tests/test_metrics.py tests/test_resnet_unet.py tests/test_shared_training.py tests/test_phase5f.py tests/test_phase5f_resume.py tests/test_phase5h_hybrid.py tests/test_phase5j_resnet_lr.py tests/test_segformer.py --disable-warnings --tb=short --basetemp "runs/phase10_final/synthetic-$([guid]::NewGuid())"
Push-Location $env:ASTRA_SOURCE
try {
  & .venv-gpu/Scripts/python.exe -B ../ndws-astra/tools/astra_phase7/verify.py; if($LASTEXITCODE){throw 'original'}; & .venv-gpu/Scripts/python.exe -B ../ndws-astra-phase8/tools/astra_phase8/preserve.py ../ndws-astra-phase8/results/astra_phase8/preservation_manifest.json
} finally { Pop-Location }
```

The regression suite uses isolated synthetic scratch space. The verifier checks the expanded launcher histories and both handoffs, compares the registry, sampler and initialization hashes, restores all eleven new endpoints, and matches saved FP32 validation arrays and the original FP16 export. The audit checks predate training. The exact design file was created at 19:00 local time, before the launcher began at 19:04. Commit 4a9878d was made while epoch one was running, before the first reported validation score. The launch record therefore references the preceding commit. The transfer script subsequently normalized JSON histogram keys during replay and skipped a completed continuation on recovery. Neither adjustment changed the training policy.

## Execution history for audit only

The following are historical invocations, shown as comments. Training is closed. No repeat in the completed checkout is authorized. The original script was invoked by launch. The handoff and analysis writers protect existing artifacts. Registry generation uses verification after all jobs have finished.

```powershell
# & $py -B -m tools.phase10_final.preserve
# & $py -B -m tools.phase10_final.prepare
# Builder arguments --ndws data/processed --firecomp firecomp_ndws_masks_32952.npz --expected-firecomp 17973 --output data/ndws_firecomp_32952
# & $py -B -m tools.phase10_final.launch
# powershell -NoProfile -ExecutionPolicy Bypass -File .\run_32952.ps1 -Model Ferid -Python $py
# & $py -B -m tools.phase10_final.handoff
# & $py -B -m tools.phase10_final.experiments
# & $py -B -m tools.phase10_final.analysis
# & $py -B -m tools.phase10_final.benchmark
# & $py -B -m tools.phase10_final.inventory
# & $py -B -m tools.phase10_final.verify
# & $py -B -m tools.phase10_final.consolidate
# & $py -B -m tools.phase10_final.plots
```

Inventory regenerates the main table from prior records plus the five fresh Phase 7 replays. Consolidate adds supplemental checkpoint and paired tables to master.json. Plots produces PDF and PNG figures. Use a separate copy for regenerating derived files. Relative paths are anchored at the project checkout. See [registry](../../configs/phase10_final/registry.json), [source audit](../../results/phase10_final/audit.json), [launch command](../../results/phase10_final/launch.json), [launcher history](../../results/phase10_final/launcher.txt) and [earlier provenance](../phase9_firecomp/reproduction_commands.md).
