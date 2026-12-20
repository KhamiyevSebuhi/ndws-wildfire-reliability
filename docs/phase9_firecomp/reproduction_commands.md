# Reproduction and provenance

Use the original GPU environment, the isolated worktree and the unchanged sibling Phase 7 store. No download is needed. Set the working directory to C:\Users\ADMIN\ndws-astra-phase8. The scripts require the local large artifacts omitted from Git.

```powershell
$env:ASTRA_SOURCE=(Resolve-Path ../ndws-wildfire-reliability).Path
$py="$env:ASTRA_SOURCE/.venv-gpu/Scripts/python.exe"
$env:HF_HUB_OFFLINE='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OMP_NUM_THREADS='4'
$env:OPENBLAS_NUM_THREADS='1'
& $py -B -m tools.phase9_firecomp.preserve
& $py -B -m pytest -q -p no:cacheprovider tools/phase9_firecomp/test_fire.py tools/phase8_multistream/test_models.py tools/phase7_feature_ablation/test_feature_ablation.py tools/phase7_feature_ablation/test_direct.py tests/test_metrics.py tests/test_resnet_unet.py tests/test_shared_training.py tests/test_phase5f.py tests/test_phase5f_resume.py tests/test_phase5h_hybrid.py tests/test_phase5j_resnet_lr.py tests/test_segformer.py --disable-warnings --tb=short --basetemp "runs/phase9_firecomp/synthetic-$([guid]::NewGuid())"
```

From the original checkout only, run the Phase 7 hash verifier and the preservation inventory with the snapshot argument.

```powershell
& .venv-gpu/Scripts/python.exe -B ../ndws-astra/tools/astra_phase7/verify.py; if($LASTEXITCODE){throw 'original'}; & .venv-gpu/Scripts/python.exe -B ../ndws-astra-phase8/tools/astra_phase8/preserve.py ../ndws-astra-phase8/results/astra_phase8/preservation_manifest.json
```

The commands below document the execution order in a **fresh isolated output location** with identical source paths, pre-recovery snapshot and confirmed budget. Existing jobs are immutable. Preserve the working tree's configs and never run the launcher twice in the same workspace. Preparation calls the supplied builder. Launch invokes the unmodified script, audits YAML and captures epoch 19. Its underlying command is shown as a comment. Phase 8 recovery uses the existing runs.

```powershell
& $py -B -m tools.phase9_firecomp.prepare
# powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 -Model Ferid -Python $py
& $py -B -m tools.phase9_firecomp.launch
& $py -B -m tools.phase9_firecomp.score primary
& $py -B -m tools.phase9_firecomp.training fork
& $py -B -m tools.phase9_firecomp.verify8
& $py -B -m tools.phase9_firecomp.training extended F3 Ubase Utransfer
& $py -B -m tools.phase9_firecomp.score secondary
& $py -B -m tools.phase9_firecomp.recheck
& $py -B -m tools.phase9_firecomp.diagnostics
& $py -B -m tools.phase9_firecomp.benchmark
& $py -B -m tools.phase9_firecomp.handoff
& $py -B -m tools.phase9_firecomp.robust Ubase Utransfer Uhidden Uinterleave Ushort
& $py -B -m tools.phase9_firecomp.secondary secondary
& $py -B -m tools.phase9_firecomp.summarize
& $py -B -m tools.phase9_firecomp.plots
& $py -B -m tools.phase9_firecomp.extra
& $py -B -m tools.phase9_firecomp.bench_u
& $py -B -m tools.phase9_firecomp.close
```

The launcher uses a unique timestamp. Actual run path and generated config digest are in F1.json. The primary preregistration preceded the first score and was committed later. Hardware and timing vary. A freshly trained trajectory need not match stored checkpoint replay. The deadline guard intentionally prevents late training. Handoff prose refers to this campaign only. Rebuild the summary with fresh results for any future experiment.
