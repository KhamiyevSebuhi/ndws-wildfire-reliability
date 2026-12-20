# Reproduction guide

The original protected checkout is the read-only input root. Use the Astra worktree for outputs. No external download is needed. Run in PowerShell from the Astra root with the existing local environment.

```powershell
$env:ASTRA_SOURCE=(Resolve-Path ../ndws-wildfire-reliability).Path
$py="$env:ASTRA_SOURCE/.venv-gpu/Scripts/python.exe"
$env:TORCH_HOME="$env:ASTRA_SOURCE/.torch-cache"
$env:HF_HUB_OFFLINE='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OMP_NUM_THREADS='4'
$env:OPENBLAS_NUM_THREADS='1'
& $py -B -m pytest -q tools/phase7_feature_ablation tests/test_metrics.py tests/test_resnet_unet.py tests/test_shared_training.py tests/test_phase5f_resume.py tests/test_phase5h_hybrid.py tests/test_phase5j_resnet_lr.py tests/test_segformer.py --basetemp "runs/phase7_feature_ablation/synthetic-$([guid]::NewGuid())"
```

For a new execution use an empty, isolated output tree. The checked-in result set is the evidence for this execution. Never reuse completed experiment directories. The following path allows clean reproductions using tracked scripts, preserving reference receipts and preregistrations. In a new local worktree based at the final Astra commit, create a new empty execution directory and use the worktree as PYTHONPATH. The original check_overlap.py and verify.py have separate instructions in independent_audit.md. Paths below resolve relative to the fresh execution root.

```powershell
$env:PYTHONPATH=(Get-Location).Path
$execution=Join-Path $env:PYTHONPATH ("runs/phase7_feature_ablation/reproduction-"+[guid]::NewGuid())
New-Item -ItemType Directory -Path "$execution/results/phase7_feature_ablation","$execution/docs/phase7_feature_ablation","$execution/runs/phase7_feature_ablation"
Copy-Item results/phase7_feature_ablation/duplicate_groups.json "$execution/results/phase7_feature_ablation"
Set-Location $execution
function Invoke-AstraStage([string]$ModuleName,[string[]]$StageArgs=@()) {
    & $py -B -u -m "tools.phase7_feature_ablation.$ModuleName" @StageArgs
    if ($LASTEXITCODE -ne 0) {throw $ModuleName}
}
Invoke-AstraStage duplicates
Invoke-AstraStage stats
Invoke-AstraStage replay
Invoke-AstraStage audit_more
Invoke-AstraStage historical @('enroll')
Invoke-AstraStage registry
Invoke-AstraStage historical @('0','1','2')
Invoke-AstraStage smoke
Invoke-AstraStage engine
Invoke-AstraStage historical @('3','4')
Invoke-AstraStage direct @('enroll')
Invoke-AstraStage direct
Invoke-AstraStage schedule @('enroll')
Invoke-AstraStage schedule
Invoke-AstraStage benchmark
Invoke-AstraStage analysis
Invoke-AstraStage figures
Invoke-AstraStage validate
Invoke-AstraStage direct_p2 @('enroll')
Invoke-AstraStage direct_p2
Invoke-AstraStage figures
```

The conditional direct and schedule addenda describe this campaign's selected density candidate. A different winner on an independent rerun requires a new conditional addendum. The direct guard rejects that case. The final validation script checks counts for this exact branch of the protocol. The engine's --resume flag recovers interrupted runs from completed block checkpoints only. Exact recovery assumes the same machine, installed environment and input files. Historical trainer restoration uses src.train.train with the saved resolved config and resume=True. The original scheduling scripts were for sequencing this session only, including the December 18 deadline. Do not run both the manual sequence and those wrappers.

Large checkpoint files and FP32 arrays remain local under runs/phase7_feature_ablation. Results, hashes, configuration manifests and analysis scripts are separately tracked. Run the integrity check from the original checkout as documented in the initial audit.
For the final integrity check use the original checkout user for verify.py. The writer account could not open the v2 ZIP. The original account verified all files including both handoffs at closure. protected_close.json records the original process output, exit code, preservation manifest digest and timestamp. close.py checks this evidence against the manifest bytes and rehashes the new artifacts. The input receipt is session-specific. Creating a fresh receipt requires a fresh original-account verification. Use the exact original preservation manifest bytes because Git can normalize Windows line endings.
