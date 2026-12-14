# Reproduce the Phase 6C inference benchmark

Run from the repository root using the Windows CUDA environment pinned
by requirements-gpu.txt. Keep the verified data/processed validation
files and the seven run directories in their original locations. The
benchmark verifies the validation reconstruction hashes in the Phase 6A
registry and restores best.pt offline. Use a fresh output directory for
each repeat.

~~~powershell
$py = '.\.venv-gpu\Scripts\python.exe'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:MPLCONFIGDIR = Join-Path $env:TEMP 'ndws-phase6c-matplotlib'
& $py -m tools.phase6c.benchmark --output results/phase6c_repeat
& $py -m tools.phase6c.figures --results results/phase6c_repeat --figures results/phase6c_repeat/figures --table results/phase6c_repeat/inference_table.tex
~~~

The timing CSV distinguishes 'forward', 'host_request', and 'h2d'
intervals. The pipeline includes GPU copies in both directions and returns
raw logits. It excludes acquisition, normalization, sigmoid, persistent
storage, and application logic. GPU forward times are per batch.
Throughput is batch size divided by mean elapsed time. Model-only BF16
can reuse cached cast weights. The request path opens a separate
autocast context per call. Three warmed rounds characterize this laptop
session. The actual model, batch, and precision order is retained in
metadata. Peaks in gpu_memory.csv are PyTorch allocator values and
include the resident model and inputs.

Numerical checks use 64 fixed validation tiles. Archived FP16 exports
are compared with fresh FP32 results without overwriting prior artifacts
or storing a new prediction array. BF16 threshold-change and AP results
refer to that subset. Pareto points use seed-42 cost and three-seed mean
validation AP. The hybrid uses its single-seed AP. Small runtime
differences within a shared topology are sensitive to measurement
variability.
