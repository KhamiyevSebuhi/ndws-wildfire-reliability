# Phase 6C inference benchmark preregistration

Source of the roster: Phase 6A consolidated registry at base commit
675c5463491b77a62121eeff53ae6d8c0e26e730. Use the AP-selected seed-42 best
checkpoint of each of six replicated configurations and the independent
hybrid. Verify SHA-256 for config, checkpoint, and archived predictions.
Strictly restore with the production factory offline. No new training,
model conversion, fitted calibration/thresholds, or access to test data.

## Workload and controls

- Model evaluation mode, PyTorch inference mode, eager execution.
- One synthetic FP32 normal tensor of 32 native 12-channel 64x64 tiles
  from a dedicated CPU generator (seed 606). Every case uses its leading B
  tiles. Model-only inputs and weights are resident on the measured device.
- Primary FP32 uses the archived policy: matmul highest (TF32 disabled
  for matmul), cuDNN TF32 allowed, cuDNN benchmark disabled. CUDA BF16
  autocast is a separate comparison; weights and input storage remain FP32.
  CPU timings use FP32, four intra-op threads and one inter-op thread.
- Three independently warmed measurement rounds on each device; shuffle
  model and case order using Python Random with fixed seeds 20600 + round
  (CUDA) and 20700 + round (CPU). Record round order, plus GPU/power/host
  snapshots where available. Run sequentially with one GPU model resident.
- Keep only the 7 specified seed-42 checkpoints. Summarize inference
  efficiency against mean validation AP across seeds 42/43/44 where
  available; use only seed 42 for the hybrid and label this difference.

## Timing and memory

- CUDA model-only: B=1,8,16,32; 20 warmup then 64 timed forwards per
  case per round, with CUDA events around each forward and one
  synchronization after the timed sequence. Preallocate/prime events.
  This captures observed device-stream time per batch during a sequence
  of calls, including any stream gaps. Throughput = batch size divided
  by mean per-batch time. Pool 192 samples per case; also retain each
  round median and pooled sample SD and P95. Keep one autocast context
  around warmup and model-only measurements (cached cast weights).
- Host request path on CUDA: B=1,32; 8 warmup then 24 timed requests per
  round. Pinned FP32 input and preallocated device input/output destination.
  Synchronously time H2D input copy + forward + D2H raw-logit copy with
  wall clock; record H2D separately by CUDA event. Open a fresh autocast
  context per request, approximating an independent request. Exclude
  normalization, sigmoid, data loading, I/O and application overhead.
- CPU: B=1,8; 6 warmup/15 timed per round, perf_counter around forward.
  Pooled median/P95, mean, SD, and tiles/s from the mean.
- GPU allocator: after transferring the model and synthetic input, empty
  unused cache, record resident allocated/reserved MiB, reset peak
  counters, then capture peak allocated/reserved during warmup plus the
  model-only loop. Model/buffers/input are included; transfers and host
  pipeline samples are excluded. Report the maximum of three round peaks
  and retain all round values.

## Numerical checks

Use two fixed full batch-32 validation blocks (indices 320:352 and
1152:1184, zero-based half-open), aligned to the archived validation
batching. Verify processed validation source digests. Check shapes and
finite logits/probabilities, repeat eval calls exactly on GPU FP32, and
compare FP32 re-quantization and absolute errors to canonical FP16
exports. Record CPU-vs-GPU FP32 probability differences. For CUDA BF16
on the same inputs, report valid-pixel mean/max absolute probability
difference, threshold-0.5 decision changes, and subset AP delta if there
are at least 100 valid positives and negatives. Benchmark BF16 per model
only if native BF16 is available, all logits/probabilities are finite,
maximum valid-pixel probability change is at most 0.10, and decision
changes are at most 1% of valid pixels. This is a benchmark sanity gate,
not a BF16 equivalence or deployment criterion.

## Analysis

Pareto objectives are to maximize validation AP and minimize CUDA FP32
batch-1 median device latency, batch-32 peak allocated MiB, or parameter
count, or maximize CUDA FP32 batch-32 mean-time-derived throughput.
Define dominance by no worse on both axes and strictly better on one;
retain exact numeric membership and avoid interpreting near-tied
single-laptop measurements as architecture advantages. Report both
absolute storage of F32 parameters and actual best.pt and last.pt sizes.
No MAC/FLOP estimates are required. Publish raw timings, receipts, memory,
numerics and environment, plus the figures and separate report fragments.
