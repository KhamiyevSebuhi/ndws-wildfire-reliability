# Phase 5D loss screen

## Reproduction and artifacts

The preregistered protocol and the four resolved source configurations are
in [the protocol](phase5d_loss_screen_protocol.md) and
[configs/phase5d](../configs/phase5d/). From the repository root, with the
archived control and prepared train/validation dataset available, use the
existing shared trainer and Phase 4 telemetry observer:

```powershell
$py = '.\.venv-gpu\Scripts\python.exe'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$preflight = & $py -m tools.phase5d.preflight
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
[IO.File]::WriteAllText((Join-Path (Get-Location) 'runs/phase5d_preflight.json'), ($preflight -join "`n"))
$env:NDWS_OFFICIAL_TELEMETRY='1'
$env:PYTHONPATH = Join-Path (Get-Location) 'tools/phase4'
foreach ($arm in Get-ChildItem configs/phase5d/l?.yaml | Sort-Object Name) {
    & $py -m src.train --config $arm.FullName --record-experiment
    if ($LASTEXITCODE -ne 0) { Write-Warning "Check failed arm $($arm.Name)" }
}
Remove-Item Env:NDWS_OFFICIAL_TELEMETRY
Remove-Item Env:PYTHONPATH
& $py -m tools.phase5d.analyze
& $py -m tools.phase5d.plot
```

Preflight requires fresh arm directories and checks the archived control
receipt before training. For the completed screen, run just the analysis and
plot commands against the existing run directories and preflight JSON.
The analysis verifies the selected checkpoint, original sequential validation
order, SHA-256 checksums, and exact float16 re-export. The study uses fresh
float32 replay for all diagnostic metrics. The summary records the AP
differences after float16 serialization.

The [summary](../results/phase5d/summary.json) contains entire epoch
trajectories and budget diagnostics, including expected false-alert pixels per
tile. The [comparison CSV](../results/phase5d/comparison.csv) carries per-run
metrics, counts, timings and references to the verification receipts. Plots show
[validation AP](../results/phase5d/validation_ap.pdf),
[matched alert budgets](../results/phase5d/validation_budgets.pdf), and
[score distributions](../results/phase5d/validation_score_distributions.pdf).
The score plots normalize within each class. Scores below the plotted minimum
are grouped in the first bin.

## Interpretation limits

Checkpoint selection and the loss screen reuse one validation split. The
ranking and alert-budget scores are descriptive, with one initialization per
arm. The 1% budget ranks all valid validation pixels globally. Its cutoff is
an outcome of score ranking on this split and was never fitted for deployment.
New-fire AP uses pixels with an observed previous fire mask of zero, a valid
next-day label, and equal pixel weighting. Global pixel metrics can hide
heterogeneous performance across tiles and events.

Class weighting acts on logits during optimization. In an idealized
conditional-probability model, weighted BCE with positive multiplier w has
optimal sigmoid score w*p/(1-p+w*p). Its 0.5 operating point corresponds to
p = 1/(1+w). The learned network can also alter its ranking, so measured AP
and matched-budget recall are needed to distinguish the two effects. Differences
in raw objective values reflect different loss definitions.

Cumulative allocated memory is PyTorch live allocation, reserved memory is
the PyTorch allocator pool, and host memory is process peak working set.
Laptop load, cache warmth, and sequential execution order affect timing.
The control timing is truncated to the first 15 recorded epochs and its original
whole-run runtime describes 19 epochs. Its contemporaneous telemetry has
no sampler hashes. All four study arms record the actual consumed order.
The official test split stayed sealed.

## Results

All four new arms completed 15 epochs and 7,020 optimizer updates each in
1,004.3 s of combined trainer wall time. The archived Focal checkpoint was
eligible because its AP maximum was epoch 13 both within the horizon and
over its original 19-epoch run.

| Arm | Best epoch | Overall AP | New-fire AP | Recall at 1% | F1 at 0.5 | First 15 epoch seconds | Peak allocated MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Archived Focal | 13 | 0.314574 | 0.267780 | 0.290348 | 0.197201 | 250.8 | 464.6 |
| L1 Unweighted BCE | 13 | 0.314584 | 0.264335 | 0.299179 | 0.166407 | 256.8 | 464.6 |
| L2 BCE 3:1 | 10 | 0.316742 | 0.268805 | 0.295456 | 0.344804 | 240.6 | 464.6 |
| L3 Focal 3:1 | 13 | 0.310853 | 0.258219 | 0.294442 | 0.355427 | 244.7 | 464.6 |
| L4 inverse-frequency BCE | 12 | 0.298430 | 0.257767 | 0.275728 | 0.196356 | 241.5 | 464.6 |

No arm met the +0.020 AP or +0.050 recall gain targets. L2 had the highest
overall and new-fire AP, with absolute gains of 0.002168 and 0.001025. Its
recall rose 18.44 percentage points at 0.5 and 0.51 percentage points at
the matched 1% budget. At 0.5 it alerted 78,645 pixels versus 22,385 for
Focal. It also had a higher 95th percentile false-alert burden at the 1%
budget, despite a slightly lower mean (111.2 versus 100.2 false alerts per
tile at the 95th percentile). L1 had the best 1% recall, but its gain was
0.88 percentage points and its new-fire AP fell. L3 gave the highest
F1 at 0.5 while losing overall and new-fire AP. L4 crossed the safety
margin by 0.00001266 AP and produced 686,724 false positives at 0.5
(83.76% recall, 11.12% precision). The result close to the margin is a
deterministic gate outcome under FP32 replay, with no claim about how
precisely the underlying effect is estimated.

The median positive score was 0.343 for Focal, 0.296 for L2, 0.419 for
L3 and 0.953 for L4. L2 spread the class-conditional scores and put 30.46%
of positive scores above the fixed operating point versus 12.01% for
Focal. The changes at a fixed 0.5 operating point were much larger than
the improvements at matched alert budgets. AP and matched-budget recall
show limited ranking improvement for L2 and degraded ranking for L4.
Float16 reduced L4 AP by 0.002377 versus FP32, the largest change in the
screen.

## Follow-up decision

If the team wants to check whether the small L2 ranking gains replicate,
compare L2 with matched Focal controls at seeds 43 and 44 under the same
15-epoch budget. Verify archived control eligibility for each seed
before reusing its selected checkpoint. This is a targeted replication
of a small effect, with the Focal control still the reference loss.
Defer a Dice combination and loss transfer to ResNet18 U-Net Scratch or
SegFormer until replication supports a ranking benefit or an explicit
new-fire hypothesis justifies the extra experiment.

Study SegFormer budget and schedule separately. The archived best epochs
were 29, 26 and 30 out of 30. A fixed 60-epoch experiment could extend
the same constant-rate protocol and report AP at common update milestones.
A different experiment could compare one preregistered learning-rate
schedule at the original 30-epoch horizon with constant-rate Focal.
Neither follow-up was run in this phase.
