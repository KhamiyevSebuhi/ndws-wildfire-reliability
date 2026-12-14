# Phase 6A integration and final evaluation readiness

## Verified scope

The consolidated registry covers 25 completed model-training runs. It
separates the 15 original runs, three shared-LR pretrained SegFormer runs,
four loss-screen arms, two differential-LR screens, and one independent
hybrid. The blocked Sentinel-2 study has a separate status and zero official
updates. Its technical smoke records are outside the completed inventory.

All 25 runs matched archived artifact digests, including both checkpoints,
resolved configs, FP32 metric records, FP16 predictions, epoch telemetry,
and provenance. The best checkpoint epoch and final AdamW step counters
agree with the telemetry. Fifteen runs have verified prior FP32 diagnostics.
For ten older runs, this phase replayed each selected checkpoint once over
the 59 sequential validation batches, recovered the recorded validation
metrics, and reproduced the FP16 prediction export exactly. No FP32 arrays
were saved. The original Phase 5A handoff archive also matched its recorded
hash. The validation reconstruction digests and verified per-run checksums
are in the consolidated registry and replacement handoff.

Phase 6A did not initiate training, fit a calibration model, optimize a
threshold, access the official test split, or read test-result artifacts.
The project history records exposure to aggregate test-summary metadata
during the initial audit. The scope of that exposure is not used to infer
test performance, and the team should preserve this disclosure in the
final reproducibility record.

## Final evaluation roster and gates

Recommend 18 learned checkpoints as the main roster. Evaluate all seeds
42, 43, and 44 for the six replicated configurations. Standard U-Net is
the primary learned reference; shared-LR ImageNet SegFormer and shared-LR
ImageNet ResNet18 U-Net remain their corresponding transfer references.
The seven additional seed-42 arms are optional exploratory comparisons.
Include them only under a team-approved secondary analysis plan. Keep the
four loss-screen arms, two LR-policy arms and hybrid separate from replicated
summaries. In particular, BCE 3:1 showed a substantial operating-point
change and a small AP gain in one seed. Selecting the best validation seed
would add a second selection step after checkpoint selection.

The draft manifest records exact checkpoints and config hashes, all seeds,
and the validation-only baseline reference. Include persistence at 0.5
and the two train-fitted logistic models (per-pixel 12 features and
24 features with neighborhood means). Use their archived validation
threshold policies. The baseline CSV thresholds are rounded for display;
freeze the exact thresholds and logistic model hashes from their validated
artifacts before execution. An 18-checkpoint suite avoids seven exploratory
replays and simplifies interpretation. Across archived mean validation
passes, throughput telemetry sums to 63.1 s for the 18 learned checkpoints
or 85.8 s for all 25, excluding extra writing, calibration and uncertainty
analysis. These are a relative validation-workload proxy only.

| Gate | Current status |
|---|---|
| Roster, configuration hashes, checkpoint rule and seed policy | Draft records complete. Team approval pending. |
| Baselines and thresholds | Exact baseline hashes and authoritative threshold records pending. |
| Evaluation populations and metrics | Overall observed targets and observed-previous-fire-zero subsets specified. Freeze denominators, masks, AP implementation, alert-budget and threshold outputs. |
| Calibration and operating-point rules | Yaqub's versioned interface pending. Use FP32 replay for fitting if required, lock a grouped validation fit and assessment protocol, and record frozen calibrator and threshold hashes. |
| Failure-analysis strata | Predeclare new-fire, previous-fire distance, previous-fire unknown, weather/missingness, tile prevalence and ecoregion groupings where available. Freeze bins and minimum group sizes using train/validation only. |
| Uncertainty | Prefer paired incident-level resampling across checkpoints, or tile-level resampling if reliable incident grouping is unavailable. Freeze draws, interval method and treatment of strata before access. Report model-seed variability separately. |
| Evaluator reproducibility and leakage review | Pending. Pin code, environment, split scope, artifact output paths, class definitions and test one-pass orchestration. Require the approved manifest before opening test. |
| Team authorization | Pending. Run the approved suite in one evaluation phase with predeclared handling of technical failures. No model or threshold selection from test observations. |

The checked-in shared spread evaluator explicitly loads validation. It fits
a max-F1 threshold to the supplied validation scores, so that output is
descriptive. It does not establish the final calibration or operating-point
interface. No fetched ref exposed a distinct Yaqub calibration branch.
Before any final execution, Yaqub should confirm predictions and mask
alignment using the handoff and approve an immutably recorded evaluation
interface with the team. The current handoff remains local.

## Fetched branch audit

Audit base: `9bd018522002723dc3b5d6080398608fc2534de6`. Divergence is
local-only/remote-only commits relative to that base before Phase 6A.

| Remote ref | Tip | Merge base | Divergence | Both-side edits |
|---|---|---|---:|---|
| `origin/main` | `00ad41bde0015da7caf1b6bb0300aaed5ee1c3e1` | same as tip | 35/0 | none |
| `origin/feat/sanan-unet` | `4b0147f70c1c166264891edd1809686340a82762` | same as tip | 22/0 | none |
| `origin/codex/huot-paper-benchmark` | `9a631695fb5fa6b91c4fc5d17f042d7df6737faf` | `00ad41bde0015da7caf1b6bb0300aaed5ee1c3e1` | 35/1 | `README.md` |

The Huot benchmark ref moved from `139c88f` during fetch. A read-only
three-way preview showed the shared README edit without conflict markers.
Review the README and benchmark protocol together if the team wants
both changes. Keep the Huot benchmark in its own review. No concurrent
changes to the shared trainer, configs, metrics, or report paths appeared
on the fetched refs. The integrated trainer still has dispatch, split
guards, optimizer groups, and export changes for Senan and Sebuhi to
review. Require Yaqub's final evaluator revision before judging
cross-branch calibration compatibility. Keep absolute paths local and
use the SHA-pinned relative artifact paths for reviews.

## Report assembly and reproduction

The repository has modular fragments but no assembled TeX root with
`\documentclass`. No pdflatex, xelatex, lualatex, latexmk, or tectonic
command was available. The owner can input `sections/ferid_final_methods`,
`sections/ferid_final_floats`, `sections/ferid_final_results`, and
`sections/ferid_final_discussion` from the report root. Enable
`graphicx` and include `references.bib` plus `ferid_references.bib`.
The optional figure `figures/phase6a/validation_ap_vs_training_time.pdf`
provides the time tradeoff. Replace earlier Ferid fragments in the assembled
report to avoid duplicating the Phase 4 discussion. Existing fragments
are retained as history.

Run from the repository root with the archived environment, existing local
data and verified run folders. Consolidation requires CUDA for the ten
validation-only replays and does not fit models.

~~~powershell
$py = '.\.venv-gpu\Scripts\python.exe'
& $py -m tools.phase6a.consolidate
& $py -m tools.phase6a.report
& $py -m tools.phase6a.handoff
~~~

The numeric source of record is `results/phase6a/per_run.csv`;
`multiseed_summary.csv` and `.json` use sample SD, and
`matched_comparisons.csv` preserves each within-seed difference.
`single_seed_summary.csv` covers the seven screens without pooling them.
The published archive identity and extraction check are in
`results/phase6a/verification_receipt.json`.
