# Final evaluation readiness and integration

**The official test split remains sealed.** The following policy is proposed
for team approval. The current results cover validation only.

| Gate | Status and evidence or action |
|---|---|
| Model configurations frozen | The 15 exact configs and checksums are recorded. Confirm as the final suite and prohibit further tuning against test data. |
| Checkpoint selection rule frozen | Best validation AP with first strict improvement is the rule used for all runs. Confirm the recorded hashes. |
| Seed handling frozen | Proposed primary policy is all 15 existing AP-selected checkpoints, with per-seed results and descriptive model summaries. Team sign-off is pending. |
| Calibration procedure established | Yaqub and team to agree the method, shared inputs and version. Fit before opening test. |
| Validation threshold-selection rule established | Define the objective, tie handling, scope per model/seed, and fallbacks before fitting. Preserve 0.5 as a reference operating point. |
| Thresholds frozen before test access | Pending. Record the threshold table and checksum with the manifest. |
| Calibration fitting separated from evaluation | Pending. Document the validation fitting split or predeclared grouped folds. Report same-split fits as descriptive. Evaluate frozen calibrators and thresholds on independent data only after authorization. |
| New-fire-spread subset definitions frozen | Pending. Agree valid target and observed prior-fire eligibility, distance definitions, and handling of unknown previous-fire values. |
| Failure-analysis categories frozen | Pending. Specify thresholds/bins, missingness, denominators, and treatment of small strata without using test observations. |
| Metric definitions frozen | AP and pooled valid-pixel precision, recall, IoU and F1 are implemented. Freeze exact metric code and calibration/subset additions. |
| Uncertainty methodology established | Pending. Proposed paired resampling uses identical tile draws for compared predictions, or shared incident/spatial blocks if usable grouping exists. Pixels within tiles cannot be assumed independent. Report seed spread separately from resampling uncertainty. |
| Test evaluator reviewed for leakage | Pending. Review the actual final evaluator, split guards, frozen input manifests, artifact writes and rerun policy. The shared spread evaluator is validation-only. |
| Final experiment manifest recorded | Validation inventory and hashes exist. Final pinned manifest must add suite approval, evaluator commit, calibrator and threshold hashes, metric specification and uncertainty settings. |
| Team approval obtained | Pending. No real test access in Phase 5A. |

## Proposed seed policy

Evaluate all five configurations and all three preregistered seeds in one
authorized final phase. Report all 15 rows and model-level descriptive
summaries, using the same approved metric and calibration policy. Do not
rank seeds on final test metrics to decide what to report. Selecting the
highest-validation seed would add a selection step on top of checkpoint
selection and can favor lucky validation outcomes. If the team needs a
smaller suite, preregister seed 42 for every architecture using its
historical role, before accessing any test data, and note the reduced
representation of seed variation. The proposed report uses all 15 unless
the team replaces this policy before release. One authorized evaluation
phase can execute the entire predefined suite; it cannot become an
iterative test-driven development loop.

## Remote and report integration

The read-only fetch found `origin/main` at `00ad41b`,
`origin/feat/sanan-unet` at `4b0147f`, and
`origin/codex/huot-paper-benchmark` at `139c88f`. No ref naming or
history exposed a Yaqub calibration branch. The Senan ref is already an
ancestor of the local feature branch. The Huot branch touches README
and adds a benchmark module, validation CSV and tests. A read-only
three-way preview found a shared README edit without conflict markers.
Keep that optional benchmark separate and review README semantics before
integrating both. The new report fragments have no path collision in the
fetched refs. No merge, push, or remote branch modification was made.

1. Ask Senan and Sebuhi to review the trainer integration, especially
   model dispatch, masked-loss handling, train/validation isolation and
   experiment provenance. Merge or reconcile shared framework changes
   through the team's normal review process.
2. Review a focused Ferid change set containing the model and training
   tooling, YAMLs and tests, then the validation-only verified summaries,
   report fragments, references and handoff manifest. Keep the ZIP,
   checkpoints and predictions outside the pull request. Preserve the
   recorded experiment code commits in any integration notes.
3. Let the report owner input the Ferid fragments and tables, incorporate
   the six existing validation figures, and add `ferid_references` next
   to the existing bibliography. Resolve shared text at assembly time.
   The existing setup text mentions a 20 GB GPU and BF16; use the explicit
   RTX 5060 and FP32 conditions for the five-model comparison. Label AP
   and fixed-0.5 metrics separately from validation-tuned baseline F1.
4. Ask Yaqub to confirm the portable schema and the need for float32
   score generation. Freeze the remaining gates, perform a leakage
   review, and obtain the team's explicit approval before test access.

The checkout contains modular report sections and bibliography files but
no report master or installed TeX engine was found. The owner should
include the sections under Methods, Results, and Discussion, input the
two tables once from the report root, load `graphicx` for the efficiency
table's width adjustment, and compile in the assembled IEEE document.
Use two-column placement for the six validation PDFs,
particularly the convergence and paired panels. In the two scatter
figures, circle, square and triangle denote seeds 42, 43 and 44. The
paired panels use different AP axis spans to keep small contrasts visible.

## Phase 5A review and transfer record

The audit reconciled the original trainer metrics, artifact receipts,
provenance, per-run CSV, 100 descriptive rows and nine paired rows. The
published rounded AP values, contrast directions and threshold policies
match the underlying records. No numerical correction to Phase 4 was
required. Keep the seed-42 relative U-Net advantage (42.64 percent,
relative to SegFormer in that seed) distinct from the three-seed paired
mean difference (+0.07153 AP). All six existing PDFs were rendered and
reviewed. Small axes and seed markers are easier to read across both
columns. No figures or original experiment records were regenerated.

The portable ZIP is `handoff/ndws_validation_multiseed.zip`. It contains
179,587,521 bytes (171.27 MiB) and 79 members. Extraction verified all
78 manifest-listed files. The archive SHA-256 and detailed inventory
are in
[the handoff receipt](../results/phase5a_handoff_receipt.json).
On Windows, run `Get-FileHash -Algorithm SHA256 <ZIP-path>` before
transfer and compare on receipt. The registry and original artifact
checksums remain separate from the transport checksum.

The 15 best checkpoints total 589,340,967 bytes (562.04 MiB) before
compression. The optional checkpoint bundle would contain only those
weights and their manifest. Keep the 15 last checkpoints separate
for training continuation. If full-precision validation export becomes
necessary, the sum of historical per-run mean validation-stage durations
is 51.81 seconds, a rough reference for one replay per run on the same
laptop. It includes data loading, metric computation and synchronization,
and excludes model construction, checkpoint load and export writing.
It is not a measured float32 regeneration time or an inference benchmark.
