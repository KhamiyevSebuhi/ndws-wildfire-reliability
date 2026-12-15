**Historical gate record.** Resumption was authorized. See [completed audit](architecture_hypotheses.md) and [final results](final_research_report.md).

# Phase 7A gate report, 15 December 2026

**RESEARCH BLOCKED BY METHODOLOGICAL OR RESOURCE CONSTRAINTS**

The dataset integrity gate stopped the campaign during the forensic audit. No model development, external literature review, replay, formal tests, training, calibration or benchmarks were conducted. Zero training GPU-hours. No claim of improved predictive performance. Prior scores remain historical validation estimates.

## Source and preservation

The clean original feat/ferid-performance-improvement and live remote branch both pointed at e2da9f7dec8a3b1c2b4413062f0621b72424bb31. GitHub reported PR #2 merged into main before this work. The separate sibling worktree uses feat/ferid-astra-advanced-research. No remote writes. Both validation ZIPs matched receipt hashes, passed CRC and member counts, and the v2 embedded manifest matched the local one. All 25 sets of run artifacts matched the v2 hashes, including 25 best and 25 last checkpoints. The 481-file snapshot covers 8,431,369,167 bytes with about 167.6 GB free, sufficient for a local copy. A manifest is not a backup. No separate backup was created. All hashes matched again at close.

The original README contains historical aggregate split counts including the sealed split. No official test data or split metadata files were opened. The fingerprint below was reconstructed from the ordered train and validation arrays and stats alone. No disk links or changes to original data.

## Findings

The SHA-256 fingerprint is 22579572b1e1d013130e043df4fd092a015955307b317da7f580a6345b64bc9d. Inputs have 12 channels at 64 by 64. The repository masks unknown targets, maps unknown previous fire to zero for standard inputs and uses train-only clipping and scaling. Missing weather uses maximum temperature below 200 K and affects 0.364% of training and 0.359% of validation pixels.

|Split|Rows|Unknown|Negative|Positive|Empty targets|Median positive area|Median 8-connected components|
|---|---:|---:|---:|---:|---:|---:|---:|
|Train|14979|1440911|59254803|658270|1706|17|1|
|Validation|1877|187807|7397791|102594|204|19|2|

The implied training imbalance is 90.02 negatives per positive. Validation prevalence is 1.368%. The converter checks cross-split exact sample overlap. That check misses within-training multiplicity. All 14,979 processed training rows matched decoded raw train TFRecords in order across 12 inputs and the target. SHA-256 over their concatenated float32 grids identified 14,555 distinct rows. There are 316 pairs, 17 triples, 22 quadruples and one group of nine. No conflicting targets. The 424 excess copies (2.83% of rows) contain 73,405 positives (11.15% of positives). Counting one per group changes pooled valid prevalence from 1.099% to 1.005%. This is a descriptive sensitivity calculation only. The source export may intentionally weight repeated observations. Neither intent nor an appropriate correction can be recovered from the arrays alone.

No exact full-input train/validation matches or repeated validation inputs. Of 1,409 distinct validation elevation grids, 218 also occur in training, covering 540 validation tiles. Within exactly matching elevation grids, compare the full previous mask and opposite split target including unknowns, requiring at least one positive. All affected validation indices also have a match with equal population grid.

|Target to previous mask|Pairs|Pairs after collapsing exact training repeats|Distinct validation tiles|Positive pixels per matching mask|
|---|---:|---:|---:|---:|
|Validation to train|329|318|15|1 to 6|
|Train to validation|722|717|40|1 to 5|

The union is 48 validation tiles. Pair counts exaggerate exposure because a single sparse pattern matches repeatedly. No match reaches ten positives. Geography and repeated detections may explain this without temporal adjacency. A mask match does not demonstrate incident identity, chronology or target leakage. There is no evidence here of official test exposure. Obtain source sampling documentation and footprint/date identifiers before interpreting these as temporal links.

## Preliminary code review

The ordinary U-Net uses four double 3 by 3 convolution blocks with batch normalization, pre-pool skips of width 32 through 256 and a 512-channel 4 by 4 bottleneck. Its optional context and attention modules are separate from the default path. ResNet18 halves resolution in its stem and again at max pooling, reaching 2 by 2, with bilinear final logit interpolation. Freezing layers 1 and 2 also fixes their batch normalization statistics. The hybrid modifies a 16-token skip. SegFormer starts at stride four. Fine skips are a plausible advantage, confounded by optimization and decoder differences. No causal result.

The epoch shuffle uses seed plus epoch minus one, so seed 42 epoch two shares seed 43 epoch one's shuffle. Future matched controls should use independently derived seed and epoch pairs while historical replay retains the original order. The archived AdamW focal protocol uses strict best validation AP. Validation reuse limits inference even with independent shuffles.

## Decision and reproduction

Keep all archived rows intact. Resolve whether the team accepts original multiplicities for historical and matched comparisons and a separately labeled one-per-group sensitivity analysis. Request temporal provenance or explicitly limit conclusions to reused validation with geographic dependence. Keep exact duplicates together in any internal split. No unilateral repartitioning.

From the original checkout in PowerShell, run the following with an empty output location for the overlap rerun. Scripts use the original environment. The verification script assumes the sibling name ndws-astra and a clean original checkout.

```powershell
$env:ASTRA_SOURCE = (Get-Location).Path
$env:PYTHONPATH = $env:ASTRA_SOURCE
.venv-gpu/Scripts/python.exe -B ../ndws-astra/tools/astra_phase7/check_data.py
.venv-gpu/Scripts/python.exe -B ../ndws-astra/tools/astra_phase7/verify.py
$env:ASTRA_OUTPUT = Join-Path $env:TEMP ([guid]::NewGuid().ToString())
.venv-gpu/Scripts/python.exe -B ../ndws-astra/tools/astra_phase7/check_overlap.py
```

Results use zero-based array indices. The CSV preserves every pair. The JSON lists all repeated groups. The first occurrence is used only for the sensitivity counts.

