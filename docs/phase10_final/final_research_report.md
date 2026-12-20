# Next-day wildfire spread | Final research report

17 December 2026 · Ferid · Local validation study · Phases 0–10

**PROMISING BUT INCONCLUSIVE.** Expanded mask pretraining improved U-Net AP and new-fire AP on every one of six paired seeds versus equal-update NDWS training. Only the primary three passed the full magnitude criterion. Expanding the earlier pool produced a smaller incremental gain. There is no consistent evidence for replacing Sanan’s Standard U-Net with an independently developed architecture.

**Team decision.** Keep the frozen evaluation protocol and historical U-Net reference. For the paper, report the paired transfer result and the separate exploratory four-model ensemble. The latter attained .33290 AP, .28835 new AP and 30.43% recall at 1%. All three aspirations (.340, .290, 34%) remain unmet. The best combination almost doubles the trio’s GPU latency and has no independent confirmation. The existing team evaluation remains separate.

[Audit](dataset_audit.md) · [Design](preregistration.md) · [Sebuhi’s comparison and equal updates](segformer_comparison.md) · [Transfer](transfer_results.md) · [Reliability](reliability_analysis.md) · [Ensembles and efficiency](ensemble_efficiency.md) · [Reproduction](reproduction_commands.md) · [Closure](TRAINING_COMPLETE.md)

## What changed

The verified supplement contains 17,973 mask pairs, including the original 7,532 exactly once as a prefix. One metadata expectation differed, with 661 distinct dates versus 738 expected. Retaining the supplied multiplicities produces 32,952 training tiles. Over half lack measured environmental channels. Selected SegFormer AP improved by .00296 versus the earlier mix but fell .00472 below NDWS. New-fire AP declined against both. The expanded model exhibited a larger AP drop when environmental channels were removed, which weakens the simple hypothesis that more neutral rows would erase environmental dependence.

Transferring from mask pairs before NDWS yielded a clearer signal. The registered U-Net comparison eliminated initialization, optimizer budget and fine-tuning batch differences. Against T0 the mean primary AP gain was .01410, with new AP +.01675 and recall +.475 percentage points. The additional three seeds gained .00750 AP. The six-seed paired mean gain was .01080 (sample SD .00583). Against previous transfer, the corresponding pooled gain was .00370. The shorter control beat T2 twice in three pairs. Extra diversity alone cannot explain the findings. Expanded A1 transfer missed its extension criteria. The most serious reliability gap was zero T2 recall among 4,725 distant outer positives at a global 1% budget on the 625-tile assessment.

## Comparison across the project

AP is non-interpolated pixel average precision over 7,500,385 valid targets on the 1,877 reused validation tiles. There are 102,594 positives. New AP uses only previously known zero. Recall uses the top floor(1% × valid pixels), fractionally sharing ties. F1 uses .5 without refitting. Values are means of separate models except the last two ensembles. Rows represent different questions. H denotes the historical selected checkpoint policy. P1 retains all original training rows, P2 uses 14,555 unique exact pairs. P7 comparisons here use 6,552-step terminal BCE3. P8 long uses 9,828-step terminal EMA and short uses 6,552-step raw weights. Primary triples use 42–44. Single rows here use 42.

|Family and protocol|n|AP|New AP|Recall 1%|F1|
|---|---:|---:|---:|---:|---:|
|H Standard U-Net, focal|3|.31232|.26285|29.09%|.17129|
|H ResNet18 U-Net scratch|3|.29821|.25008|28.54%|.17084|
|H ResNet18 ImageNet full|3|.28844|.24408|28.27%|.14387|
|H ResNet18 ImageNet frozen|3|.28695|.24054|28.14%|.14497|
|H SegFormer-B0 scratch|3|.24078|.19357|24.66%|.03450|
|H SegFormer-B0 ImageNet A1|3|.26283|.22235|26.12%|.07394|
|H independent CNN–Transformer|1|.29146|.23962|28.94%|.14879|
|H U-Net BCE3 loss study|1|.31674|.26880|29.55%|.34480|
|P7 P1 U-Net|3|.28833|.23738|27.91%|.34205|
|P7 P1 Density Projection|3|.29634|.24294|28.20%|.33885|
|P7 P1 Direct Features|3|.30665|.25799|28.75%|.34691|
|P7 P2 U-Net|3|.30556|.25809|28.51%|.34980|
|P7 P2 Density Projection|3|.31202|.26418|29.21%|.35429|
|P7 P2 Direct Features|3|.29911|.25121|28.09%|.35103|
|P8 P1 U-Net short|3|.30400|.25461|29.08%|.35449|
|P8 P1 U-Net long|3|.28613|.23574|28.09%|.33521|
|P8 P1 Persistence–Expansion|3|.28116|.23381|28.20%|.33222|
|P8 P1 EMS|3|.28391|.23182|28.29%|.33376|
|P8 P2 U-Net long|3|.29897|.24987|29.08%|.34477|
|P8 P2 EMS|3|.29197|.24050|28.52%|.34127|
|P9 A1 earlier mixed selected|1|.26170|.22267|25.66%|.01536|
|P10 A1 expanded mixed selected|1|.26466|.22062|26.27%|.09208|
|P9 A1 earlier transfer terminal|3|.22490|.17849|24.44%|.12702|
|P10 A1 expanded transfer terminal|1|.23369|.18478|25.26%|.11844|
|P9 T0 matched U-Net terminal|3|.29660|.24648|28.53%|.34655|
|P9 T1 earlier transfer terminal|3|.30764|.25855|28.79%|.34618|
|P10 T2 expanded transfer terminal|3|.31070|.26324|29.01%|.35171|
|P9 T3 shorter terminal|3|.30378|.25344|28.35%|.35007|
|Historical heterogeneous trio|3 members|.32934|.28369|30.33%|.34234|
|Trio plus expanded A1|4 members|.33290|.28835|30.43%|.32325|

## Which improvements survived scrutiny?

* Matched terminal means favored Density Projection by .00802 AP on P1 and .00646 on P2. Both won two pairs, below the Phase 7 magnitude rule. P2 also exceeded historical U-Net on new AP, recall and F1 across different recipes. Direct Features beat matched P1 U-Net in all three pairs (+.01832 mean), heavily influenced by the weak control at seed 43. This post-selection ablation reversed on P2 (−.00645). The retrospective P2 selection comparison also reverses the projection advantage. Thus numerical wins exist, with no stable independent architecture win.
* P1 EMS and Persistence–Expansion narrowly exceeded their matched long U-Net’s recall. P2 EMS gained small-tile AP (.39254 vs .38782) and persistence AP (.47788 vs .47397), while losing overall and new AP. The hybrid and original ResNet and SegFormer families did not lead historical U-Net on the main ranking metrics.
* U-Net loss and transfer experiments improve metrics without inventing a new backbone. Seed-42 BCE3 exceeded historical seed-42 focal on AP, new AP, recall and F1. Unweighted BCE reached 29.92% recall and weighted focal reached .35543 F1. T1 and T2 beat T0 on mean AP and new AP. T2 primary new AP slightly exceeds historical focal under different policies. Threshold results are sensitive to scale.
* The [Phase 7 evidence](../phase7_feature_ablation/final_research_report.md) also records 424 excess rows carrying 11.15% of training positives, and 540 validation rows sharing terrain grids with training. Event independence, location identity and chronological leakage cannot be inferred. The [Phase 8 refits](../phase8_multistream/final_research_report.md) reversed internal EMS rankings. [Phase 9](../phase9_firecomp/final_research_report.md) showed source order and exposure matter. Repeated use of validation, small seed counts, dependent tiles and source differences preclude independent confirmation.

## Leaders by checkpoint policy

|Question|Result|
|---|---|
|Replicated AP under original reporting policies|Historical focal U-Net .31232 ± .00263|
|Best single primary endpoint|P7 P2 U-Net seed 43, AP .32033, new AP .27429 and highest fixed F1 .36589|
|Replicated new AP and recall|P7 P2 Density Projection .26418 and 29.21%|
|Replicated fixed F1|P8 short raw U-Net .35449|
|Highest individual primary recall|Historical unweighted BCE U-Net 42, 29.92%|
|Retrospective best validation checkpoints only|P7 P2 U-Net mean AP .32301, seed 44 AP .32656 and new AP .28067. P2 density seed 42 recall 30.06%|
|Ensemble ranking, spread and recall|Trio plus expanded A1, .33290 / .28835 / 30.43%|
|Ensemble fixed F1|P2 Density + T2 .36415|
|Speed and memory|U-Net GPU, SegFormer-B0 CPU and GPU allocation. See matched [timings](ensemble_efficiency.md).|

The retrospective P2 U-Net mean is the highest exploratory replicated AP. Its terminal mean was .30556. Retrospective selection was outside the registered Phase 7 endpoint and cannot replace it. The ensemble reached the best AP, new AP and alert recall including these diagnostics.

## Counting and evidence

[Training inventory](../../results/phase10_final/inventory.csv) counts 25 historical, 44 Phase 7, 51 Phase 8, 27 Phase 9 and 10 Phase 10 completed jobs. Of **157 jobs**, 153 started fresh and four continued existing trajectories (F2, extended and two expanded forks). 37 jobs used internal development and 120 used validation. Resumptions retain one identity. The [167 main endpoint rows](../../results/phase10_final/per_run.csv) add eight dual raw/EMA development evaluations and two mixed selected/final pairs. Updates denote job budget including inherited steps. [29 secondary rows](../../results/phase10_final/secondary_endpoints.csv) add 26 historical checkpoint diagnostics and three original A1 terminal replays. [36 ensemble records](../../results/phase10_final/ensemble_inventory.csv) include repeated checks across phases. Replays, diagnostics, smoke checks, incomplete attempts and continuation consistency checks add no jobs. No supplemental model was started after the conditional A1 decision.

[Group means and SD](../../results/phase10_final/multiseed.csv) · [Secondary policies](../../results/phase10_final/secondary_summary.csv) · [Matched budgets](../../results/phase10_final/matched_steps.csv) · [Paired summaries](../../results/phase10_final/paired_summary.csv) · [Master JSON](../../results/phase10_final/master.json) · [Receipt](../../results/phase10_final/verification_receipt.json) · [Individual contributions](contribution_record.md) · [Presentation](presentation_summary.md) · [Team messages](messages_az.md)
