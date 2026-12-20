# Next-day wildfire segmentation, transfer and validation

**PROMISING BUT INCONCLUSIVE.** Learning from supplemental fire masks improved ranking in six paired U-Net runs. The smaller confirmation effect and a competitive shorter control limit causal conclusions. Sanan’s Standard U-Net remains the reference. No independent architecture established consistent superiority.

This work extends [merged PR #2](https://github.com/KhamiyevSebuhi/ndws-wildfire-reliability/pull/2). The shared trainer, model factory and evaluation contracts are unchanged. The research implementations live under `tools/`. Training is [complete and closed](phase10_final/TRAINING_COMPLETE.md). Official test evaluation lies outside this workstream and requires separate team approval.

## Questions and evidence

| Question | What the comparison established | Review |
|---|---|---|
| Do repeated training tiles change the comparison? | The 14,979 original rows contain 14,555 distinct input–target pairs. The 424 excess copies contribute 73,405 positive pixels. P1 keeps all rows. P2 retains the first index per exact pair with original normalization for the main comparison. | [Audit](phase7_feature_ablation/dataset_duplication_analysis.md), [sampling and normalization](phase7_feature_ablation/duplicate_protocol_design.md), [figure](../report/figures/phase7_feature_ablation/duplication.pdf) |
| Do higher resolution and neighborhood features help? | ResNet sampling, Density Projection, Direct Features and scheduler controls revealed sensitivity to seed, optimization and duplicate policy. Direct Features improved the P1 mean but reversed on P2. | [Architecture audit](phase7_feature_ablation/architecture_hypotheses.md), [models](../tools/phase7_feature_ablation/models.py), [direct control](../tools/phase7_feature_ablation/direct.py), [report](phase7_feature_ablation/final_research_report.md) |
| Does separating persistence and expansion improve generalization? | Environmental multi-stream conditioning improved development AP but lost to matched U-Net after full refitting. The study includes capacity, previous-fire encoding, averaged weights and BatchNorm refresh controls. | [Design](phase8_multistream/architecture_design.md), [ablations](phase8_multistream/ablation_analysis.md), [recovery](phase9_firecomp/recovery.md), [report](phase8_multistream/final_research_report.md) |
| Does mask supervision transfer? | Earlier training mixed 7,532 FireComp pairs with NDWS for 22,511 rows. Staged pretraining and fine-tuning showed a more consistent U-Net benefit than mixing. | [Earlier transfer](phase9_firecomp/final_research_report.md), [source sensitivity](phase9_firecomp/source_domain_analysis.md), [spatial failures](phase9_firecomp/spatial_failure_analysis.md) |
| Does expanding the supplement help further? | The 17,973 pairs include the earlier 7,532 and 10,441 additions. The verified archive spans 661 distinct dates and contains 42 excess repeated aggregated mask pairs. Only the previous-fire mask is measured. Eleven environmental channels are neutral after normalization. | [Package audit](phase10_final/dataset_audit.md), [matched updates](phase10_final/segformer_comparison.md), [paired transfer](phase10_final/transfer_results.md), [final report](phase10_final/final_research_report.md) |

## How to read the numbers

These are development results on **1,877 reused NDWS validation tiles**. AP denotes pixel average precision over valid targets. New-fire AP requires a known clear previous pixel. Recall at 1% uses a pooled alert budget. Invalid targets are excluded. Checkpoint selection and training protocols differ across rows.

| Model and policy | AP | New-fire AP |
|---|---:|---:|
| Historical focal U-Net, mean of three AP-selected checkpoints | 0.31232 | 0.26285 |
| Density Projection, P2 mean of three terminal checkpoints | 0.31202 | 0.26418 |
| SegFormer-B0 A1, expanded mixture, seed 42, AP-selected | 0.26466 | 0.22062 |
| Historical U-Net three-seed ensemble | 0.32384 | 0.27482 |
| Historical heterogeneous trio | 0.32934 | 0.28369 |
| Exploratory trio plus expanded A1 | **0.33290** | **0.28835** |

The 32,952-row A1 run reached 0.09208 F1 at 0.5 and 26.27% recall at 1%. Its selected AP trailed original NDWS despite extra updates. [Separate terminal and selected results](../results/phase10_final/comparison.csv) show why the policy matters. The strongest [retrospective single checkpoint](../results/phase10_final/secondary_endpoints.csv), P2 U-Net seed 44 at 0.32656 AP, was outside the registered terminal comparison.

**Paired transfer.** Identical initialization within each seed, 6,552 AdamW updates and the same final 4,368 NDWS batches isolate a change in the first 2,184 batches. Expanded transfer improved AP and new-fire AP on all six seeds. Mean AP rose from 0.29866 to 0.30946 (+0.01080), with +0.01218 new-fire AP. The primary gain (+0.01410) fell to +0.00750 on the three additional seeds, below the 0.010 criterion. The gain against earlier transfer was +0.00370 pooled. The shorter NDWS-only control won two of three primary AP pairs. Exposure, source diversity and repetition remain competing explanations. [Paired data](../results/phase10_final/paired.csv) · [Figure](../report/figures/phase10_final/transfer.pdf)

**Ensembles and reliability.** The historical trio combines the seed-42 focal U-Net, P2 Density Projection and P1 Direct Features. Equal averaging with expanded A1 yielded 30.43% recall at 1%, increasing batch-one GPU latency from 12.49 to 24.81 ms. The fourth member qualified through a validation-based diversity check. Each primary expanded-transfer U-Net missed all 4,725 distant outer positives in the 625-tile assessment subset at this budget. This subset overlaps validation. [Inference cost](phase10_final/ensemble_efficiency.md) · [Spatial definitions](phase10_final/reliability_analysis.md) · [Figures](../report/figures/phase10_final/)

## Reproduce the published comparisons offline

From the repository root, Python 3.10+ with the standard library is enough for the first command. The second uses the project test environment and synthetic inputs.

```sh
python tools/verify_ferid_results.py
python -m pytest -q tests/test_unet_configs.py tests/test_metrics.py tests/test_phase5d_analysis.py
```

The checker recomputes aggregates from versioned tables. It reads no imagery, weights or predictions. The [inventory](../results/phase10_final/inventory.csv) identifies 157 jobs including four continuations. [Primary endpoints](../results/phase10_final/per_run.csv), [secondary policies](../results/phase10_final/secondary_summary.csv) and [ensemble evaluations](../results/phase10_final/ensemble_inventory.csv) count different things. See the [master summary](../results/phase10_final/master.json) and [historical verification receipt](../results/phase10_final/verification_receipt.json).

**Artifact boundaries.** Git includes code, configurations, index manifests, metrics, selected text run logs and publication figures. Original arrays, external supplements, pretrained weights, optimizer states, predictions and private handoff packages are outside Git. The historical reproduction logs preserve exact machine paths, revision guards and campaign limits. They document the original execution environment. They are not portable launch instructions. For a separately authorized independent replication, use the [registered recipe](phase10_final/preregistration.md), [configuration registry](../configs/phase10_final/registry.json), [sampler definitions](../tools/phase10_final/experiments.py) and [source definitions](phase9_firecomp/package_audit.md) in an independent workspace with separately obtained inputs. Exact checkpoint replay requires the local artifacts. The closure guard does not affect the offline checker or model construction. Research tests under `tools/` skip missing private fixtures in a clean checkout.

## Attribution and paper assembly

- **Sebuhi** supplied the original data infrastructure, preprocessing, shared loader and metrics, classical baselines, FireComp preparation and launchers.
- **Sanan** supplied Standard U-Net, the shared trainer, U-Net loss and architecture experiments and spread-aware variants.
- **Ferid** integrated SegFormer-B0 and ResNet18 U-Net, implemented the hybrid, and investigated architecture, optimization, duplicate sensitivity, transfer, controlled comparisons, ensembles, efficiency and reproducibility. [Earlier record](phase6a_ferid_contributions.md) · [Updated contributions](phase10_final/contribution_record.md)
- **Yaqub** developed the reliability, calibration, threshold and spatial assessment methodology used to interpret failures.

Source credit and usage terms remain with [Huot et al. and NDWS](https://arxiv.org/abs/2112.02447), [the NDWS dataset](https://www.kaggle.com/datasets/fantineh/next-day-wildfire-spread), [FireComp](https://github.com/justuskarlsson/FireComp), [NVIDIA MiT-B0](https://huggingface.co/nvidia/mit-b0), [SegFormer research terms](https://github.com/NVlabs/SegFormer/blob/master/LICENSE) and [torchvision ResNet18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html). FireComp observations were aggregated to the NDWS grid and neutral-filled. See the [source review](phase7_feature_ablation/literature_review.md) and [attribution audit](phase9_firecomp/package_audit.md).

For IEEE assembly use the final [methods](phase10_final/ieee_methods.tex), [results](phase10_final/ieee_results.tex), [discussion](phase10_final/ieee_discussion.tex) and [limitations](phase10_final/ieee_limitations.tex). The earlier fragments cover overlapping studies. Select relevant sections once. Retain the original references in [the team bibliography](../report/references.bib) and [model references](../report/ferid_references.bib), and credit the FireComp source above. [Presentation summary](phase10_final/presentation_summary.md)
