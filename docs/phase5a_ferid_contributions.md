# Ferid contribution evidence

This record attributes the following work to the Ferid feature branch.
Senan owns the original shared U-Net and trainer work in the merged
`feat/sanan-unet` history. Ferid integrated additional model choices,
verification, profiling, and experiment provenance into that framework.
The dataset and baseline work are shared project foundations. No team
contribution percentages are asserted.

| Work | Evidence |
|---|---|
| SegFormer-B0 implementation | `src/models/segformer.py`, `tests/test_segformer.py`, commit `ecdc46a`. |
| ResNet18 U-Net and ImageNet physical-channel adaptation | `src/models/resnet_unet.py`, `tests/test_resnet_unet.py`, commit `64744e1`. |
| Controlled decoder initialization and shared trainer integration | `src/train.py`, `tests/test_shared_training.py`, commit `29a99dd`. Control U-Net and original train/loss design come from Senan's branch, merged in `99d1757`. |
| Partial encoder freezing and frozen BatchNorm audit | ResNet wrapper and `tools/phase4/verify_run.py`; frozen-state receipts verify `layer1` and `layer2` parameters and buffers and trainable-only optimizer state. |
| CUDA setup and GPU benchmarks | `requirements-gpu.txt`, `src/benchmark_models.py`, `results/phase2_synthetic_gpu.jsonl` and `src/benchmark_shared_training.py`; commits `64744e1`, `29a99dd`. |
| Real-data acquisition, train/validation isolation and smoke test | Downloader, converter and `src/smoke_training.py`; commit `0fe33aa`; smoke run provenance and the Phase 4 runbook in `docs/models.md`. |
| Five seed-42 controlled experiments | Verified run receipts and `results/phase4_seed42_comparison.json`; commits `352202c`, `54db202`, `601fd09`. |
| Ten additional replication runs and experiment tools | Preregistration, `tools/phase4/replicate.py`, initialization and sampler checks, 15-run comparison and figures; commits `db36d52`, `2d4f2c2`. |
| Computational efficiency, interpretation and research handoff | Phase 4 comparisons and the Phase 5A modular IEEE fragments, regenerated tables, portable bundle receipt and final-test readiness checklist. |

SegFormer, ResNet and integrated training tests use synthetic or
validation-safe inputs as documented. The smoke and official run
artifacts distinguish bounded diagnostics from completed experiments.
No teammate calibration, threshold, or failure-analysis result is
attributed here.
