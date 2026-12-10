# Ferid's individual contribution record

| Contribution | Repository evidence |
|---|---|
| Canonical SegFormer-B0 scratch and 12-channel full-resolution wrapper | `ecdc46a`; `src/models/segformer.py`, `tests/test_segformer.py` |
| Matched ResNet18 U-Net scratch/full/frozen models, channel adaptation, decoder initialization and frozen BN | `64744e1`; `src/models/resnet_unet.py`, `tests/test_resnet_unet.py`, Phase 4 initialization records |
| CUDA verification, benchmarks, and integration into the shared trainer | `64744e1`, `29a99dd`; `requirements-gpu.txt`, `results/phase2_synthetic_gpu.jsonl`, `tests/test_shared_training.py` |
| Real-data preparation, bounded smoke execution, experiment provenance | `0fe33aa`; `src/prepare_data.py` train/validation-only option, `src/smoke_training.py`, `src/experiment.py` |
| Fifteen controlled runs with three seeds and verified validation exports | `352202c`, `601fd09`, `2d4f2c2`; `results/phase4_seed42_comparison.json`, `results/phase4_multiseed_summary.json`, `tools/phase4/` |
| Four loss-screen runs, masked losses, matched-budget validation diagnostics | `d82e0ca`, `fe22dae`; `configs/phase5d/`, `results/phase5d/`, `tests/test_phase5d_analysis.py` |
| Pinned NVIDIA transfer, strict tensor mapping, optimizer groups, and four pretrained SegFormer runs | `f45f5e4`, `299151a`, `6e2e52d`, `fb13352`; `tests/test_phase5f.py`, `tests/test_phase5f_resume.py`, `results/phase5f/`, `results/phase5g/` |
| Independent hybrid design, matched initialization and one hybrid run | `15d7a94`, `2aadebe`; `Stride16Refinement` in `src/models/resnet_unet.py`, `tests/test_phase5h_hybrid.py`, `results/phase5h/` |
| Sentinel-2 body transfer compatibility and provenance audit | `eb36d5c`; `src/models/resnet_transfer.py`, `tests/test_phase5i_transfer.py`, `results/phase5i/status.json`. Official training stayed blocked. |
| Matched seed-42 ResNet differential-LR study | `efe865c`, `9bd0185`; `configs/phase5j/`, `tests/test_phase5j_resnet_lr.py`, `results/phase5j/` |
| Scientific review, efficiency tables, report integration and validation handoff | `7e9e2a7` and Phase 6A materials under `results/phase6a/`, `tools/phase6a/`, and `report/`. |

Senan supplied the standard U-Net and shared trainer that Ferid extended.
Sebuhi supplied the data pipeline, constants, baselines, and shared metrics.
Yaqub owns calibration, threshold selection, failure analysis, and report
assembly. Ferid's record covers the added model and experiment work,
reproducibility, and report contributions described above. It does not
assign credit percentages or claim ownership of teammate components.
