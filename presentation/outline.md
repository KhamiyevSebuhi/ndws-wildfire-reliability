# Slides outline (15 min, Səbuhi assembles, everyone presents their part)

Build on day 8–9 once the results are final. Each slide: one message, one figure.

| # | Slide | Speaker | Figure / content | Time |
|---|---|---|---|---|
| 1 | Title, team, research question | Səbuhi | — | 0:30 |
| 2 | Why it matters: daily decisions, cost of a missed fire front | Səbuhi | wildfire photo or map (cite the source) | 1:00 |
| 3 | Data: 12 channels → tomorrow's fire mask, no labeling needed | Səbuhi | `eda_samples.png` | 1:30 |
| 4 | The hard part: ~1% fire, so accuracy is misleading; unknown pixels masked | Səbuhi | `eda_class_balance.png` | 1:00 |
| 5 | Why persistence is strong | Səbuhi | `eda_fire_dynamics.png` + baseline table | 1:00 |
| 6 | U-Net + losses (BCE / Dice / Focal) | Sənan | architecture sketch, loss table | 1:30 |
| 7 | Main results vs. baselines (mean ± std, 3 seeds) | Sənan | results table | 1:00 |
| 8 | Ablation: what the model relies on | Sənan | ablation bar chart | 1:00 |
| 9 | Second model family (SegFormer / Attention U-Net, pretrained ResNet U-Net) | Fərid | fair-comparison table | 1:30 |
| 10 | Calibration: can we trust "70%"? | Yaqub | reliability diagram | 1:00 |
| 11 | Threshold trade-off: recall vs. precision | Yaqub | F1 / recall vs. threshold | 1:00 |
| 12 | Where it fails (wind, terrain, vegetation) + worst cases | Yaqub | group table + gallery | 1:30 |
| 13 | Limitations and takeaways | Fərid | 3 bullets | 0:45 |
| 14 | Reproducibility: one command, test set used once | Səbuhi | repo tree + command | 0:15 |

Export to `presentation/presentation.pdf`.
