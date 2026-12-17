# V1 training expansion on WildfireSpreadTS

Keep the three-seed control. The 668-window model won validation. The 798-window model improved the additional 2023 cohort, but both expansions lost on the other three development cohorts.

## Design

The original [WSTS archive](https://zenodo.org/records/8006177) yielded 68 eligible 2019 and 145 eligible 2021 events with a contiguous fortnight. After excluding 48 source events per year, a fixed shuffle (2026) added ten per year twice, cumulatively. Of 96, 116 and 136 source events, respectively 95, 113 and 132 contributed windows. No validation or evaluation years entered training.

The control reused saved V1 checkpoints. All variants used seeds 42–44, batch 8, 680 updates per seed, cosine AdamW, 15% bottleneck dropout and no augmentation. More training windows therefore mean fewer passes per window. Validation every 170 steps used patience two on weighted BCE. The highest far AP within 5% of minimum validation BCE selected each checkpoint. All runs reached 680. Selected steps for the two expansions were (680,510,680) and (680,510,510). Scores average three prediction maps before ranking.

## AP-new beyond five pixels with no detection at that pixel in the preceding four days

| Cohort | 566 windows | 668 | 798 |
|---|---:|---:|---:|
| Validation 2018 | .069227 | .085937 | .072231 |
| Additional 2023, 191 windows | .002592 | .002853 | .003195 |
| Original 2023 | .018368 | .012991 | .014917 |
| 2022 | .004430 | .003679 | .003237 |
| 2016 | .018240 | .017808 | .017788 |

On the additional 2023 cohort the top 1% caught 102, 121 and 143 of 877 positives (11.63%, 13.80%, 16.31% recall). Precision was only 0.34%, 0.40%, 0.48%. All-new AP was .20785, .21074, .21500. Paired 95% percentile intervals for far AP differences versus control from 2,000 event bootstrap draws were [−.000076, +.000563] and [+.000148, +.001189]. These intervals condition on the fitted ensembles and this repeatedly examined cohort. They exclude seed uncertainty and multiple-comparison adjustments. Two of three individual seeds improved for 798 windows.

Mean selected train / validation weighted BCE was .14054 / .13989, .14167 / .14465 and .14314 / .14642. The expanded models have small positive gaps and worse validation loss. This alone cannot establish overfitting across years. Replicate with event-grouped validation before changing defaults. The separate additional 2022 holdout remains unused here.

## Reproduce

With the existing WSTS caches and regularization checkpoints, run the first command with archive dependencies including rasterio, then the second in the CUDA training environment.

```sh
python -m docs.wsts_v1_fetch_expansion
python -m docs.wsts_v1_expansion
```

[Training records](../runs/wsts_v1_expansion/training.json) · [Evaluation](../runs/wsts_v1_expansion/evaluation.json)
