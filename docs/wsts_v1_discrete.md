# Discrete adaptive V1 graph

Retain the four-neighbor reference. Each bottleneck destination (8 × 8 input pixels) chooses a single cap of 1, 2, 4 or 8 nearest active patches. A linear router uses destination features with a straight-through softmax gradient. Impossible duplicate choices are excluded. No sources gives zero messages. The initial bias favors four. The earlier weighted mixture was a separate experiment.

The original 566 windows, 680 supervised steps, seeds 42–44, dropout, cosine schedule and validation rule match the cached control. No SSL or augmentation. Selected steps were 680/680/510. The effective neighbor count differed from the baseline rule on 40.20%, 4.38% and 3.67% of validation destinations respectively. Only seed 43 used more than four sources (216 of 16,640 destinations).

## Ensemble AP-new beyond five pixels with no previous four-day detection

| Cohort | Control | Discrete | Relative change |
|---|---:|---:|---:|
| Validation 2018 | .069227 | .055050 | −20.48% |
| Additional 2023 | .002592 | .002625 | +1.28% |
| Original 2023 | .018368 | .019906 | +8.38% |
| 2022 | .004430 | .004298 | −3.00% |
| 2016 | .018240 | .018204 | −0.20% |

On the 191 additional 2023 windows the top 1% caught 101 of 877 positives versus 102 for control. The paired 95% event bootstrap interval for the difference in AP was [−.000240, +.000515] over 2,000 draws. These repeatedly used development cohorts do not establish improvement on unseen events.

## Overfitting check

| Step | Mean train BCE | Mean validation BCE | Mean train far AP | Mean validation far AP |
|---|---:|---:|---:|---:|
| 170 | .23800 | .24176 | .04934 | .04614 |
| 340 | .15933 | .15573 | .06542 | .07394 |
| 510 | .14275 | .14341 | .06853 | .05513 |
| 680 | .13913 | .13963 | .07062 | .05470 |

The seed-averaged far AP curves diverged after step 340 even as weighted validation BCE improved. This is a warning for the target subset. The variation across seeds and small validation cohort limit causal conclusions. Stepwise means differ from AP of averaged predictions.

Run python -m docs.wsts_v1_discrete with the existing V1 caches and control checkpoints. [Model](../src/models/discrete_graph.py) · [Training](../runs/wsts_v1_discrete/training.json) · [Evaluation](../runs/wsts_v1_discrete/evaluation.json)
