# H6 event-balanced and hybrid sampling

Retain the original fixed-band model. Both alternatives improved 2018 validation but failed the grouped transfer checks. H6 changes sampling only, with no extra parameters.

## Design

[Training](wsts_h6.py) uses the 566 windows from 95 incidents, batch 8, 680 updates, dropout .15, the same cosine schedule and four validation checks. Select maximum primary AP within 5% of minimum validation weighted BCE. Use seeds 42–44 and 45–47 and separate event folds (seed 48). Reuse the unaveraged standard runs from [H5](wsts_h5.md) as the matched recipe and report the earlier archive separately. Both controls reproduced previous AP values. Same nominal seeds do not ensure identical trajectories.

For window i in event e, probability is (1−f)/N + f/(E n_e), with N windows, E training events and n_e windows for e. Event uses f=1 and hybrid f=.5. Compute probabilities inside each training fold. Randomized systematic rounding per epoch limits repeated draws, then shuffle and drop the incomplete final batch. The mixture is in expectation. The audit counts only consumed windows. Across seeds, the average coefficient of variation of event draws fell from .461 standard to .059 event and .232 hybrid. Each new run saw every training window and used 5440 draws. Standard exposure was reconstructed from the original seeded loader.

## AP-new on eligible pixels beyond five pixels with no detection there in the prior four days

Each pair is a three-seed mean prediction evaluated on a previously examined cohort.

| Cohort | Archive | Standard rerun | Event | Hybrid |
|---|---:|---:|---:|---:|
| 2023_remaining | 0.002774 / 0.002593 | 0.002434 / 0.002358 | 0.002009 / 0.001966 | 0.002230 / 0.002614 |
| validation | 0.071421 / 0.067578 | 0.074900 / 0.060720 | 0.091678 / 0.085396 | 0.080707 / 0.101578 |
| 2023_original | 0.022265 / 0.017977 | 0.019126 / 0.019255 | 0.015901 / 0.015464 | 0.011794 / 0.014315 |
| 2022 | 0.003918 / 0.003944 | 0.004100 / 0.003766 | 0.004210 / 0.004526 | 0.004586 / 0.003821 |
| 2016 | 0.018481 / 0.017960 | 0.018263 / 0.017344 | 0.019244 / 0.017416 | 0.018178 / 0.017439 |

Additional 2023 has 191 windows, 877 positives and 29,975 alerts. Hits were 113/124 archived, 100/116 standard, 106/89 event and 104/117 hybrid. Hits beyond 15 pixels out of 389 were 4/5, 2/6, 1/1 and 1/2 respectively. Paired 2,000 event bootstrap 95% intervals for AP versus standard included zero except for event in the second group, where the interval was [-.000784, -.000056]. Repeated comparisons limit inference.

## Held events

| Method | Fold 1 | Fold 2 | Fold 3 | Equal mean | Pooled | Global top 1% hits | Of which >15 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Archive | .033582 | .093665 | .014902 | .047383 | .032599 | 3466 | 177 |
| Standard | .036260 | .094874 | .011979 | .047704 | .029819 | 3492 | 196 |
| Event | .026530 | .086357 | .013656 | .042181 | .027722 | 3261 | 111 |
| Hybrid | .027174 | .069784 | .012903 | .036620 | .023317 | 3194 | 286 |

The hybrid allocated 13,365 distant alerts versus 11,876 standard. A separate diagnostic fixes the distant budget to the archived 9,549. Hits were 177 archive, 155 standard, 195 event and 226 hybrid. Hybrid positives came from only three events, improving over standard in two and declining in three. Pooled scores compare predictions from different models. Removing the largest positive event still leaves both alternatives behind standard on primary AP. Terminal event pooled AP .033681 exceeded terminal standard .031446, but terminal equal fold mean .045806 stayed below standard .046085. Do not switch checkpoint policy after observing results.

## Overfitting and transfer

Increases in train AP with decreasing validation AP, or decreases in train BCE with increasing validation BCE between the last two checks, occurred on 4/6 standard, 3/6 event and 2/6 hybrid seeds. All three methods flagged two of three folds. Event seed 42 diverged on both measures. Seed 47 lost .00822 event and .00867 hybrid validation AP while training AP rose. Selected mean individual validation AP was .064257 standard, .082858 event and .084391 hybrid. Fewer late warnings do not establish stronger generalization. Both alternatives lost on original 2023 in both groups. Carry forward the fixed-budget diagnostic.

Run python -m docs.wsts_h6 then python -m docs.wsts_h6_eval and python -m docs.wsts_h6_audit with saved controls. [Training](../runs/wsts_h6/training.json), [audit](../runs/wsts_h6/audit.json), [folds](../runs/wsts_h6/cv.json), [first group](../runs/wsts_h6/evaluation_0.json), [replication](../runs/wsts_h6/evaluation_1.json).
