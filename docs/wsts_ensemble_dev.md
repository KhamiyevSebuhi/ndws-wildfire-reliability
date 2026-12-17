# Four frozen WSTS score ensembles

Retain H14.1 for primary ranking comparisons. E4 leads the four ensembles on the 2020 replay, but its paired difference intervals against archive and H14.1 both include zero. E3 provides more distant hits under a global alert limit while trailing archive AP. None merits replacing the reference on this evidence.

## Protocol

Use uncalibrated sigmoid scores and the prior AP-new mask beyond five pixels with no detection at that pixel in the previous four days. Average each model's scores over seeds 42-44 and 45-47 separately. Mix aligned scores within each group. Grid selection maximizes the mean of the two group APs with equal year weights across 2016, 2018, 2022 and 2023 (116 development events). Average the two 2023 cohort metrics within year. 2018 was also used for checkpoint selection. No networks were retrained.

The pair grids test H14.1 shares of 20%, 40%, 50%, 60% and 80%. E3 tests positive multiples of 20% summing to one plus equal thirds. E4 uses different H14.1 shares for (5,15] and over 15 pixels from the set 20%, 50%, 80%, splitting the rest equally. Thus E4 is a restricted distance rule. The archive does not enter the mixtures.

## Development selection

Each tuple gives shares in H14.1, H13.3, H14.4 order. The two tuples refer to the closer and more distant regions. Cross-fit AP selects weights without each year in turn, then averages the excluded-year APs. This assesses selection sensitivity, conditional on existing checkpoints.

| Model | Development AP | Cross-fit AP | Shares | Shares excluding 2018 |
|---|---:|---:|---|---|
| archive | 0.0257633 | - | - | - |
| 14.1 | 0.0199981 | - | - | - |
| 13.3 | 0.0222017 | - | - | - |
| 14.4 | 0.0218970 | - | - | - |
| E1 | 0.0221352 | 0.0216796 | (20.0, 80.0, 0) / (20.0, 80.0, 0) | (40.0, 60.0, 0) / (40.0, 60.0, 0) |
| E2 | 0.0221841 | 0.0216808 | (20.0, 0, 80.0) / (20.0, 0, 80.0) | (50.0, 0, 50.0) / (50.0, 0, 50.0) |
| E3 | 0.0222784 | 0.0220751 | (20.0, 20.0, 60.0) / (20.0, 20.0, 60.0) | (20.0, 60.0, 20.0) / (20.0, 60.0, 20.0) |
| E4 | 0.0221924 | 0.0217159 | (20.0, 40.0, 40.0) / (50.0, 25.0, 25.0) | (50.0, 25.0, 25.0) / (20.0, 40.0, 40.0) |

All four selections changed only when excluding 2018. E4 reversed the two regimes. Equal year weighting still gives large AP differences more influence. This is evidence of sensitivity, not proof of network overfitting.

## Previously examined 2020 events

The 105 events with usable windows gave 626 windows and 19,314 eligible positives. Model results on this sample were known before proposing these combinations. No weights were chosen using it. The 95,177 alerts cover the highest-scoring 1% of eligible pixels. Far hits beyond 15 pixels share that budget. Fixed far hits match the archive's number of distant alerts within each group.

| Model | A AP | B AP | Mean AP | Hits | Far hits | Fixed far hits | Far AP | AP excluding largest positive event |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| archive | 0.0306620 | 0.0291625 | 0.0299122 | 4385.5 | 20.5 | 20.5 | 0.0035761 | 0.0316976 |
| 14.1 | 0.0312464 | 0.0316067 | 0.0314266 | 4691.5 | 2.5 | 13.5 | 0.0034923 | 0.0336385 |
| 13.3 | 0.0290854 | 0.0276173 | 0.0283514 | 4282.0 | 60.0 | 38.0 | 0.0026386 | 0.0307628 |
| 14.4 | 0.0284648 | 0.0280910 | 0.0282779 | 4282.5 | 59.5 | 38.5 | 0.0028449 | 0.0306604 |
| E1 | 0.0301692 | 0.0290429 | 0.0296061 | 4427.5 | 38.5 | 34.0 | 0.0028211 | 0.0320382 |
| E2 | 0.0296255 | 0.0295999 | 0.0296127 | 4428.5 | 39.5 | 34.5 | 0.0029980 | 0.0320426 |
| E3 | 0.0298477 | 0.0296253 | 0.0297365 | 4453.0 | 41.0 | 35.5 | 0.0029797 | 0.0321739 |
| E4 | 0.0306361 | 0.0299581 | 0.0302971 | 4502.0 | 18.0 | 26.0 | 0.0031965 | 0.0326426 |

## Paired 95% AP difference intervals

Ensemble minus control over 2,000 paired whole-event resamples. These intervals condition on the selected weights and checkpoints and do not adjust for multiple comparisons.

| Trial | Archive | H14.1 | H13.3 | H14.4 |
|---|---|---|---|---|
| E1 | -0.0027794 to +0.0022864 | -0.0033588 to -0.0001776 | +0.0007623 to +0.0018204 | +0.0002809 to +0.0026955 |
| E2 | -0.0033871 to +0.0025106 | -0.0032570 to -0.0003778 | -0.0000608 to +0.0025180 | +0.0008643 to +0.0018733 |
| E3 | -0.0030482 to +0.0026004 | -0.0030980 to -0.0002314 | +0.0002955 to +0.0024375 | +0.0009190 to +0.0021389 |
| E4 | -0.0022539 to +0.0029852 | -0.0023879 to +0.0001942 | +0.0009484 to +0.0029181 | +0.0012233 to +0.0029446 |

Reproduce using python -m docs.wsts_ensemble_cache, python -m docs.wsts_ensemble_select and python -m docs.wsts_ensemble_eval in order. [Development grid](../runs/wsts_ensemble_dev/development.json), [locked weights](../runs/wsts_ensemble_dev/weights.json), [replay](../runs/wsts_ensemble_dev/replay.json).
