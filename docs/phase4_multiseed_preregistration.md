# Phase 4C preregistration

The outcome is official validation average precision. Secondary metrics use
the existing fixed threshold of 0.5. Keep the seed-42 model settings and
dataset unchanged, using fresh initialization for seeds 43 and 44.

## Questions

1. Does standard U-Net achieve higher AP than SegFormer-B0 under the matched protocol?
2. Does ImageNet initialization, including the required 12-channel adaptation,
   improve ResNet18 U-Net AP compared with random initialization?
3. Does freezing early encoder stages preserve AP while reducing training cost?
4. Does 0.5 consistently yield poor recall despite improved ranking over the
   logistic regression with neighbors baseline?

Report signed paired AP differences A−B, D−C, and E−D for each seed. Report
sample standard deviation and individual observations. For H4, report recall
and confusion counts on valid pixels alongside AP. Interpret small differences
against seed variation. Three seeds on the same validation data are descriptive.

## Sequential execution order

| Position | Model | Seed |
|---:|---|---:|
| 1 | A Standard U-Net | 43 |
| 2 | B SegFormer-B0 | 44 |
| 3 | B SegFormer-B0 | 43 |
| 4 | A Standard U-Net | 44 |
| 5 | C ResNet18 U-Net scratch | 43 |
| 6 | D ResNet18 U-Net ImageNet full | 44 |
| 7 | E ResNet18 U-Net ImageNet frozen | 43 |
| 8 | C ResNet18 U-Net scratch | 44 |
| 9 | D ResNet18 U-Net ImageNet full | 43 |
| 10 | E ResNet18 U-Net ImageNet frozen | 44 |

Start the next GPU training job only after the preceding run and its validation
replay finish. Preserve the predefined early stopping rule. Verify any existing
completed run before skipping it. Preserve partial runs on failure and record
the actual outcome. Keep test data, calibration and threshold fitting out of
this phase.
