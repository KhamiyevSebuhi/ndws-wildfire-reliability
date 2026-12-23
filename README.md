[![Wildfire — Predicting next-day fire spread](docs/media/wildfire.gif)](https://ndws-wildfire.pages.dev/)

<p align="center">
  <a href="https://ndws-wildfire.pages.dev/"><strong>ndws-wildfire.pages.dev</strong></a>
  &nbsp; · &nbsp; <a href="https://ndws-wildfire.pages.dev/assets/paper.pdf">Research paper</a>
  &nbsp; · &nbsp; <a href="https://ndws-wildfire.pages.dev/assets/slides.pdf">Slides</a>
  &nbsp; · &nbsp; <a href="#reproduce-the-validation-study">Reproduce results</a>
  &nbsp; · &nbsp; <a href="README.az.md">Azərbaycanca</a>
</p>

## Where does the forecast miss fire?

A satellite map tells us where fire is visible today. We use it alongside weather, terrain, vegetation and population data to estimate where fire will be visible **tomorrow**. Each location on a 64 × 64 map receives its own score.

The [Next Day Wildfire Spread (NDWS) dataset](https://arxiv.org/abs/2112.02447) covers the contiguous United States at roughly one kilometre per pixel. Our study asks how the position of a fire within a map affects detection, why this happens and what a model loses and gains when it is trained without that cue. It also asks how a limited number of alerts changes which locations receive attention.

Two maps showed nearly the same number of active fire pixels the next day. At the same cutoff, Proximity U-Net found more than two thirds on the first map and just one in eight on the second.

[![Today's fire, Proximity U-Net scores and next-day observations. The model detected 62 of 90 fire pixels on tile 291 and 11 of 88 on tile 620.](docs/media/explorer.png)](https://ndws-wildfire.pages.dev/#explorer)

*Orange marks observed fire. In the middle column, brighter colors indicate higher scores.* [Explore these maps](https://ndws-wildfire.pages.dev/#explorer) · [Slide 14](https://ndws-wildfire.pages.dev/assets/slides.pdf#page=14)

Look at the upper edge of tile 620. Fire appeared there the next day, but the model concentrated its highest scores near the existing fire. Would it detect the same location more often near the center of a map?

<details>
<summary><strong>Why would a model with 98.63% accuracy miss every fire?</strong></summary>

Only 102,594 of the 7,500,385 observed validation pixels were active the next day. A model that labels every pixel clear gets 98.63% right and catches zero fires.

- **Average precision (AP)** rewards placing actual fire pixels high in the ranking across cutoffs.
- **Precision** asks how many alerts were correct. **Recall** asks how many actual fire pixels received an alert.
- **F1** balances those two rates at a chosen cutoff. On tile 291 the model also raised 35 false alarms, so its F1 was 0.663. On tile 620 it raised 18 false alarms and F1 fell to 0.188.

</details>

## Two models, different strengths

We compared two ways to combine forecasts. **Proximity U-Net** averages three runs of one architecture that explicitly represents distance to fire. The **four-model ensemble** averages predictions from three U-Net variants and a SegFormer.

Both ensembles beat the models of the dataset paper. On its interpolated AUC-PR they reach 0.37 and 0.38, against 0.284 for the best published there. The four-model ensemble has the higher AP, but the 95% interval of the difference includes zero. Proximity U-Net detected **1,422 more distant fire pixels** at the selected cutoffs, with **4,355 more false alarms** in that region.

| Official NDWS test · 1,689 tiles | Proximity U-Net | Four-model ensemble |
|:---|---:|---:|
| Overall average precision | 0.37176 | **0.38207** |
| New-fire AP | 0.28682 | **0.29375** |
| Distant new-fire AP | **0.20513** | 0.19407 |
| Distant recall | **22.96%** | 17.34% |
| Overall precision | 36.14% | 36.93% |
| Overall recall | 50.02% | 50.09% |
| Overall F1 | 0.41959 | 0.42515 |
| Raw score cutoff | 0.40120 | 0.41156 |

### Reading the results

The test set contains **84,331 active fire pixels** among 6,727,699 known next-day observations. The three AP rows answer progressively narrower questions.

- **Overall** includes every location with a known next-day label, including fires that remain active.
- **New fire** ranks only locations observed clear today. Of those, 60,758 showed fire tomorrow. A new detection can reflect spread, a separate ignition or an observation error.
- **Distant new fire** further restricts the ranking to locations more than five pixels from the nearest visible fire in the tile, measured by Euclidean distance. Of 25,328 positives, Proximity U-Net detected **5,815** and the four-model ensemble detected **4,393**.

AP summarizes the ranking across cutoffs. Precision, recall and F1 describe the decisions made at the cutoff in the last row. We kept each model’s cutoff fixed across all regions.

<details>
<summary><strong>How did we separate model selection, calibration and evaluation?</strong></summary>

1. We split the 1,877 validation tiles into 1,252 for model selection and 625 for internal assessment.
2. We excluded 463 selection tiles linked to the assessment set through spatial overlap. On the remaining 789 tiles, we fitted a calibration curve and chose the raw cutoff that maximized overall F1 for each model.
3. We applied those settings unchanged to the official test set. The overlap screen applies to threshold fitting and calibration. Earlier model selection had already used validation data, and earlier benchmarks had used the same test scenes.

To account for overlapping test tiles, we resampled 1,090 groups of linked tiles 10,000 times, keeping the models paired. The 95% interval for the overall F1 difference was **−0.00389 to +0.01446**. It includes zero, so the observed F1 gap gives little evidence of a consistent advantage. This analysis holds the trained models fixed. See [Tables III, V and XVII](https://ndws-wildfire.pages.dev/assets/paper.pdf#page=5) and the [evaluation history](results/ferid_official_test/README.md).

</details>

## The same fire in two windows

![Test tiles 327 and 315 show the same circled pixel moving from the center to the outer area. Proximity recall drops from 44.15% to 12.26% across matched pairs.](docs/media/matched-views.png)

We looked for pairs of tiles in which all 12 input layers match exactly over at least half the map after a shift. This lets us compare the same location on the same day while changing where it appears in the window.

The white circles mark the **same location** in two next-day observations. Orange indicates fire, gray indicates missing observations and the outlined square covers the middle 32 × 32 pixels. Coordinates are zero-based (row, column).

Across **292 pairs**, we compared 2,691 new fire pixels seen in both positions. Proximity U-Net recall fell from **44.15% to 12.26%**. The four-model ensemble fell from **44.70% to 18.21%**. Hiding everything that only one view can see leaves the gap in place. Moving the border away or replacing the zero padding with the nearest cell nearly closes it, even at the same number of alerts. The models therefore use the tile border itself as a cue.

The difference also shows up in individual decisions. The four-model ensemble detected **737** of those pixels only in the central view and **24** only in the outer view. It also raised more false alarms in the central view. [Matched outcomes, Tables VIII–IX](https://ndws-wildfire.pages.dev/assets/paper.pdf#page=7)

**What happens without this cue?** NDWS tiles are mostly centered on tomorrow's fire. We retrained a proximity U-Net and a SegFormer-B0 on random 32 × 32 crops. The gap closed, but average precision on the official tiles fell by 0.11 and 0.07. On randomly shifted tiles the order reversed, with 0.28 for the U-Net trained on crops against 0.14 for the one trained on full tiles. [Paper](report/report.pdf) · [How to rerun these tests](analysis/README.md)

## Which pixels get an alert?

Across the full test set, **both models missed all 7,324 distant new fire pixels outside the central square** at their validation cutoffs. We then changed the decision rule. Suppose a team can review just 2% of all observed pixels. How should it distribute those alerts?

| Four-model ensemble · same 2% capacity | Distant outer detections | Total correct alerts |
|:---|---:|---:|
| Take the highest scores across the whole map | 6 | 45,880 |
| Reserve 10% of alerts for distant outer locations | 587 | 44,086 |

The reserve recovered **581** distant outer detections but displaced about **2,375** correct alerts elsewhere. That left **1,794 fewer correct alerts overall**. Whether to accept this trade-off depends on the cost of missing a fire in each region. The dataset does not establish those costs. [Try the alert budget](https://ndws-wildfire.pages.dev/#budget) · [Table XIX](https://ndws-wildfire.pages.dev/assets/paper.pdf#page=13)

> These counts describe pixels. A fire can span many pixels and appear in overlapping tiles. This historical study does not provide live wildfire warnings.

<details>
<summary><strong>How do calibration, decision thresholds and alert budgets differ?</strong></summary>

| Question | Result on the official test set |
|:---|:---|
| Can we trust a score as a probability? | Calibration reduced Brier error from 0.019772 to 0.009587 for Proximity U-Net and from 0.012267 to 0.009445 for the four-model ensemble. Lower is better. |
| What happens when we lower the cutoff? | Moving the Proximity threshold from 0.5 to 0.40120 raised recall from 12.37% to 50.02%. It added 31,744 correct alerts and 67,642 false alarms. |
| What if capacity is fixed? | Ranking the top 2% uses the same total capacity with or without a reserve. The reserve changes which locations receive alerts. |

For one group of 148,733 test pixels, Proximity U-Net gave a mean raw score of **29.74%**. Only **6.83%** showed fire. Calibration brought the mean estimate to **5.34%** for those same pixels. This reduced the error but left some underestimation.

Calibration preserved every decision when we transformed the cutoff alongside the scores. The recall gain came from choosing a different cutoff. [Paper, Tables XVI–XIX](https://ndws-wildfire.pages.dev/assets/paper.pdf#page=12) · [Reliability lab](https://ndws-wildfire.pages.dev/#reliability)

</details>

## How we built the forecasts

![Two ways to average a forecast. Three Proximity U-Net runs give 0.78909 at the marked pixel. Four different models give 0.74172.](docs/media/ensembles.png)

**Follow one pixel.** On validation tile 1370, the pixel at row 31, column 31 was clear today and active tomorrow. The white circles mark that location. Both ensembles gave it a high score, but they reached it in different ways.

| Model | Inputs and training | Final prediction |
|:---|:---|:---|
| **Proximity U-Net** · `NDWS_v1` | Adds distance to fire as a 13th layer, encoded as `1 / (1 + d)`. Training uses distance-weighted focal loss and an auxiliary count head. | Mean of three single-encoder U-Nets trained with seeds 43, 44 and 45. |
| **Four-model ensemble** · `trio_A1` | Combines standard, density and direct-feature U-Nets with a SegFormer-B0 trained using additional FireComp examples. | Equal-weight mean of four pixel score maps. |

<details>
<summary><strong>What happens inside the U-Net?</strong></summary>

The proximity layer gives a burning pixel a value of 1, a pixel one step away 0.5, and a pixel five steps away about 0.167. If the map has no visible fire, the layer is zero everywhere.

The encoder reduces the 64 × 64 grid to a 4 × 4 bottleneck with 512 channels. The decoder rebuilds the grid, combining coarse context with fine detail from matching encoder layers through skip connections. A 1 × 1 convolution and sigmoid produce one score per pixel.

The four-model ensemble averages scores at the same coordinates. At the circled pixel, its members scored 0.54573, 0.96592, 0.98099 and 0.47424. The mean was **0.74172**. A raw score of 0.74 should not be read as a 74% chance of fire. [Inspect the models](https://ndws-wildfire.pages.dev/#models)

</details>

<details>
<summary><strong>Why one encoder? How did we check for overfitting?</strong></summary>

On 1,252 selection tiles, the single encoder scored 0.28552 new-fire AP versus 0.28505 for two encoders with gated fusion. We kept the simpler design. The small difference gave us little reason to add a second encoder.

**Training objective.** We averaged focal loss over all known targets with focal loss over locations that were clear today. We doubled the weight of distant new positives. A separate training head used the bottleneck features to estimate `log(1 + new fire pixel count)` for the whole tile. Its Smooth L1 loss had weight 0.002. Only the pixel scores enter the forecast.

In a 30-epoch development run with seed 43, training loss kept falling while validation AP on new fire peaked at **0.27290 in epoch 5** and fell to **0.20428 by epoch 30**. Only the training loss included the count term. The released model uses epochs 5, 7 and 3 for seeds 43, 44 and 45 respectively. [Slides 5–6](https://ndws-wildfire.pages.dev/assets/slides.pdf#page=5)

</details>

### Did more training data help?

We paired six U-Net runs by seed and starting weights. The control group trained on NDWS for all 6,552 updates. The transfer group spent its first 2,184 updates on 17,973 additional FireComp mask pairs. Both groups then used identical NDWS batches for the final 4,368 updates. We filled the missing FireComp environmental channels with neutral values.

Test AP improved in **five of six pairs**. The average gain was **0.00512** on test, about half the gain of **0.01080** on validation. The seeds measure variation across training runs on the same scenes. Testing on later seasons and unseen incidents would help establish how well the gain transfers. [Paired results, Table VI](https://ndws-wildfire.pages.dev/assets/paper.pdf#page=6)

[Model guide](docs/models.md) · [Transfer experiments](docs/ferid_research_overview.md) · [FireComp preparation](docs/sebuhi_firecomp_data.md)

## Reproduce the validation study

From the repository root, use a clean Python 3.11 environment. The CPU replay reads [saved maps](analysis/validation.npz) and runs offline after installation. It needs neither training nor a separate dataset download.

```bash
python -m pip install numpy==2.4.6 scipy==1.17.1
python -m analysis.reproduce
```

To verify the **official test paper**, run `python -m analysis.paper` in the same environment. It checks all 19 generated tables against saved records without rerunning inference.

The replay reconstructs the overlap screen, fits thresholds and calibration on **789** tiles, then scores **625** tiles. It checks 1,368 values against [the reference results](results/reliability/comparison.json).

| Expected validation output | Overall AP | Distant AP | Distant recall |
|:---|---:|---:|---:|
| Proximity U-Net | 0.30840 | 0.20585 | 19.76% |
| Four-model ensemble | 0.32364 | 0.22459 | 17.11% |

The ranking on distant AP reverses between validation and test. The replay covers validation only. [Final paper](report/report.pdf) · [Analysis guide](analysis/README.md) · [Build the offline explorer](website/README.md)

<details>
<summary><strong>Dataset, preprocessing and training commands</strong></summary>

The [Next Day Wildfire Spread dataset](https://www.kaggle.com/datasets/fantineh/next-day-wildfire-spread) contains 18,545 pairs of 64 × 64 maps at approximately 1 km resolution. The original split has 14,979 training, 1,877 validation and 1,689 test pairs. Only 1.10% of observed training pixels are positive.

Use a separate environment for model development. Allow about 8 GB for the data. Choose the appropriate PyTorch build for your GPU as described in [requirements.txt](requirements.txt).

```bash
python -m pip install -r requirements.txt
python -m src.download_data
python -m src.prepare_data
python -m pytest -q tests
python -m src.baselines
```

The 19 TFRecord files convert to NumPy arrays without TensorFlow. Preparation writes local notes to `docs/data_notes.md`. Inputs follow [the channel definitions](src/constants.py).

| Index | Layer | Index | Layer |
|---:|---|---:|---|
| 0 | Elevation | 6 | Precipitation |
| 1 | Wind direction | 7 | Drought index |
| 2 | Wind speed | 8 | NDVI |
| 3 | Minimum temperature | 9 | Population density |
| 4 | Maximum temperature | 10 | Energy release component |
| 5 | Specific humidity | 11 | Current fire mask |

We clip continuous inputs at the training 0.1 and 99.9 percentiles and standardize using training statistics. Missing weather values receive the training mean. The target uses 1 for fire, 0 for clear and −1 for unknown. Losses and metrics exclude unknown targets.

For a baseline U-Net, run `python -m src.train --config configs/unet_bce.yaml`. See [experiment configurations](configs/) for other runs. The broader `python -m src.reproduce` pipeline can train multiple models. See the [integration guide](docs/integration.md) for verification steps.

</details>

<details>
<summary><strong>Development checks and figure sources</strong></summary>

- Run `python -m analysis.comparison` for a summary check or `python -m analysis.archived` to regenerate the [earlier calibration bounds](results/reliability/archived/bounds.png).
- Run `python -m src.paper_benchmark` to compare saved validation metrics with [Huot et al., Table II](https://arxiv.org/pdf/2112.02447#page=10). Use `--split test` only with existing test metrics. Differences in splits, features, PR integration and thresholds limit direct comparisons.
- The opening animation comes from [the project film](website/assets/fire.mp4). To rebuild the [charts](docs/media/render_forecast.py), install Pillow and Matplotlib alongside NumPy. After preparing NDWS, run `python docs/media/render_forecast.py --tiles path/to/tiles.js` with a local copy of the [public explorer export](https://ndws-wildfire.pages.dev/assets/tiles.js). The matched-view bars use Table VIII of the test paper.
- For pipeline checks without NDWS, generate random tiles with the commands below and point the loader at `data/processed_fake`. Keep simulated results out of benchmarks.

```bash
python -m src.fake_data --out data/raw_fake --tiles 64
python -m src.prepare_data --raw-dir data/raw_fake --out-dir data/processed_fake --notes data/processed_fake/notes.md
```

</details>

## Team

[Contribution report](contribution_report.pdf)

| Contributor | Focus |
|:---|:---|
| Sanan Hajiyev | U-Net, position tests and retraining |
| Sabuhi Khamiyev | Data preparation and evaluation |
| Farid Samadov | Model experiments and transfer learning |
| Yagub Khalilli | Reliability and error analysis |

**Team paper** · [Position Bias from Fire-Centered Tiles in Next-Day Wildfire Prediction](https://ndws-wildfire.pages.dev/assets/paper.pdf)

**Dataset citation** · F. Huot et al. (2022), [Next Day Wildfire Spread](https://arxiv.org/abs/2112.02447), *IEEE Transactions on Geoscience and Remote Sensing*. Check the [dataset license](https://www.kaggle.com/datasets/fantineh/next-day-wildfire-spread) before reuse.
