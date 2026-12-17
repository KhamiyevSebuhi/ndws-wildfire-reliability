# Predicting Next-Day Active Fire from Satellite Observations

**English** · [Azərbaycanca](sanan_report.az.md)

**Sənan · Team 7 · Deep Learning final project**

Individual research report · 18 December 2026 · NDWS Sanan v1

[Model and verification guide](../models/NDWS_Sanan_v1/README.md) · [Reference metrics](../models/NDWS_Sanan_v1/expected.json) · [Training histories](../models/NDWS_Sanan_v1/comparison.json) · [Experiment catalog](sanan_catalog.md)

## Abstract

I investigated whether a model that recognizes today's fire boundary can also identify locations where a satellite will detect fire tomorrow, well beyond that boundary. In the Next Day Wildfire Spread (NDWS) validation set, 41,142 of 83,088 newly active pixels were more than five pixels from the nearest current detection. This observation led me to evaluate distant detections separately throughout the project.

I compared loss functions, spatial features, attention, graph models, daily fire histories and additional training data. The final NDWS model averages the predictions of three U-Nets. On 625 validation tiles reserved for comparison, it achieved **0.30840 average precision (AP)** across all valid pixels, **0.26402 AP** on newly active pixels and **0.20585 AP** on distant new detections. A dual encoder scored higher overall on those tiles. Its difference from the baseline on distant detections was small and uncertain. I retained the baseline under the selection rule established before the comparison. The 625 tiles had already been used in development, which limits what these results establish about new fire events.

**Keywords** · semantic segmentation, U-Net, NDWS, WildfireSpreadTS, active fire detection, class imbalance, reliability

## I. Research question and individual contribution

I designed, trained and evaluated the models, developed the experimental hypotheses and compared their prediction maps. I used the team's NDWS data format and shared metrics. Səbuhi adapted the FireComp masks to the NDWS format. My contribution to that experiment was to measure how the additional data affected learning and generalization.

A model can correctly predict fire tomorrow simply by assigning high scores to places already burning today. That behavior is useful for predicting persistent fires. It can also hide poor performance on newly active areas. I therefore measured performance separately at locations known to be inactive today.

A distant positive means that the satellite detected an active fire there the next day. Several explanations are possible, including spread from a known source, a separate ignition or a missed earlier observation. The label alone cannot identify the path the fire took.

## II. Data and evaluation

| Property | NDWS | WSTS and WSTS+ experiments |
|---|---|---|
| Role | Team benchmark and final model | Temporal history and distant detections |
| Fire observations | MODIS, approximately 1 km | VIIRS, 375 m active-fire grid |
| Model inputs | One day, 64 × 64 pixels, 12 original channels | Consecutive observations of an event, often five days and a 128 × 128 crop |
| Target | Next-day active-fire mask | Next-day active-fire detection |
| Five pixels | Approximately 5 km | Approximately 1.875 km |
| Distant evaluation region | Known inactive today, over five pixels from the nearest active fire | Additional requirement of no detection at that pixel during the previous four days |

NDWS contains 14,979 training tiles, 1,877 validation tiles and 1,689 test tiles. Its inputs cover elevation, wind direction and speed, minimum and maximum temperature, specific humidity, precipitation, drought index, NDVI, population density, energy release component and today's active-fire mask.

I used training statistics for clipping and standardizing continuous inputs. I excluded unknown next-day targets (−1) from the loss and evaluation. A pixel with unknown fire status today cannot enter the new-fire region. [Channel order](../src/constants.py) · [Preprocessing](../src/data.py)

### A. What the metrics measure

- **Precision** measures the fraction of alerts that correspond to observed fire.
- **Recall** measures the fraction of actual fire pixels that the model finds.
- **F1** is the harmonic mean of precision and recall. **Intersection over union (IoU)** divides the overlap of the predicted and observed masks by their union.
- **Average precision (AP)** weights precision at each score threshold by the increase in recall. The code calls this stepwise calculation `auc_pr`. An AP of 0.30 does not imply 30% recall.
- **AP-new** evaluates valid pixels known to be inactive today. **Distant AP-new** further requires a finite distance greater than five pixels from today's nearest observed fire.
- **Top 1%** simulates a limited review budget. Counting distant hits among the highest-scoring 1% of all eligible pixels answers a different question from ranking only distant pixels and taking the top 1% there.

### B. Separating selection from comparison

The first lab experiments used all 1,877 validation tiles. In later experiments, I fixed a random partition of 1,252 tiles for checkpoint and threshold selection and 625 for comparison. All pixels in a tile stay together. Nearby tiles can still represent the same event. Repeated inspection of the 625 tiles also means that their results should be interpreted as development evidence.

**Earlier test results belong to a separate model.** The seed-42 NDWS demo model achieved 0.362328 AP and 0.274858 AP-new on 1,689 test tiles. I did not run the test split when selecting the current three-model v1 ensemble. A direct comparison of these scores would confound the model change with the change in evaluation data. [Earlier benchmark and limits of the comparison with published work](experiment_results.md)

## III. Developing the NDWS model

### A. Choosing a loss function

The encoder reduces spatial resolution to capture a wider area. The decoder restores resolution, while skip connections preserve the locations of small fire clusters. I held this architecture fixed in the initial experiments so that I could isolate how different loss functions penalized mistakes.

| Initial lab comparison, 1,877 tiles | AP | AP-new | F1-new |
|---|---:|---:|---:|
| Weighted binary cross-entropy (BCE) | 0.3014 | 0.2512 | 0.3037 |
| Dice | 0.1944 | 0.1531 | 0.3050 |
| Focal | 0.3088 | 0.2592 | 0.3086 |

Weighted BCE raises the cost of missing rare positives. Dice directly rewards mask overlap. Focal loss reduces the influence of easy examples. Dice produced a competitive F1 at a particular threshold but ranked pixels poorly across thresholds. I continued with focal loss because a risk map needs a useful ordering over a range of alert budgets. This table uses an F1 threshold selected on all valid pixels. In later comparisons I also selected thresholds specifically for the new-fire region.

### B. Looking beyond the current fire boundary

| Change | AP-new | Interpretation |
|---|---:|---|
| Proximity to active fire alone | 0.0942 | Distance is informative but strongly favors nearby pixels. |
| Standard focal U-Net | 0.2592 | Spatial and environmental patterns add information beyond proximity. |
| Bottleneck attention | 0.2616 | Allowing long-range interactions produced a small gain. |
| Multiscale convolutions | 0.2629 | Combining several spatial scales helped. |
| Random 32 × 32 crop | 0.1383 | Removing context hurt distant predictions. |
| Crop and horizontal reflection | 0.1317 | Reflection did not recover the lost context. |
| Extra focal term for new fires | 0.2666 | Emphasizing the evaluation region helped more than the individual attention changes. |
| Mean of spread, attention and multiscale models | 0.2762 | The models made partly complementary errors. |
| Double or triple weight on attention | 0.2748 / 0.2734 | Neither weighting improved on the equal mean. |

With cropping and reflection together, only 17 of the 41,142 distant positives exceeded the selected threshold. Recall immediately adjacent to an observed fire was 0.9013. This contrast explains why a single F1 score can conceal a severe spatial failure. The crop-only experiment also performed poorly, so the combined result cannot isolate the effect of reflection.

I compared two encoders joined by concatenation or learned weights, separate prediction heads for near and distant areas, distance-dependent ensemble weights and a larger penalty for missed distant positives. Separate heads allow different decisions on either side of a distance boundary. The final model uses a shared head with extra weight on distant positives so that both regions contribute to the same prediction function. [Initial hypotheses and experiments](ndws_deep_research.md)

### C. Distance, environmental features and fire extent

I added a proximity channel calculated as **1 / (1 + d)**, where *d* is Euclidean distance to the nearest active pixel. Its value is 1 at the fire and 0.5 one pixel away. This gives the network a direct representation of a relationship it would otherwise have to infer.

| Separate trials on the same 625 tiles | AP-new | Question |
|---|---:|---|
| Distance baseline | 0.2501 | Do AP and AP-new select different checkpoints? Both selected epoch 4. |
| Density in 5 × 5 and 17 × 17 windows | 0.2456 | Does the number of nearby active pixels help? |
| Four directional sectors | 0.2452 | Does the direction of the largest cluster matter? |
| Wind | 0.2486 | Is the pixel downwind from a source? |
| Slope | 0.2281 | Does relative elevation improve ranking? |
| Auxiliary count output | 0.2577 | Can predicting overall fire extent improve pixel scores? |

A tile with two new fire pixels and one with 200 should not receive the same pattern of high scores. I used a secondary target for the number of newly active pixels, with a log transform to limit the influence of large fires. AP-new changed by +0.0076, −0.0088 and +0.0079 on seeds 42, 43 and 44. The reversal on seed 43 motivated further replication. [Paired trials and spatial shifts](ndws_experiments.md)

In the [fire-conditioned attention study](ndws_factor_attention.md), I used fire features as queries to weight environmental information. I compared concatenation, fixed projections and cross-attention. I also rearranged elevation, removed wind alignment, reversed its sign and increased exposure to difficult distant negatives. These interventions measure model sensitivity. They cannot establish a causal effect of a physical variable on fire spread.

## IV. What does fire history add? WSTS and WSTS+

A single NDWS input mask cannot tell me whether a pixel was active during the preceding four days. I investigated that question on a separate dataset with consecutive observations of individual events. Hypothesis numbers restart across research series. For example, WSTS H1 and NDWS H1 refer to different experiments.

### A. Days of history, event diversity and training duration

The first pilot used 134 windows from 24 events. I then varied the number of events, the number of days sampled per event and the number of optimizer updates. Consecutive windows share images. Another window from the same fire can therefore add less information than a window from a different event.

For the one-day versus five-day comparison, I held the 47 events, 285 windows and 340 training updates fixed. I zeroed the four earlier masks in the one-day model to keep the input dimensions identical.

| Distant AP-new | One day | Five days | Finding |
|---|---:|---:|---|
| 2022 without wind vectors | 0.00213 | 0.00425 | History helped. |
| 2023 without wind vectors | 0.00631 | 0.01367 | History helped. |
| 2022 with wind vectors | 0.00336 | 0.00392 | The difference narrowed. |
| 2023 with wind vectors | 0.01365 | 0.01103 | The one-day model led. |

The value of history depended on the other inputs. Many later experiments used 566 windows from 95 events in 2019 and 2021, batches of eight and 680 updates. I compared adding 114 windows from 2017 with replacing 114 existing windows while holding the total fixed. At a fixed update budget, expanding the dataset reduces how often the model sees each window. I therefore examined 668 and 798 windows, a longer 960-update schedule and comparisons with matched exposure. [Events and years](wsts_learning_curve.md) · [Exposure controls](wsts_exposure.md)

### B. Which inputs might improve distant predictions?

I tested distance to previous fires, the downwind influence of active sources, terrain and annual land cover. To check whether a gain would repeat within the same year, I excluded the original 24 events from the additional 2023 sample. Of 44 eligible events, 37 produced 191 usable windows with 877 positive pixel observations in the primary region. The five-day baseline achieved 0.002369 AP, while a simple proximity rule achieved 0.002956. This is why I kept the simple reference in later comparisons.

For NDVI and EVI2, I tested the observed levels, first-to-last changes, consecutive daily differences, levels combined with differences and two temporal attention variants. A daily file can contain an index whose underlying observation updates less often. A zero daily difference therefore provides limited evidence about whether vegetation changed. [Vegetation and temporal experiments](wsts_learning_curve.md)

### C. Decoder design, pooling and graph connections

The [decoder experiments](decoder_attention_experiments.md) covered spatial and channel gates, their sequential combination, a high-resolution skip gate, local query-key-value attention and alternative output heads. A 1 × 1 convolution converts the features at each pixel into one score. Attention controls the influence of those features. I retained the final projection in most trials. The original model led on overall AP-new.

In the [pooling study](pooling_experiments.md), I compared maximum, average and learned pooling for the encoder and temporal masks. Using average pooling in both places recovered 29 additional distant positives on average, while overall AP-new fell by 0.00118. Preserving small detections and summarizing larger areas favored different configurations.

I then built a graph to connect distant locations directly to active sources. Each active 8 × 8 patch can send a message. A destination combines its own features with the source features and their separation. A learned gate determines how much of the message to retain. The four nearest patches may all belong to one cluster. **BandGraph** therefore selects sources separately within five pixels, over five through 15 pixels and beyond 15 pixels.

The first series covered window-level risk, distributing a predicted count over pixels, computing distance before cropping, detection hour, a ConvGRU bottleneck, source graphs and learned motion. ConvGRU reduced distant AP-new and top-1% recall in every evaluated cohort. The graph improved distant hit counts in some comparisons. I called the combination of detection hour and a four-source graph **WSTS V1**. The final **NDWS Sanan v1** package uses a different architecture. [Graph design](wsts_fire_graph.md) · [Detection hour and graph messages](wsts_hour_graph.md) · [Replication](wsts_v1_replication.md)

### D. Robustness and self-supervised learning

- **Source selection.** I compared fixed and adaptive neighbor counts, soft and discrete routing, temporal source tracks, wind weighting, learned distance boundaries and selection by growth in activity. The best validation boundaries did not consistently beat fixed boundaries in other years.
- **Training and reflection.** I tested dropout, cosine learning-rate decay, stopping rules and six-seed averaging. Horizontal reflection applied the same transform across days and reversed the horizontal wind component. The initial gain of 31 distant hits shrank to three on additional seeds.
- **Masked-day pretraining.** I hid one day and trained the model to recover information from the remaining history before fine-tuning on next-day detection. I included controls with matched update budgets and expanded training data. The gain in hits beyond 15 pixels did not replicate on seeds 45–47.
- **Auxiliary targets.** A model can estimate the total number of active pixels accurately while placing them in the wrong locations. Auxiliary supervision reduced count error without a consistent ranking gain. I also tested exterior sources, full-event distances and mixtures of near and distant predictions.

[Experiment ledger](wsts_experiment_ledger.md) · [Pretraining replication](wsts_ssl_replicate.md) · [Four graph modifications](wsts_band_trials.md)

## V. Second WSTS hypothesis series

The reference for this series was the graph with fixed distance bands. Many experiments compared two groups of three seeds, 42–44 and 45–47. Event-based splits kept overlapping windows from the same fire together. In several experiments I selected the highest validation AP among checkpoints whose weighted BCE was within 5% of the minimum on 2018 validation data. I also tested the sensitivity of the conclusions to selection by AP alone.

| Experiment | Intervention and finding |
|---|---|
| [H1](wsts_h1_history.md), [H2](wsts_h2.md), [H3](wsts_h3.md) | I tested proximity to past fires, a graph of historical sources and a gate based on source age. Shuffling dates tested whether the order mattered. Age information gave no repeatable gain over H2. |
| [H4](wsts_h4.md), [H5](wsts_h5.md), [H6](wsts_h6.md) | I gated the graph correction, averaged late model weights and sampled events uniformly or with a hybrid rule. Gains in one validation year did not transfer consistently across held-out events. |
| [H7](wsts_h7.md) | I hid random detections, a 32 × 32 block or one earlier day. Block masking raised clean AP by 28.5% relative on the additional 2023 sample but lost ground on the original 2023 events. Simulated gaps only approximate missing observations under clouds. |
| [H8](wsts_h8.md), [H9](wsts_h9.md) | I tested small shifts, smoothing before downsampling and refinement of a selected 5% of pixels. BlurPool reduced score changes by 38.9%, but the improvement in stability did not consistently translate into higher AP. |
| [H10](wsts_h10.md), [H11](wsts_h11.md) | I compared pairwise ranking, a hybrid of ranking and BCE, and Smooth AP. The best hybrid weight among 0.05, 0.10, 0.25 and 0.50 depended on the split. |
| [H12](wsts_h12.md) | I paired positives with negatives in the same distance band. AP improved by 65.6% relative to the archived reference on the additional 2023 sample. The low starting AP amplifies the relative change. |
| [H12.1–H12.4](wsts_h12_sweep.md) | I separately tested dropout of 0.25, weight decay of 0.001, a ranking weight of 0.10 and a global weight of 0.125 plus a within-band weight of 0.125. H12.2 performed well on pooled held-out events. All four trailed H12 on the additional 2023 sample. |
| [H13.1–H13.3](wsts_h13.md) | I applied the same block masking to the hybrid, H12 and H12.2. Compared with its parent, H13.3 improved AP by 22.8% on clean inputs and 32.1% with gaps on the additional 2023 sample. |
| [H14.1–H14.4](wsts_h14.md) | I added BlurPool to the hybrid, H12, H13.2 and H13.3. Each comparison used the same clean and shifted pixels as its parent. The paired intervals for the changes included zero. |

### A. Previously unused events and ensemble selection

I reserved 106 previously unused events from 2020. Of these, 105 yielded 626 windows. The archived baseline achieved 0.029912 primary AP-new and H14.1 achieved 0.031427. I also evaluated H13.3 and H14.4. The 95% intervals for all three differences from the reference included zero. H14.1 improved AP while finding fewer positives beyond 15 pixels.

E1 and E2 paired H14.1 with H13.3 and H14.4 respectively. E3 combined all three models. E4 varied the weights by distance. I selected weights on development years. All four choices changed when I excluded 2018. E4 led the ensembles but trailed H14.1. By this stage I had already seen the individual model results on the 2020 events, so the ensemble comparison was a replay. [Initial evaluation](wsts_independent_2020.md) · [Four ensembles](wsts_ensemble_dev.md)

### B. Observation quality and multi-task learning

An absent fire detection does not establish that a satellite had a clear view. I derived five availability indicators from reflectance channels. These capture only part of the observation process. I then added a second task for whether pixels active today would still show activity tomorrow. Shared used the main output, while Dual used a separate prediction head.

After [replicating Shared](wsts_shared_results.md), I tested auxiliary loss weights of 0.01 and 0.025 against 0.05 in [M1](wsts_m1_results.md). [M2.1–M2.4](wsts_m2_results.md) evaluated dropout of 0.20, 0.25 and 0.30, plus 0.25 with weaker auxiliary supervision. [M3.1–M3.4](wsts_m3_results.md) evaluated AdamW weight decay of 0.0005, 0.001 and 0.005, plus 0.001 with weaker auxiliary supervision.

M3.4 achieved 0.003628 primary AP-new on the additional 2023 sample, compared with 0.002683 for the archive. Across three event folds, the mean was 0.043860 for M3.4 and 0.047383 for the archive. That reversal made the gain in a single year insufficient evidence for adoption. [Label audit](wsts_data_review_dec17.md) · [Observation indicators](wsts_obs_results.md) · [Shared and Dual](wsts_mtl_repeat.md)

## VI. Returning to NDWS and evaluating additional data

### A. FireComp training experiment

I added 17,973 FireComp samples to 14,979 NDWS training tiles, bringing the total to 32,952. Validation stayed unchanged. The extra samples contained today's and tomorrow's masks, with neutral values in the 11 environmental channels. About 54.5% of the combined training set therefore contributed no additional measurements of wind, terrain or the other environmental inputs.

The audit found 42 repeated FireComp mask pairs and no exact FireComp mask-pair matches in NDWS validation. Exact matching alone cannot establish that events are independent.

| Seed 42, same 625 comparison tiles | AP-new | Distant AP-new |
|---|---:|---:|
| NDWS only | 0.25767 | 0.19890 |
| NDWS + FireComp | 0.25680 | 0.19726 |
| NDWS, then three more NDWS epochs | 0.25815 | 0.19861 |
| Mixed, then three NDWS epochs | 0.25726 | 0.20051 |
| Mixed, then three more mixed epochs | 0.25900 | 0.19967 |
| Mixed, same extra training with BandGraph | 0.25905 | 0.19983 |

To adapt the graph to NDWS, I constructed edges from current active sources only. I initialized the new branch's final projection to zero so that the initial predictions matched the original checkpoint. Compared with the same extra training without the graph, the change in distant AP was +0.00016 with a 95% interval of [−0.00009, +0.00045]. The matched control shows how much of the apparent gain could come from additional training alone. [Data audit](../runs/ndws_32952_audit/report.md) · [Graph control](../runs/ndws_32952_audit/graph_compare.md)

### B. NDWS H1 and H1.1

The dual encoder placed the fire mask and proximity channel in one branch and the 11 environmental channels in another. At each resolution, a spatial gate increased one branch's contribution as it reduced the other's. Both branches started with equal weight. My hypothesis was that the same wind conditions could matter differently depending on the location of the active fire.

On seed 42, H1 trained on NDWS alone reached 0.26468 AP-new and 0.20965 distant AP-new. Mixed training yielded 0.25225 and 0.18032. The mixed model's distant difference was −0.02932 with a 95% interval of [−0.04396, −0.01578]. I retained NDWS alone for subsequent experiments. This comparison cannot separate the effect of neutral channels from other differences between sources. Other ways of using FireComp remain open.

| Seed | Baseline distant AP-new | H1 distant AP-new | H1 − baseline |
|---|---:|---:|---:|
| 42, initial | 0.19890 | 0.20965 | +0.01074 |
| 43 | 0.18040 | 0.21458 | +0.03419 |
| 44 | 0.20701 | 0.16431 | −0.04270 |
| 45 | 0.19469 | 0.19621 | +0.00152 |
| Mean of the three additional seeds | 0.19403 | 0.19170 | −0.00233 |

The seed determines the initial weights and training order. I varied it to measure how sensitive each approach was to its starting conditions. The 95% interval for the mean difference across the three additional seeds was [−0.01265, +0.00931]. The loss on seed 44 outweighed the gains on 43 and 45. [H1 comparison](../runs/ndws_32952_audit/h1_compare.md) · [H1.1 paired results](../runs/ndws_32952_audit/h11_ndws/comparison.md)

### C. H1.2 and final selection

I applied spatial dropout to the deepest skip connection and bottleneck output of both architectures. Each feature map had a 15% chance of being suppressed during training. The goal was to reduce dependence on a few strong features. I trained six new models on seeds 43, 44 and 45. For the earlier runs without dropout, I verified that the selected checkpoint was also the best within the first ten epochs.

For each seed, I selected the checkpoint with the highest selection AP-new. I then averaged the three models' scores at each pixel and recomputed AP. The preceding table averages three separately calculated AP values. Because AP depends on the ordering of pixels, these calculations can yield different results.

**Selection rule.** On the 1,252 selection tiles, a candidate had to match or exceed the baseline ensemble's AP-new. Among eligible models I prioritized distant AP-new. The last three columns show performance on the separate comparison tiles.

| Three-model ensemble | Selection AP-new | Selection distant AP-new | AP on 625 | AP-new on 625 | Distant AP-new on 625 |
|---|---:|---:|---:|---:|---:|
| **Baseline** | **0.28552** | **0.23016** | 0.30840 | 0.26402 | **0.20585** |
| H1 | 0.28505 | 0.21765 | **0.31499** | **0.26884** | 0.20459 |
| Baseline + dropout | 0.28494 | 0.22703 | 0.30818 | 0.26108 | 0.20261 |
| H1 + dropout | 0.28095 | 0.21677 | 0.29935 | 0.25579 | 0.19425 |

H1 led on overall AP and AP-new on the comparison tiles. I kept the original selection rule after seeing those results. The interval for the difference in distant AP-new between H1 and the baseline was [−0.01202, +0.01048]. The evidence supports keeping the simpler baseline for this release, with substantial uncertainty about the relative performance of the two architectures.

## VII. Architecture of NDWS Sanan v1

~~~mermaid
flowchart TD
    X["12 NDWS channels and a proximity map"] --> A["64 × 64 · 32 channels"]
    A --> B["32 × 32 · 64 channels"]
    B --> C["16 × 16 · 128 channels"]
    C --> D["8 × 8 · 256 channels"]
    D --> E["4 × 4 · 512 channels"]
    E --> F["8 × 8 · 256 channels"]
    F --> G["16 × 16 · 128 channels"]
    G --> H["32 × 32 · 64 channels"]
    H --> I["64 × 64 · 32 channels"]
    D -. skip .-> F
    C -. skip .-> G
    B -. skip .-> H
    A -. skip .-> I
    E --> J["Spatial mean and linear layer · training count target"]
    I --> K["1 × 1 convolution and sigmoid"]
    K --> L["Mean across three seeds · 64 × 64"]
~~~

Each main block contains two 3 × 3 convolutions, batch normalization and ReLU. Max pooling halves the spatial dimensions at each encoder stage. The decoder upsamples with a transposed convolution, concatenates the matching encoder features and processes them through two convolutions. A final layer produces one logit per pixel. The sigmoid converts it into a score between zero and one. The scores remain uncalibrated. A score of 0.8 does not establish an 80% probability of fire.

### A. Training objective

I used AdamW with a learning rate of 0.001, weight decay of 0.0001, batches of 16 and full 64 × 64 tiles. Focal loss uses γ = 2. A distant new positive receives twice the usual pixel weight. I gave equal weight to the average loss over all valid pixels and the average over the new-fire region. When the latter region is empty, the segmentation term uses only the global loss.

$$
L = 0.5 L_{all} + 0.5 L_{new} + 0.002 L_{count}.
$$

The count term uses Smooth L1 loss between the auxiliary prediction and the logarithm of one plus the number of new positive pixels. This auxiliary head is only needed during training. [Network](../models/NDWS_Sanan_v1/src/models/unet.py) · [Training and losses](../models/NDWS_Sanan_v1/src/train.py) · [Checkpoint manifest](../models/NDWS_Sanan_v1/manifest.json)

### B. Checking for overfitting

| Seed | Selected epoch | Training loss, selected → 10 | Validation loss, selected → 10 | Selection AP-new, selected → 10 |
|---|---:|---|---|---|
| 43 | 5 | 0.01181 → 0.01057 | 0.01881 → 0.01977 | 0.27290 → 0.27050 |
| 44 | 7 | 0.01132 → 0.01063 | 0.01745 → 0.01875 | 0.27559 → 0.25819 |
| 45 | 3 | 0.01225 → 0.01064 | 0.01753 → 0.01870 | 0.27345 → 0.26129 |

Training loss decreased while validation loss increased on all three seeds. Training loss includes the auxiliary count objective, while validation loss measures segmentation alone. I therefore compared the direction of change within each series. Retaining earlier checkpoints limited the effect of late deterioration. Averaging predictions reduces sensitivity to a single initialization, but the risk of overfitting remains. [All 12 runs and uncertainty intervals](../models/NDWS_Sanan_v1/comparison.md)

## VIII. Alert thresholds and practical limitations

I selected the F1-maximizing threshold in each region on 1,252 tiles and applied it unchanged to the other 625. Each row represents a separate evaluation setting.

| Region | Threshold | Precision | Recall | F1 | IoU | Correct alerts | False alerts | Missed positives |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All valid pixels | 0.37428 | 30.51% | 44.58% | 0.3623 | 0.2212 | 16,292 | 37,113 | 20,250 |
| New | 0.35693 | 27.61% | 38.77% | 0.3225 | 0.1922 | 11,438 | 29,994 | 18,066 |
| Distant new | 0.35697 | 31.96% | 27.28% | 0.2944 | 0.1726 | 3,931 | 8,367 | 10,480 |

**What would it cost to target 70% recall?** I found the highest threshold that achieved at least 70% recall on the selection tiles. For new fires, this lowered the threshold to 0.24272. The model found 20,401 of 29,504 positives on the comparison tiles. Recall reached 69.15%, while precision fell to 14.25%. Compared with the F1 setting, 8,963 additional correct detections came with 92,723 additional false alerts. The separate distant setting reached 66.59% recall and 5.68% precision. [Thresholds and counts](sanan_recall70.json)

When review capacity is limited to the highest-scoring 1% of new-fire candidates, 8,168 of 24,431 selections are correct. That corresponds to 33.43% precision and 27.68% recall. The scores may help prioritize pixels for further investigation. The evidence is insufficient to support automated operational warnings.

## IX. Conclusions and reproducibility

The choice of evaluation region affected which model appeared strongest. Overall AP, distant AP and the number of correct detections at a fixed alert budget favored different configurations. The additional data experiments also showed how difficult it is to separate the benefit of more samples from differences in available channels and labels. I selected an NDWS-only ensemble of three independently initialized U-Nets for the current release.

A stronger follow-up would evaluate the frozen weights and thresholds on new events and years. I would also break down false alarms by cloud conditions, terrain and distance to the nearest fire. A new partition would provide stronger evidence because earlier experiments already examined the original test set.

The [verification guide](../models/NDWS_Sanan_v1/README.md) separates evaluation of saved scores from inference with the released weights. In the local verification run, regenerated and saved scores had a maximum absolute difference of zero over all 1,877 validation tiles. Other hardware and numerical precision settings can produce small differences. The [experiment catalog](sanan_catalog.md) links the original records and [source code](../src).

## References

1. Huot et al., [Next Day Wildfire Spread](https://arxiv.org/abs/2112.02447). NDWS data design and original benchmark.
2. [WildfireSpreadTS, NeurIPS 2023](https://papers.neurips.cc/paper_files/paper/2023/hash/ebd545176bdaa9cd5d45954947bd74b7-Abstract-Datasets_and_Benchmarks.html). Multi-day observations by fire event and the [data archive](https://zenodo.org/records/8006177).
3. Ronneberger, Fischer and Brox, [U-Net](https://arxiv.org/abs/1505.04597). Encoder, decoder and skip connections.
4. Lin et al., [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002). Reducing the influence of easy examples.
5. [FireComp dataset](https://huggingface.co/datasets/justuskarlsson/FireComp). The experiments used masks adapted by the team.
