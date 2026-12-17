# H6. Spatial graph from current fire patches

Keep the five-day U-Net as the reference for distant AP-new. The graph improved mean top 1% recall and all-new AP in each of the four evaluation samples, but the primary AP gain did not replicate on the additional 2023 events.

## Design

[GraphUNet](../src/models/fire_graph.py) groups current active pixels into 8 × 8 patches within the existing crop. Each bottleneck destination receives gated messages from up to four nearest occupied patches using their active-pixel centroids. Different patches may belong to the same fire. Each message uses source and destination embeddings, row and column displacement, Euclidean distance and the projection of the mean source wind onto the displacement direction. Sum the gated messages and add a zero-initialized projection to the bottleneck. The spatial path and decoder retain the baseline design. No hour or recurrent features are included.

One control uses only the closest occupied patch. Another uses local convolutions. Both graph models have 489,602 parameters, the local control has 489,644 and the baseline has 483,745. All nine runs used seeds 42, 43 and 44 with 680 optimizer updates each on 95 events and 566 windows. Of the 191 additional windows, 29 had one occupied patch, 17 had two, 11 had three and 134 had four or more.

## Three-seed means

Primary AP-new pools pixels more than five pixels from currently detected fire with no detection at that location over the preceding four days. The top 1% recall columns use this same mask.

| Sample | Base AP | Graph AP | One source AP | Local AP | Base recall | Graph recall | All-new AP base / graph |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2018 validation | .049349 | .042919 | .053339 | .049624 | 34.01% | 32.69% | .146441 / .144402 |
| 2016 | .014655 | .015191 | .014608 | .014238 | 7.60% | 8.56% | .050772 / .052186 |
| 2022 | .003158 | .003285 | .003289 | .003260 | 12.19% | 12.44% | .059650 / .066610 |
| Original 2023 | .010346 | .010856 | .008893 | .009543 | 23.80% | 24.50% | .183858 / .190956 |
| Additional 2023 | .002369 | .002205 | .002191 | .002303 | 13.15% | 13.53% | .178581 / .182815 |

Seeds 42 and 43 improved primary AP on 2016, 2022 and original 2023, while seed 44 declined on all four samples. On 191 additional windows with 877 positives the 95% paired percentile interval was [-0.000524, +0.000246] for graph minus base and [-0.000260, +0.000407] for graph minus single source. Both used 2,000 paired resamples of 37 events. These repeatedly inspected cohorts do not establish a reliable advantage.

Run python -m docs.wsts_fire_graph, python -m docs.wsts_fire_graph_eval and python -m docs.wsts_fire_graph_sources with CUDA and existing caches and checkpoints. [Training](wsts_fire_graph.py) · [Evaluation](wsts_fire_graph_eval.py) · [Results](../runs/wsts_fire_graph/summary.json) · [Source counts](../runs/wsts_fire_graph/source_counts.json) · [Tests](../tests/test_fire_graph.py)
