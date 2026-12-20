# Source review

The accompanying matrix records 30 primary manuscripts. Years refer to first arXiv posting. For NDWS also see the [2022 journal record](https://research.google/pubs/next-day-wildfire-spread-a-machine-learning-dataset-to-predict-wildfire-spreading-from-remote-sensing-data/). Cost and transfer judgments are local estimates. No external code is copied.

## Forecast semantics

[Huot et al.](https://arxiv.org/abs/2112.02447) provide one observed fire map and environmental rasters. A future active detection can represent persistence, spread or a separate ignition. Sparse observation and masking discourage a strict no-spread cutoff. [WildfireSpreadTS](https://papers.neurips.cc/paper_files/paper/2023/hash/ebd545176bdaa9cd5d45954947bd74b7-Abstract-Datasets_and_Benchmarks.html) supports longer temporal inputs which are unavailable here. [Esparza et al.](https://arxiv.org/abs/2609.17763) report that mapping wind direction into attention need not align with observed spread. [Simulation emulation](https://arxiv.org/abs/2609.18555) operates on different grids and supervision. A local fire-density interaction is testable without assuming known wind transport or interpreting next-day detections as burned area.

## Preserving detail

U-Net and FPN both restore local information. HRNet keeps it alive throughout, at additional memory cost. Nested and full-scale skips further enlarge activation traffic. A stride change on the actual ResNet18 isolates sampling more cleanly. Atrous convolutions at large rates see padding throughout a four-cell bottleneck. A shallow residual context path on the native grid can exploit multiple neighborhood sizes without extending the deep path. Both the standard symmetric decoder and Senan's optional attention/fusion/context implementations are prior work.

SegFormer has an efficient decoder, but its first embedding already spans seven pixels with stride four. TransUNet, Swin-Unet and UNetFormer show alternatives for larger images. At 8 by 8 only 4,096 pair scores per head are needed. A convolutional comparator at the same skip is essential. Additional context cannot restore pixels already lost. MobileViT and ConvNeXt motivate testing a small local block before paying for a general hybrid.

## Transfer and optimization

Replicating mean RGB kernels couples all 12 channels equally initially. Trainable per-modality adapters, gradual unfreezing and layer-wise rates could recover sensitivity but introduce optimization differences. SatMAE and SSL4EO describe multispectral signals whose band relationships differ from temperature, wind, population and fire indicators. The project provenance issue in docs/phase5i_protocol.md remains unresolved. Limit historical weights to hash-pinned local ImageNet artifacts under existing internal noncommercial terms.

Focal loss suppresses easy gradients. Under idealized constant weighted BCE with positive multiplier w the optimum for probability p is wp/(1-p+wp), a monotonic transform. At w=3 a score of 0.5 corresponds to p=0.25 under this idealization. Empirical AP can change through representation learning. Mukhoti et al. studied classification calibration, which does not establish NDWS calibration. Compare AP and fixed operating points separately. Dice, BCE plus Dice, Tversky and focal Tversky couple pixels in batches with different fire areas. Lovasz optimizes overlap and boundary losses require choices about unknown contours. Distance weighting, hard mining and class-balanced sampling would also change positive exposure alongside duplicate controls. Prioritize fixed focal versus BCE3. AdamW remains fixed. One late cosine decay is easier to interpret than changing peak LR, warmup, momentum and regularization together in OneCycle.
