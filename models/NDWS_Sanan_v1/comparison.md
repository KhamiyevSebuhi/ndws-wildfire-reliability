# NDWS · H1.2 model comparison

**English** · [Azərbaycanca](comparison.az.md)

**Selected model: Base**. I averaged sigmoid scores with equal weight across seeds 43, 44 and 45. D15 denotes 15% spatial dropout on the deepest skip connection and the bottleneck output. H1 encodes fire and proximity separately from the 11 environmental channels.

For each seed I selected the highest AP-new in the first 10 epochs. On 1,252 selection tiles, models had to match or exceed the baseline ensemble's AP-new. Among eligible models I prioritized distant AP-new. The separate 625 comparison tiles had been used in previous development experiments. These results do not represent an independent test.

| Model | Selection AP-new | Selection distant AP-new | AP on 625 | AP-new on 625 | Distant AP-new on 625 | Distant difference from baseline and 95% interval |
|---|---:|---:|---:|---:|---:|---|
| Base | 0.28552 | 0.23016 | 0.30840 | 0.26402 | 0.20585 | +0.00000 [+0.00000, +0.00000] |
| H1 | 0.28505 | 0.21765 | 0.31499 | 0.26884 | 0.20459 | -0.00126 [-0.01202, +0.01048] |
| Base_D15 | 0.28494 | 0.22703 | 0.30818 | 0.26108 | 0.20261 | -0.00323 [-0.01141, +0.00481] |
| H1_D15 | 0.28095 | 0.21677 | 0.29935 | 0.25579 | 0.19425 | -0.01159 [-0.02167, -0.00134] |

I computed intervals using 2,000 paired bootstrap resamples of tiles. The intervals do not account for dependence between tiles from the same event or for variation across training seeds.

## Overfitting and seed variation

Arrows show the change from the selected epoch to epoch 10. Training loss includes the auxiliary count term. Validation loss covers segmentation across all 1,877 tiles and does not determine checkpoint selection.

| Model | Seed | Selected epoch | Distant AP-new on 625 | Training loss | Validation loss | Selection AP-new |
|---|---:|---:|---:|---|---|---|
| Base | 43 | 5 | 0.18040 | 0.01181 → 0.01057 | 0.01881 → 0.01977 | 0.27290 → 0.27050 |
| Base | 44 | 7 | 0.20701 | 0.01132 → 0.01063 | 0.01745 → 0.01875 | 0.27559 → 0.25819 |
| Base | 45 | 3 | 0.19469 | 0.01225 → 0.01064 | 0.01753 → 0.01870 | 0.27345 → 0.26129 |
| H1 | 43 | 5 | 0.21458 | 0.01191 → 0.01094 | 0.01758 → 0.01964 | 0.27724 → 0.26565 |
| H1 | 44 | 4 | 0.16431 | 0.01201 → 0.01089 | 0.01823 → 0.01865 | 0.26442 → 0.26297 |
| H1 | 45 | 9 | 0.19621 | 0.01122 → 0.01101 | 0.01852 → 0.01877 | 0.27138 → 0.25357 |
| Base_D15 | 43 | 8 | 0.18845 | 0.01126 → 0.01080 | 0.01800 → 0.01869 | 0.27383 → 0.26900 |
| Base_D15 | 44 | 4 | 0.20051 | 0.01193 → 0.01071 | 0.01768 → 0.01869 | 0.27148 → 0.25035 |
| Base_D15 | 45 | 7 | 0.17940 | 0.01150 → 0.01082 | 0.01868 → 0.01800 | 0.27053 → 0.25937 |
| H1_D15 | 43 | 5 | 0.19004 | 0.01188 → 0.01099 | 0.01734 → 0.01868 | 0.27187 → 0.26277 |
| H1_D15 | 44 | 4 | 0.18126 | 0.01205 → 0.01105 | 0.01808 → 0.01980 | 0.26844 → 0.25176 |
| H1_D15 | 45 | 4 | 0.18680 | 0.01214 → 0.01097 | 0.01780 → 0.01871 | 0.26663 → 0.25509 |
