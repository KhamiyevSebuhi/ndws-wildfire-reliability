# Distance fusion on fixed-band graph predictions

## Protocol

The primary metric remains pooled AP-new beyond five pixels with no detection at the same pixel over the preceding four days. Top 1% alerts use a single global budget. Distance means reciprocal one plus distance to today's nearest detection inside the crop. Both it and the network output are scores.

Three new band fits (seed 48) each excluded 31 or 32 complete training events. All 566 windows from 95 events received out-of-fold scores. Steps were scaled to training size (448, 468, 444). The graph checkpoint rule used 2018 validation. Each of six internal checks splits an excluded group in half by event and fits the fusion model on one half to score the other. Swapping halves gives two checks per graph, so they are dependent. Final heads use all out-of-fold scores. External evaluation uses frozen three-model averages for 42–44 and separately 45–47, verifying the reference results. The same heads were used in both groups. This tests seed sensitivity on reused development data. Additional 2022 was excluded.

- Weighted fusion linearly mixes log scores. A validation grid over distance weights 0, .05, .1, .25, .5, .75 and 1 selected zero. The chosen method is identical to fixed bands. Report .25 separately as a sensitivity check.
- Learned fusion fits an L2-regularized logistic regression on log neural score and log proximity. Every positive and up to 100,000 uniformly sampled negatives per fit were used, correcting the sample weight. Coefficients were 2.061 and 1.343.
- Mixture of experts uses hard routing by distance (5,15] and >15 input pixels, with a separately fitted logistic model for each region. This is a two-expert scoring layer on a shared frozen graph. The neural and proximity coefficients were (2.100, .519) and (2.362, 1.748). No extra backbone per expert.

## AP-new

| Sample | Bands | Distance | Fixed .25 | Learned | Experts |
|---|---:|---:|---:|---:|---:|
| 2018 validation | .071421 | .007115 | .067904 | .063115 | .068833 |
| Additional 2023 | .002774 | .002956 | .002798 | .002828 | .002666 |
| Original 2023 | .022265 | .003410 | .019624 | .017822 | .020118 |
| 2022 | .003918 | .001696 | .003998 | .004021 | .004057 |
| 2016 | .018481 | .011363 | .018305 | .017855 | .018602 |

Replication with seeds 45–47

| Sample | Bands | Distance | Fixed .25 | Learned | Experts |
|---|---:|---:|---:|---:|---:|
| 2018 validation | .067578 | .007115 | .063612 | .057425 | .064552 |
| Additional 2023 | .002593 | .002956 | .002704 | .002773 | .002615 |
| Original 2023 | .017977 | .003410 | .016619 | .015281 | .016915 |
| 2022 | .003944 | .001696 | .004147 | .004216 | .004151 |
| 2016 | .017960 | .011363 | .017954 | .017617 | .018140 |

## Generalization

Mean AP on the six held halves was .04945 for bands, .05212 for locally grid-selected weights, .04840 for learned fusion and .05422 for experts. Expert mean fit AP was .05400. Experts improved all six internal halves but both validation and original 2023 declined in both seed groups. This limits transfer even without an obvious fit–held gap. Learned fusion gained 1.95% and 6.93% on additional 2023. Paired 95% intervals for AP differences versus bands from 2,000 event resamples were [−.000393,+.000497] and [−.000273,+.000644]. Neither establishes a consistent improvement.

## Distance diagnosis and decision

On the additional 191 windows there were 488 positives at (5,15] and 389 beyond 15. Hits below use one shared 29,975-alert budget. AP columns rank each distance subset separately.

| Method, seeds 42–44 | AP (5,15] | AP >15 | Total hits | Hits >15 |
|---|---:|---:|---:|---:|
| Bands | .0039420 | .0010648 | 113 | 4 |
| Distance | .0047229 | .0003304 | 174 | 0 |
| Fixed .25 | .0041522 | .0008011 | 116 | 1 |
| Learned | .0043125 | .0006814 | 129 | 0 |
| Experts | .0041010 | .0006597 | 116 | 1 |

For seeds 45–47 learned fusion increased hits from 124 to 140 but dropped hits beyond 15 from 5 to 0 and AP there from .0007232 to .0004795. The loss affects within-region ranking as well as allocation of alerts. Keep the fixed-band graph. A future trial can restrict distance correction to (5,15] and preserve far scores, with a separate check of cross-region allocation.

Run python -m docs.wsts_hybrid_oof then python -m docs.wsts_hybrid_eval with the cached graph checkpoints. [Parameters and internal checks](../runs/wsts_hybrid/heads.json) · [Metrics](../runs/wsts_hybrid/evaluation.json)
