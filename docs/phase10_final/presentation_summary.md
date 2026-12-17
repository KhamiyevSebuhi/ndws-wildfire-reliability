# Can additional fire masks improve next-day wildfire prediction?

**Question.** When supplemental tiles contain yesterday’s fire map but no measured weather or terrain, does mixing them into training help? Does learning from masks first and then returning to NDWS work better?

**Design.** We verified 14,979 original and 17,973 supplemental tiles. We compared three SegFormer-B0 training sets and controlled for optimizer updates. For U-Net we paired six seeds with the same initialization, total updates and final 4,368 NDWS batches. We evaluated ranking and recall on 1,877 reused validation tiles.

**Main finding.** Mask pretraining improved AP and new-fire AP against matched NDWS-only training on every seed. Mean AP gains were .01410 in the primary three and .00750 in the additional three. Expansion over the earlier transfer strategy added only .00370 across six. [Paired figure](../../report/figures/phase10_final/transfer.pdf)

**Negative evidence.** Expanded mixed SegFormer reached .26466 AP versus .26939 for original NDWS. The larger supplemental pool did not establish a consistent advantage over earlier transfer. The shorter U-Net control won two of three AP pairs. None of the independent architectures established a robust lead over Standard U-Net.

**Cost and failure pattern.** Equal averaging of the historical trio with expanded SegFormer yielded .33290 AP, .28835 new-fire AP and 30.43% recall at 1%. GPU latency rose from 12.49 to 24.81 ms per tile. Each primary expanded-transfer U-Net missed all 4,725 distant outer positives on the assessment partition at that budget. [Cost figure](../../report/figures/phase10_final/ensemble_cost.pdf) · [Reliability figure](../../report/figures/phase10_final/reliability.pdf)

**Decision.** Keep the team’s frozen evaluation and Standard U-Net reference. Validation reuse, correlated observations, missing environmental inputs and single-seed mixed runs limit claims. These results describe development evidence. No official test evaluation was performed.
