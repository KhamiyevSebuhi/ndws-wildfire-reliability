# Decisions
The original halt at 961b796 concerned source multiplicity and possible split dependence. On December 15 the researcher explicitly authorized resumption with P1 intact, P2 as a sensitivity analysis and optional P3. No changes to protected data or team branches.

Before observing internal scores, assign whole training elevation grids by the first 32 bits of SHA256 of raw elevation divided by 2^32, with cutpoints 0.8 and 0.9 for fit, development, assessment. Keep repeated pairs together. Assessment stays outside candidate selection. This proxy cannot establish geographic independence.

## Outcome and provenance

The initial stop report at 961b796 is retained as a historical record. This superseding close report covers the December 15–16 resumption.

- 2c2a037 froze duplicate representatives and grouped partitions.
- 13f2e43 verified archived scores and registered five priority controls.
- 7da5d3c recorded archived failure strata before new model construction.
- e510a4a froze models, fixed updates and promotion criteria.
- de813d7 added diagnostics and efficiency methods.
- 723b65a fixed the same-feature comparison after internal selection.
- f3b45db added the cosine comparison after instability in control seed 43.
- 67798ea froze primary results and added the last P2 sensitivity after P1 direct-input results.

No model promoted. P3 was omitted because changing the weighting of individual steps alters optimization and the P2 sensitivity directly addressed the main question. No external push, PR update, calibration action or official test evaluation. P1/P2 and cosine should be reported separately. The latest three P2 direct rows are in direct_p2.csv and included in all_runs.csv. The earlier execution_receipt.json precedes those three runs. verification_receipt.json is the final total.
