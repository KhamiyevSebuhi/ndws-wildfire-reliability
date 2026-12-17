# Fixed-band masked-day training at 1020 updates

Retain the 680-step reference. Both longer protocols improve 2018 validation but lose primary AP on additional 2023. The top 1% result merits follow-up as a secondary diagnostic.

Three seeds (42–44), 566 windows, batch 8, same fixed-band graph. Direct training runs 1020 supervised updates. SSL reconstructs yesterday from the remaining inputs for 340 updates, resets the output layer and optimizer, then trains for 680 supervised updates. Both complete four supervised checks with 15% bottleneck dropout and cosine decay. The schedules and objectives differ, so this tests protocols. Mean synchronized elapsed time per seed including diagnostics and saving was 56.5 s direct and 52.1 s SSL. Timing is approximate and includes concurrent tests on the first run.

AP-new uses pixels beyond five pixels from current detections without a detection there in the preceding four days. Average the three prediction maps. Select by validation AP within 5% of minimum validation BCE. Last checkpoints are diagnostics only.

| Cohort | Reference | Direct | SSL | Direct last | SSL last |
|---|---:|---:|---:|---:|---:|
| Validation 2018 | .071421 | .082864 | .080012 | .078800 | .078165 |
| Additional 2023 | .002774 | .002346 | .002514 | .002389 | .002584 |
| Original 2023 | .022265 | .024136 | .021508 | .026709 | .021024 |
| 2022 | .003918 | .004116 | .004627 | .004093 | .004606 |
| 2016 | .018481 | .020138 | .018001 | .020227 | .018172 |

Direct selected 765 for all seeds. SSL selected 680, 510, 680 supervised steps. Train AP rose while validation AP fell at the last check on 3/3 direct and 2/3 SSL seeds. Validation BCE still improved. Earlier selection improved validation ensemble AP but did not rescue additional 2023 AP.

On 191 additional 2023 windows with 877 positives, 29,975 alerts found 113/110/129 positives for reference/direct/SSL, including 4/4/12 of 389 beyond 15 pixels. Paired event bootstrap (2000 draws) 95% AP difference intervals were [-.000717, -.000110] direct minus reference, [-.000876, .000235] SSL minus reference and [-.000408, .000603] SSL minus direct. Cohorts were previously examined. Treat these as exploratory comparisons.

Run python -m docs.wsts_band_ssl_budget then python -m docs.wsts_band_ssl_budget_eval with the existing WSTS data and 566/798 reference results. See [training](../runs/wsts_band_ssl_budget/training.json) and [evaluation](../runs/wsts_band_ssl_budget/evaluation.json).
