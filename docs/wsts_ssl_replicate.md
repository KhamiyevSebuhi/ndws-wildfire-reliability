# Replicating masked-day SSL on seeds 45–47

Keep the fixed-band baseline. The gain in hits beyond 15 pixels did not replicate. This checks seed variation on previously examined events, not generalization to new events.

Use the same 566 windows, 340 masked-day updates then 680 supervised updates for SSL, and saved 680-step supervised controls matched by seed. Select checkpoints on 2018 validation AP within 5% of the lowest validation BCE, then average the three maps. Keep the global top 1% budget over valid pixels more than five pixels from current fire without detection there in the prior four days. Count hits beyond 15 within that budget.

| Additional 2023 | AP-new | Total hits | >15 alerts | >15 hits | >15 AP |
|---|---:|---:|---:|---:|---:|
| Base 42–44 | .002774 | 113 | 2633 | 4 | .001065 |
| SSL 42–44 | .002514 | 129 | 3018 | 12 | .000791 |
| Base 45–47 | .002593 | 124 | 2710 | 5 | .000723 |
| SSL 45–47 | .002748 | 119 | 1844 | 5 | .001410 |
| SSL 45–47 last, diagnostic | .002905 | 128 | 1746 | 7 | .001575 |

191 windows, 37 events, 29,975 alerts, 877 positives including 389 beyond 15. The paired 2,000-event-resample 95% interval for new seed ensemble SSL minus base AP-new is [-.000287, +.000665]. The prior ensemble matched the saved results. Individual seed >15 hits were 2 to 12, 4 to 3 and 9 to 8. Ranking averaged scores differs from averaging hit counts.

| Event with >15 hits | Old base | Old SSL | New base | New SSL |
|---|---:|---:|---:|---:|
| CA4178812378820230818 | 0 | 1 | 0 | 1 |
| CA4185912384020230815 | 2 | 4 | 2 | 3 |
| ID4470311374220230719 | 0 | 3 | 0 | 1 |
| NM3371010845920230715 | 2 | 4 | 3 | 0 |

All other events had zero distant hits. In the replication the three extra hits in California and Idaho were offset by three fewer in New Mexico.

| Cohort | Base AP-new | SSL AP-new | >15 hits base / SSL |
|---|---:|---:|---:|
| Validation 2018 | .067578 | .071433 | 16 / 11 |
| Original 2023 | .017977 | .019399 | 12 / 7 |
| 2022 | .003944 | .004244 | 14 / 14 |
| 2016 | .017960 | .017936 | 15 / 15 |

## Overfitting

Both models flagged 45 and 47 at the last check. Base 45 lost validation AP and base 47 had slightly worse validation BCE. SSL 45 lost validation AP while BCE improved. SSL 47 showed the strongest divergence from step 510 to 680. Train AP rose .04903 to .06275 while validation AP fell .07955 to .06073 and validation BCE rose .13284 to .13446. SSL selected 510/680/510, base 680/680/680. Retain the validation rule regardless of the terminal diagnostic.

Run python -m docs.wsts_ssl_replicate then python -m docs.wsts_ssl_replicate_eval using saved fixed-band controls and the first SSL trial. [Curves](../runs/wsts_band_ssl_budget/replication/training.json) and [event metrics](../runs/wsts_band_ssl_budget/replication/evaluation.json).
