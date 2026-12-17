# Secondary robustness registration after primary U-Net results

The three primary transfer pairs cleared the registered within-protocol criterion. Confirm exactly the same 6,552-step U-Net comparison at seeds 101, 202 and 303. Retain the same group-level rule separately. The original three remain primary. No tuning. Compare against the following fixed attribution controls at 42,43,44 only.

* Uhidden uses Ubase's exact NDWS order, setting channels 0–10 to normalized zero for the first 2,184 steps. Compare Utransfer minus Uhidden to isolate source replacement in mask-only pretraining.
* Uinterleave uses exactly the same 2,184 FireComp batches and 4,368 NDWS batches as Utransfer, in repeating supplemental, NDWS, NDWS order. Compare schedule and source ordering at fixed composition. Each source's own sequence is unchanged.
* Ushort trains on the same final 4,368 NDWS batches and same learning rates as transfer, starting from the matched scratch state. This is a reduced-update exposure diagnostic.

All endpoints terminal. U-Net transfer across 42–44 is the only added ensemble, equal probabilities versus Ubase across those seeds. No fitted weights. Additional 15 jobs estimated 2,475 s, within existing allowance. Use the first three seeds for additional descriptive spatial and neutralization diagnostics. The registration follows examination of primary results on reused validation. It provides no new holdout.
