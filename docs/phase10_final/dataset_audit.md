# Expanded FireComp audit

One 6,524,808-byte package in Downloads matched b1ab8d5705ff69fd4230fbbde84996fb2da4dceef1d94c5f52015c75be266199. The four allowlisted members, data paths and hashes are in [audit.json](../../results/phase10_final/audit.json). The supplied builder uses a 7,532 default. We explicitly passed the expanded NPZ and 17,973 expected count with only the original NDWS train/validation copy as base. All 14,979 original rows match. Validation arrays and statistics match by SHA-256. The entire old supplement is the first 7,532 rows of the new supplement, including exact mask bytes, dates and identifiers. Additional rows number 10,441. No repeated append.

**One discrepancy.** We found 661 distinct calendar dates, versus 738 expected. NumPy datetime64 and Python date parsing directly on the ZIP agreed (347 in 2021, 306 in 2022, 8 in 2023). Range 2021-01-06 to 2023-03-11. Cause unknown. The verified package was used unchanged. All other requested counts matched.

The 17,973 signed int8 current/next pairs are 64-square, restricted to −1,0,1. Of 10,560 fire identifiers, 2,529 appear multiple times and one appears 107 times. There are 17,597 unique ID/date keys. Of 17,931 distinct joint raw mask hashes, 13 repeat, giving 42 excess copies. The largest group of 14 contains zero detections both days across four IDs and eight dates. Other repeated patterns have at most two target detections. See [groups](../../results/phase10_final/duplicates.csv). Low-information patterns can coincide by chance. Repeated observations may be dependent, but identical masks alone cannot locate or date events. Original multiplicities were retained.

| Current / next | Unknown | No detection | Detection |
|---|---:|---:|---:|
| Unknown | 3351632 | 0 | 25510 |
| No detection | 3370995 | 65191842 | 691223 |
| Detection | 60333 | 689104 | 236769 |

There are 986,206 previous positives and 953,502 next positives, 65,880,946 negatives and 6,782,960 unknown targets (9.21% of cells). Of positives, 72.49% were previously clear and 24.83% previously burning. The remaining 2.68% follow unknowns. A partly visible coarse cell can contain a jointly observed positive subpixel tomorrow. These valid outcomes enter training and stay outside new-fire scoring. No all-invalid target. Empty previous tiles number 125, empty targets 170 (0.95%). Target median size 35, with 5,783 tiles at most 19 (32.18%) and 2,623 above 100 (14.59%). Largest tenth account for 35.00% of positive mass.

The supplemental share is 54.54%. Only PrevFireMask is measured. Every supplemental tile maps to zero in normalized channels 0–10, including temperature sentinel handling. Loader probes at both ends confirm the binary detection channel and valid supervision. This constant pattern can identify the domain. Raw signed previous masks remain separate for evaluation. No attribution of a performance change solely to sensor, time, region or diversity is justified. The package statement about excluding validation-linked events was not independently checked against withheld data.

Sources and attribution follow the [Phase 9 audit](../phase9_firecomp/package_audit.md), [FireComp](https://huggingface.co/datasets/justuskarlsson/FireComp) and [Huot et al.](https://arxiv.org/abs/2112.02447). The supplied grid aggregation and neutral fill modify the representation. No source data or weights redistributed.
