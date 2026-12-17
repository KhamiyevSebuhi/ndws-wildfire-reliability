# Observation hour and graph messages (H4 + H6)

Prioritize the input-only combination for independent replication. Keep the reference until then. Both combinations improved mean primary AP on three evaluation samples and declined on the fourth.

The input variant places the current active pixel hour divided by 24 in the spare spatial channel of GraphUNet. The edge variant also supplies the mean normalized detection hour of each occupied source patch to its outgoing messages. The new 32 coefficients start at zero. The models have 489,602 and 489,634 parameters respectively. Both used 95 events, 566 windows, 680 updates per seed and seeds 42, 43 and 44. H4, H6 and reference AP reproduced on all four evaluation cohorts.

Primary AP-new pools eligible pixels over five pixels from current detections without detections at that pixel in the preceding four days. Results are means across seeds.

| Cohort | Base | H4 | H6 | Input | Input + edge | Input wins over base |
|---|---:|---:|---:|---:|---:|---:|
| 2018 validation | .049349 | .044937 | .042919 | .064098 | .059210 | 2/3 |
| 2016 | .014655 | .014931 | .015191 | .016376 | .015357 | 2/3 |
| 2022 | .003158 | .003658 | .003285 | .005154 | .004034 | 3/3 |
| Original 2023 | .010346 | .014842 | .010856 | .016296 | .018606 | 2/3 |
| Additional 2023 | .002369 | .002201 | .002205 | .002258 | .002069 | 2/3 |

The 191 additional windows contain 877 primary positives. The paired 95% percentile interval for input minus base was [-0.000588, +0.000477] over 2,000 resamples of 37 events. Top 1% recall rose from 13.15% to 14.44% with input only. All-new AP rose from .178581 to .198566, and with edge timing to .204769. The latter lost on primary AP for all three seeds on this cohort. Relative improvements on earlier samples should be interpreted alongside their small absolute AP. These development cohorts have been used repeatedly. Freeze the input variant and compare with base on untouched events before changing the default.

Run python -m docs.wsts_hour_graph and python -m docs.wsts_hour_graph_eval with CUDA, H4 observation caches and the reference, H4 and H6 checkpoints. [Training](wsts_hour_graph.py) · [Evaluation](wsts_hour_graph_eval.py) · [Detailed scores](../runs/wsts_hour_graph/summary.json)
